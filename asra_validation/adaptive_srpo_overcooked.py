"""
Task A (Overcooked 5x5): Adaptive-SRPO with KL-feedback Lagrangian dual tau_t.
Compares directly against existing IPPO and fixed-tau SRPO baselines in
overcooked_srpo/results/summary.json (identical env, network, seeds, and 393,216 steps).
"""

import os
import sys
import csv
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"d:\erqu\overcooked_srpo")
from overcooked_env import VecOvercookedEnv
from train_srpo import PolicyNet, ValueNet, set_seed, compute_gae, evaluate_pair, rollout_pair, ppo_update_agent, compute_cross_play_matrix


def cosine_kl_target(progress: float, kl_start: float, kl_end: float) -> float:
    p = max(0.0, min(1.0, progress))
    return kl_end + 0.5 * (kl_start - kl_end) * (1.0 + math.cos(math.pi * p))


class AdaptiveDualTau:
    """Lagrangian dual multiplier lambda_t = 1 / tau_t driven by normalized relative KL feedback."""

    def __init__(self, tau_init=2.0, eta_lam=0.35, lam_min=0.01, lam_max=500.0):
        self.log_lam_min = math.log(lam_min)
        self.log_lam_max = math.log(lam_max)
        self.log_lam = float(np.clip(math.log(1.0 / tau_init), self.log_lam_min, self.log_lam_max))
        self.eta_lam = float(eta_lam)

    @property
    def lam(self) -> float:
        return math.exp(self.log_lam)

    @property
    def tau(self) -> float:
        return 1.0 / self.lam

    def update(self, actual_kl: float, target_kl: float) -> float:
        rel_err = float(np.clip((actual_kl - target_kl) / max(target_kl, 1e-3), -1.0, 2.0))
        self.log_lam = float(
            np.clip(
                self.log_lam + self.eta_lam * rel_err,
                self.log_lam_min,
                self.log_lam_max,
            )
        )
        return self.tau


def ppo_update_adversary_adaptive(
    adv_pi: PolicyNet,
    ref_pi: PolicyNet,
    opt_adv: torch.optim.Optimizer,
    obs_other: torch.Tensor,
    act_other: torch.Tensor,
    old_logp_other: torch.Tensor,
    adv_self: torch.Tensor,
    lam: float,
    clip_coef: float = 0.2,
    epochs: int = 4,
    minibatch_size: int = 512,
    max_grad_norm: float = 0.5,
) -> float:
    """Update adversary with multiplier lam = 1/tau and return post-update mean KL(adv || ref)."""
    N = obs_other.shape[0]
    neg_adv_norm = (-adv_self - (-adv_self).mean()) / (adv_self.std() + 1e-8)

    for _ in range(epochs):
        perm = torch.randperm(N, device=obs_other.device)
        for start in range(0, N, minibatch_size):
            idx = perm[start : start + minibatch_size]
            mb_obs = obs_other[idx]
            adv_logits = adv_pi(mb_obs)
            adv_lp = torch.log_softmax(adv_logits, dim=-1)
            adv_probs = torch.exp(adv_lp)
            adv_dist = Categorical(logits=adv_logits)

            ratio = torch.exp(adv_dist.log_prob(act_other[idx]) - old_logp_other[idx])
            pg1 = ratio * neg_adv_norm[idx]
            pg2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * neg_adv_norm[idx]
            adv_pg_loss = -torch.min(pg1, pg2).mean()

            with torch.no_grad():
                ref_lp = torch.log_softmax(ref_pi(mb_obs), dim=-1)
            kl = (adv_probs * (adv_lp - ref_lp)).sum(dim=-1).mean()

            loss = adv_pg_loss + lam * kl
            opt_adv.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(adv_pi.parameters(), max_grad_norm)
            opt_adv.step()

    with torch.no_grad():
        adv_lp = torch.log_softmax(adv_pi(obs_other), dim=-1)
        ref_lp = torch.log_softmax(ref_pi(obs_other), dim=-1)
        actual_kl = float((torch.exp(adv_lp) * (adv_lp - ref_lp)).sum(dim=-1).mean().item())
    return actual_kl


def train_one_adaptive_overcooked(
    seed: int,
    total_steps: int,
    kl_start: float,
    kl_end: float,
    eta_lam: float,
    ent_coef: float,
    device: torch.device,
    tau_init: float = 2.0,
    num_envs: int = 64,
    rollout_len: int = 128,
    lr: float = 3e-4,
    clip_coef: float = 0.2,
    epochs: int = 4,
    minibatch_size: int = 512,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    hidden_dim: int = 128,
):
    set_seed(seed)
    tmp_env = VecOvercookedEnv(num_envs=1, max_steps=128, seed=seed)
    obs_dim, n_actions = tmp_env.obs_dim, tmp_env.n_actions

    pis = [PolicyNet(obs_dim, n_actions, hidden_dim).to(device) for _ in range(2)]
    critics = [ValueNet(obs_dim, hidden_dim).to(device) for _ in range(2)]
    adv_pis = [PolicyNet(obs_dim, n_actions, hidden_dim).to(device) for _ in range(2)]
    adv_pis[0].load_state_dict(pis[1].state_dict())
    adv_pis[1].load_state_dict(pis[0].state_dict())

    opt_pis = [torch.optim.Adam(p.parameters(), lr=lr, eps=1e-5) for p in pis]
    opt_vs = [torch.optim.Adam(c.parameters(), lr=lr, eps=1e-5) for c in critics]
    opt_advs = [torch.optim.Adam(a.parameters(), lr=lr, eps=1e-5) for a in adv_pis]

    dual = AdaptiveDualTau(tau_init=tau_init, eta_lam=eta_lam, lam_min=0.01, lam_max=500.0)

    half_envs = num_envs // 2
    envs_srpo = [
        VecOvercookedEnv(num_envs=half_envs, max_steps=128, seed=seed * 10 + 1),
        VecOvercookedEnv(num_envs=half_envs, max_steps=128, seed=seed * 10 + 2),
    ]
    obs_states = [e.reset() for e in envs_srpo]

    steps_per_iter = num_envs * rollout_len
    num_iters = max(1, total_steps // steps_per_iter)
    logs = []
    t0 = time.time()

    for it in range(1, num_iters + 1):
        progress = it / num_iters
        target_kl = cosine_kl_target(progress, kl_start, kl_end)
        kls_this_iter = []
        ep_rets_this_iter = []
        cur_lam = dual.lam
        cur_tau = dual.tau

        for i in range(2):
            other_i = 1 - i
            obs_states[i], data = rollout_pair(
                envs_srpo[i], obs_states[i], pis[i], adv_pis[i], critics[i],
                rollout_len, device, record_other=True,
            )
            ep_rets_this_iter.extend(data["ep_team_rewards"])
            adv, ret = compute_gae(
                data["rew_self"], data["val_self"], data["next_val_self"],
                data["done"], gamma, gae_lambda,
            )
            flat_adv = adv.reshape(-1)
            flat_ret = ret.reshape(-1)

            ppo_update_agent(
                pis[i], critics[i], opt_pis[i], opt_vs[i],
                data["obs_self"].reshape(-1, obs_dim),
                data["act_self"].reshape(-1),
                data["logp_self"].reshape(-1),
                flat_adv, flat_ret,
                clip_coef, ent_coef, epochs, minibatch_size,
            )
            akl = ppo_update_adversary_adaptive(
                adv_pis[i], pis[other_i], opt_advs[i],
                data["obs_other"].reshape(-1, obs_dim),
                data["act_other"].reshape(-1),
                data["logp_other"].reshape(-1),
                flat_adv, cur_lam, clip_coef, epochs, minibatch_size,
            )
            kls_this_iter.append(akl)

        mean_kl = float(np.mean(kls_this_iter))
        mean_ret = float(np.mean(ep_rets_this_iter)) if ep_rets_this_iter else 0.0
        logs.append({
            "iter": it,
            "step": it * steps_per_iter,
            "tau_t": cur_tau,
            "lam_t": cur_lam,
            "actual_kl": mean_kl,
            "target_kl": target_kl,
            "ep_return": mean_ret,
        })
        dual.update(mean_kl, target_kl)

    dt = time.time() - t0
    fev = evaluate_pair(pis[0], pis[1], device, num_episodes=30, ep_len=128, seed=5555)
    print(
        f"[ASRA-Overcooked kl={kl_start}->{kl_end} seed={seed}] {num_iters*steps_per_iter} steps in {dt:.1f}s | "
        f"TeamR={fev['team_reward']:6.1f} | Deliv={fev['deliveries']:4.1f} | "
        f"FR_delta={fev['free_riding_delta']:4.1f} | final_tau={dual.tau:.3f} | final_kl={logs[-1]['actual_kl']:.4f}",
        flush=True,
    )
    return pis, logs, fev, dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-seeds", type=int, default=6)
    parser.add_argument("--total-steps", type=int, default=400000)
    parser.add_argument("--kl-start", type=float, default=0.15)
    parser.add_argument("--kl-end", type=float, default=0.01)
    parser.add_argument("--eta-lam", type=float, default=0.35)
    parser.add_argument("--tau-init", type=float, default=2.0)
    parser.add_argument("--prefix", type=str, default="")
    parser.add_argument("--ent-coef", type=float, default=0.1)
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\asra_validation\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running Task A Overcooked Adaptive-SRPO ({args.num_seeds} seeds, kl={args.kl_start}->{args.kl_end}, eta={args.eta_lam}) on {device}", flush=True)

    agents = []
    all_logs = []
    evals = []
    times = []
    for s in range(args.num_seeds):
        pis, logs, fev, dt = train_one_adaptive_overcooked(
            seed=200 + s, total_steps=args.total_steps,
            kl_start=args.kl_start, kl_end=args.kl_end, eta_lam=args.eta_lam,
            ent_coef=args.ent_coef, device=device, tau_init=args.tau_init,
        )
        agents.append((f"ASRA-{s}", pis[0], pis[1]))
        all_logs.append(logs)
        evals.append(fev)
        times.append(dt)

    # Save CSV dynamics for seed 0 and mean across seeds
    csv_path = os.path.join(args.out_dir, f"{args.prefix}overcooked_tau_kl_dynamics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "tau_t_mean", "tau_t_std", "actual_kl_mean", "actual_kl_std", "target_kl", "ep_return_mean"])
        T = len(all_logs[0])
        for t in range(T):
            taus = [lg[t]["tau_t"] for lg in all_logs]
            akls = [lg[t]["actual_kl"] for lg in all_logs]
            rets = [lg[t]["ep_return"] for lg in all_logs]
            w.writerow([
                all_logs[0][t]["step"],
                f"{np.mean(taus):.6f}", f"{np.std(taus):.6f}",
                f"{np.mean(akls):.6f}", f"{np.std(akls):.6f}",
                f"{all_logs[0][t]['target_kl']:.6f}",
                f"{np.mean(rets):.4f}",
            ])

    M, _ = compute_cross_play_matrix(agents, device, num_episodes=25, ep_len=128)
    tp = np.diag(M)
    cp = M[~np.eye(args.num_seeds, dtype=bool)]
    tp_m, tp_s = float(tp.mean()), float(tp.std())
    cp_m, cp_s = float(cp.mean()), float(cp.std())
    drop_pct = 100.0 * (cp_m - tp_m) / max(abs(tp_m), 1e-6)
    fr_delta = float(np.mean([e["free_riding_delta"] for e in evals]))

    # Load previous IPPO & fixed-tau SRPO baselines for direct comparison
    prev_path = r"d:\erqu\overcooked_srpo\results\summary.json"
    prev = json.load(open(prev_path, "r", encoding="utf-8"))["main_stats"]
    abl = json.load(open(prev_path, "r", encoding="utf-8"))["ablation_summary"]

    res = {
        "config": vars(args),
        "asra_stats": {
            "tp_mean": tp_m, "tp_std": tp_s,
            "cp_mean": cp_m, "cp_std": cp_s,
            "drop_pct": drop_pct,
            "free_riding_delta": fr_delta,
            "mean_time_s": float(np.mean(times)),
            "final_tau_mean": float(np.mean([lg[-1]["tau_t"] for lg in all_logs])),
            "final_kl_mean": float(np.mean([lg[-1]["actual_kl"] for lg in all_logs])),
        },
        "matrix": M.tolist(),
        "evals": evals,
        "baselines_ref": prev,
        "ablation_ref": {k: v["mean_team_reward"] for k, v in abl.items()},
    }
    out_json = os.path.join(args.out_dir, f"{args.prefix}overcooked_adaptive_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(f"\n=== Overcooked Adaptive-SRPO Summary ===", flush=True)
    print(f"IPPO (ref)         : TP={prev['ippo_tp_mean']:.1f} +- {prev['ippo_tp_std']:.1f} | CP={prev['ippo_cp_mean']:.1f} +- {prev['ippo_cp_std']:.1f} | Drop={prev['ippo_drop_pct']:+.1f}%")
    print(f"SRPO tau=10 (ref)  : TP={prev['srpo_tp_mean']:.1f} +- {prev['srpo_tp_std']:.1f} | CP={prev['srpo_cp_mean']:.1f} +- {prev['srpo_cp_std']:.1f} | Drop={prev['srpo_drop_pct']:+.1f}%")
    print(f"Adaptive-SRPO(ours): TP={tp_m:.1f} +- {tp_s:.1f} | CP={cp_m:.1f} +- {cp_s:.1f} | Drop={drop_pct:+.1f}% | final_tau={res['asra_stats']['final_tau_mean']:.3f}")

    # Plot comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    im = ax.imshow(M, cmap="inferno", aspect="auto")
    ax.set_title(f"Adaptive-SRPO Cross-Play ({args.num_seeds}x{args.num_seeds})\n(kl: {args.kl_start}->{args.kl_end}, no tau tuning)")
    ax.set_xlabel("Agent 2 Seed")
    ax.set_ylabel("Agent 1 Seed")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    labels = ["IPPO\nTP", "IPPO\nCP", "SRPO(τ=10)\nTP", "SRPO(τ=10)\nCP", "Adaptive\nTP", "Adaptive\nCP"]
    vals = [prev["ippo_tp_mean"], prev["ippo_cp_mean"], prev["srpo_tp_mean"], prev["srpo_cp_mean"], tp_m, cp_m]
    errs = [prev["ippo_tp_std"], prev["ippo_cp_std"], prev["srpo_tp_std"], prev["srpo_cp_std"], tp_s, cp_s]
    colors = ["#2b6cb0", "#2b6cb0", "#dd6b20", "#dd6b20", "#2f855a", "#2f855a"]
    bars = ax.bar(np.arange(6), vals, yerr=errs, color=colors, capsize=4, width=0.65)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Average Team Reward")
    ax.set_title(f"Overcooked 5x5: IPPO {prev['ippo_drop_pct']:+.1f}% | Fixed {prev['srpo_drop_pct']:+.1f}% | Adaptive {drop_pct:+.1f}%")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, f"{args.prefix}overcooked_adaptive_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved {plot_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
