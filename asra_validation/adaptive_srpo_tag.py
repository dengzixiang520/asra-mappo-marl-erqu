"""
Task A (Tag simple_tag_v3): Adaptive-SRPO with KL-feedback Lagrangian dual tau_t.
Reuses the exact saved runner_seen.pt and runner_unseen.pt and 320k step budget
from tag_srpo/results/ so comparisons against IPPO and fixed tau=10 SRPO are strictly apples-to-apples.
Tests two mild KL budgets:
  - A1: kl_start=0.15 -> kl_end=0.01
  - A2: kl_start=0.08 -> kl_end=0.005
"""

import os
import sys
import csv
import json
import time
import math
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"d:\erqu\tag_srpo")
from train_tag_srpo import (
    PolicyNet, ValueNet, VecSimpleTag, set_seed, compute_gae,
    ppo_update_agent, eval_chaser_pair, compute_matrix, block_stats,
)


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


def ppo_update_adversary_adaptive(adv_pi, ref_pi, opt_adv, obs_other, act_other, old_logp_other, adv_self, lam, clip_coef=0.2, epochs=4, mb_size=256):
    N = obs_other.shape[0]
    neg_adv_norm = (-adv_self - (-adv_self).mean()) / (adv_self.std() + 1e-8)
    for _ in range(epochs):
        perm = torch.randperm(N, device=obs_other.device)
        for s in range(0, N, mb_size):
            idx = perm[s : s + mb_size]
            mb_obs = obs_other[idx]
            logits = adv_pi(mb_obs)
            log_p = torch.log_softmax(logits, dim=-1)
            probs = torch.exp(log_p)
            dist = Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(act_other[idx]) - old_logp_other[idx])
            pg1 = ratio * neg_adv_norm[idx]
            pg2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * neg_adv_norm[idx]
            adv_pg = -torch.min(pg1, pg2).mean()
            with torch.no_grad():
                ref_log_p = torch.log_softmax(ref_pi(mb_obs), dim=-1)
            kl = (probs * (log_p - ref_log_p)).sum(dim=-1).mean()
            loss = adv_pg + lam * kl
            opt_adv.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(adv_pi.parameters(), 0.5)
            opt_adv.step()

    with torch.no_grad():
        adv_lp = torch.log_softmax(adv_pi(obs_other), dim=-1)
        ref_lp = torch.log_softmax(ref_pi(obs_other), dim=-1)
        actual_kl = float((torch.exp(adv_lp) * (adv_lp - ref_lp)).sum(dim=-1).mean().item())
    return actual_kl


def train_adaptive_chasers(seed, runner, total_steps, kl_start, kl_end, eta_lam, ent_coef, device, tau_init=2.0, num_envs=16, rollout_len=100, lr=3e-4):
    set_seed(seed)
    pis = [PolicyNet(14, 5, 128).to(device) for _ in range(2)]
    vs = [ValueNet(14, 128).to(device) for _ in range(2)]
    adv_pis = [PolicyNet(14, 5, 128).to(device) for _ in range(2)]
    adv_pis[0].load_state_dict(pis[1].state_dict())
    adv_pis[1].load_state_dict(pis[0].state_dict())
    opt_p = [torch.optim.Adam(p.parameters(), lr=lr, eps=1e-5) for p in pis]
    opt_v = [torch.optim.Adam(v.parameters(), lr=lr, eps=1e-5) for v in vs]
    opt_adv = [torch.optim.Adam(a.parameters(), lr=lr, eps=1e-5) for a in adv_pis]

    dual = AdaptiveDualTau(tau_init=tau_init, eta_lam=eta_lam, lam_min=0.01, lam_max=500.0)
    half = num_envs // 2
    vecs = [VecSimpleTag(half, 100, seed * 10 + 1), VecSimpleTag(half, 100, seed * 10 + 2)]
    states = [v.reset() for v in vecs]

    steps_per_iter = num_envs * rollout_len
    n_iters = max(1, total_steps // steps_per_iter)
    logs = []
    t0 = time.time()

    for it in range(1, n_iters + 1):
        target_kl = cosine_kl_target(it / n_iters, kl_start, kl_end)
        cur_lam = dual.lam
        cur_tau = dual.tau
        kls_it = []
        rew_it = []

        for i in range(2):
            other_i = 1 - i
            o0, o1, or_ = states[i]
            b_os = torch.zeros((rollout_len, half, 14), device=device)
            b_oo = torch.zeros((rollout_len, half, 14), device=device)
            b_as = torch.zeros((rollout_len, half), dtype=torch.long, device=device)
            b_ao = torch.zeros((rollout_len, half), dtype=torch.long, device=device)
            b_ls = torch.zeros((rollout_len, half), device=device)
            b_lo = torch.zeros((rollout_len, half), device=device)
            b_vs = torch.zeros((rollout_len, half), device=device)
            b_rs = torch.zeros((rollout_len, half), device=device)
            b_d = torch.zeros((rollout_len, half), device=device)
            ep_sum = np.zeros(half, dtype=np.float64)
            with torch.no_grad():
                for t in range(rollout_len):
                    to_self = torch.from_numpy(o0 if i == 0 else o1).to(device)
                    to_oth = torch.from_numpy(o1 if i == 0 else o0).to(device)
                    tor = torch.from_numpy(or_).to(device)
                    ds = pis[i].dist(to_self)
                    do = adv_pis[i].dist(to_oth)
                    a_s, a_o = ds.sample(), do.sample()
                    a_r = runner.dist(tor).sample()
                    b_os[t], b_oo[t] = to_self, to_oth
                    b_as[t], b_ao[t] = a_s, a_o
                    b_ls[t], b_lo[t] = ds.log_prob(a_s), do.log_prob(a_o)
                    b_vs[t] = vs[i](to_self)
                    ac0 = a_s.cpu().numpy() if i == 0 else a_o.cpu().numpy()
                    ac1 = a_o.cpu().numpy() if i == 0 else a_s.cpu().numpy()
                    (o0, o1, or_), (rc0, rc1, _), dones = vecs[i].step(ac0, ac1, a_r.cpu().numpy())
                    r_self = rc0 if i == 0 else rc1
                    b_rs[t] = torch.from_numpy(r_self).to(device)
                    b_d[t] = torch.from_numpy(dones).to(device)
                    ep_sum += r_self
                nv_s = vs[i](torch.from_numpy(o0 if i == 0 else o1).to(device))
            states[i] = (o0, o1, or_)
            rew_it.append(float(ep_sum.mean()))

            adv, ret = compute_gae(b_rs, b_vs, nv_s, b_d)
            flat_adv = adv.reshape(-1)
            ppo_update_agent(
                pis[i], vs[i], opt_p[i], opt_v[i],
                b_os.reshape(-1, 14), b_as.reshape(-1), b_ls.reshape(-1),
                flat_adv, ret.reshape(-1), 0.2, ent_coef, 4, 256,
            )
            akl = ppo_update_adversary_adaptive(
                adv_pis[i], pis[other_i], opt_adv[i],
                b_oo.reshape(-1, 14), b_ao.reshape(-1), b_lo.reshape(-1),
                flat_adv, cur_lam, 0.2, 4, 256,
            )
            kls_it.append(akl)

        mean_kl = float(np.mean(kls_it))
        logs.append({
            "iter": it,
            "step": it * steps_per_iter,
            "tau_t": cur_tau,
            "lam_t": cur_lam,
            "actual_kl": mean_kl,
            "target_kl": target_kl,
            "ep_return": float(np.mean(rew_it)),
        })
        dual.update(mean_kl, target_kl)

    dt = time.time() - t0
    sc = eval_chaser_pair(pis[0], pis[1], runner, device, num_episodes=20, seed=5000 + seed)
    print(
        f"[ASRA-Tag kl={kl_start}->{kl_end} seed={seed}] {n_iters*steps_per_iter} steps in {dt:.1f}s | "
        f"seen_R={sc:.2f} | final_tau={dual.tau:.4f} | final_kl={logs[-1]['actual_kl']:.4f}",
        flush=True,
    )
    return pis, logs, dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="A1")
    parser.add_argument("--kl-start", type=float, default=0.15)
    parser.add_argument("--kl-end", type=float, default=0.01)
    parser.add_argument("--eta-lam", type=float, default=0.35)
    parser.add_argument("--tau-init", type=float, default=2.0)
    parser.add_argument("--prefix", type=str, default="")
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--total-steps", type=int, default=320000)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\asra_validation\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    runner_seen = PolicyNet(12, 5, 128).to(device)
    runner_unseen = PolicyNet(12, 5, 128).to(device)
    runner_seen.load_state_dict(torch.load(r"d:\erqu\tag_srpo\results\runner_seen.pt", map_location=device, weights_only=True))
    runner_unseen.load_state_dict(torch.load(r"d:\erqu\tag_srpo\results\runner_unseen.pt", map_location=device, weights_only=True))
    runner_seen.eval()
    runner_unseen.eval()

    print(f"Running Task A Tag {args.tag} ({args.num_seeds} seeds, kl={args.kl_start}->{args.kl_end}, eta={args.eta_lam}) on {device}", flush=True)
    agents, all_logs, times = [], [], []
    for s in range(args.num_seeds):
        pis, logs, dt = train_adaptive_chasers(
            200 + s, runner_seen, args.total_steps,
            args.kl_start, args.kl_end, args.eta_lam, args.ent_coef, device,
            tau_init=args.tau_init,
        )
        agents.append((f"ASRA-{args.tag}-{s}", pis[0], pis[1]))
        all_logs.append(logs)
        times.append(dt)

    # Save dynamics CSV
    csv_path = os.path.join(args.out_dir, f"{args.prefix}tag_{args.tag}_tau_kl_dynamics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "tau_t_mean", "tau_t_std", "actual_kl_mean", "actual_kl_std", "target_kl", "ep_return_mean"])
        for t in range(len(all_logs[0])):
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

    M_seen = compute_matrix(agents, runner_seen, device, num_episodes=30)
    M_unseen = compute_matrix(agents, runner_unseen, device, num_episodes=30)

    def bstat(M):
        tp = np.diag(M)
        cp = M[~np.eye(args.num_seeds, dtype=bool)]
        drop = 100.0 * (cp.mean() - tp.mean()) / max(abs(tp.mean()), 1e-6)
        return {"tp_m": float(tp.mean()), "tp_s": float(tp.std()), "cp_m": float(cp.mean()), "cp_s": float(cp.std()), "drop_pct": float(drop)}

    res = {
        "config": vars(args),
        "seen": bstat(M_seen),
        "unseen": bstat(M_unseen),
        "mean_time_s": float(np.mean(times)),
        "final_tau_mean": float(np.mean([lg[-1]["tau_t"] for lg in all_logs])),
        "final_kl_mean": float(np.mean([lg[-1]["actual_kl"] for lg in all_logs])),
        "M_seen": M_seen.tolist(),
        "M_unseen": M_unseen.tolist(),
    }
    out_json = os.path.join(args.out_dir, f"{args.prefix}tag_{args.tag}_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"=== Tag {args.tag} Done ===", flush=True)
    print(f"  Seen  : TP={res['seen']['tp_m']:.2f} +- {res['seen']['tp_s']:.2f} | CP={res['seen']['cp_m']:.2f} +- {res['seen']['cp_s']:.2f} | Drop={res['seen']['drop_pct']:+.1f}%", flush=True)
    print(f"  Unseen: TP={res['unseen']['tp_m']:.2f} +- {res['unseen']['tp_s']:.2f} | CP={res['unseen']['cp_m']:.2f} +- {res['unseen']['cp_s']:.2f} | Drop={res['unseen']['drop_pct']:+.1f}%", flush=True)


if __name__ == "__main__":
    main()
