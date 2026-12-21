"""
Native PyTorch CUDA reproduction of Paper 2 (SRPO, arXiv:2602.21515v2)
Section 6.3 & Appendix D.4: Hanabi (3 colors, 3 ranks) in 2-player and 4-player modes.

Key settings matching Appendix D.4:
- Entropy coefficient eps = 0.001, SRPO risk aversion tau = 0.01.
- 2-layer MLP hidden_dim=128 (2p) / 256 (4p), init gain 0.01 on policy output.
- Policy sharing in 4-player setting with 1 adversary policy randomly assigned
  to a player slot during each rollout for SRPO.
- Cross-play evaluation:
    - 2-player: (seed_i_p0, seed_j_p1)
    - 4-player: players 0&1 share policy A, players 2&3 share policy B (mirrors Fig. 4).
"""

import os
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

from hanabi_env import VecHanabiEnv


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MaskedPolicyNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, n_actions), std=0.01),
        )

    def masked_dist(self, obs: torch.Tensor, legal: torch.Tensor) -> Categorical:
        logits = self.net(obs)
        logits = logits.masked_fill(~legal, -1e9)
        return Categorical(logits=logits)


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_hanabi_pair(pi_a, pi_b, num_players: int, device: torch.device, num_episodes: int = 100, seed: int = 777):
    """
    2p: player 0 uses pi_a, player 1 uses pi_b.
    4p: players 0&1 use pi_a, players 2&3 use pi_b (exact Paper 2 Fig. 4 protocol).
    """
    env = VecHanabiEnv(num_envs=num_episodes, num_players=num_players, seed=seed)
    obs, legal = env.reset()
    finished = []
    max_steps = 80
    for _ in range(max_steps):
        if len(finished) >= num_episodes:
            break
        cp = env.cur_player
        use_a = (cp == 0) if num_players == 2 else (cp < 2)
        acts = np.zeros(num_episodes, dtype=np.int64)
        to = torch.from_numpy(obs).to(device)
        tl = torch.from_numpy(legal).to(device)
        if np.any(use_a):
            idx = np.nonzero(use_a)[0]
            idx_t = torch.from_numpy(idx).to(device)
            acts[idx] = pi_a.masked_dist(to[idx_t], tl[idx_t]).sample().cpu().numpy()
        if np.any(~use_a):
            idx = np.nonzero(~use_a)[0]
            idx_t = torch.from_numpy(idx).to(device)
            acts[idx] = pi_b.masked_dist(to[idx_t], tl[idx_t]).sample().cpu().numpy()
        obs, legal, _, _, sc = env.step(acts)
        if sc:
            finished.extend(sc)
    return float(np.mean(finished[:num_episodes])) if finished else 0.0


def train_hanabi_one(
    num_players: int,
    method: str,
    tau: float,
    ent_coef: float,
    seed: int,
    total_steps: int,
    device: torch.device,
    num_envs: int = 128,
    rollout_len: int = 64,
    hidden_dim: int = 128,
    lr_actor: float = 7e-4,
    lr_critic: float = 1e-3,
    gamma: float = 0.99,
    lam: float = 0.95,
    epochs: int = 4,
    mb_size: int = 512,
):
    set_seed(seed)
    env = VecHanabiEnv(num_envs=num_envs, num_players=num_players, seed=seed)
    obs_dim, n_actions = env.obs_dim, env.n_actions

    pi = MaskedPolicyNet(obs_dim, n_actions, hidden_dim).to(device)
    critic = ValueNet(obs_dim, hidden_dim).to(device)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=lr_actor, eps=1e-5)
    opt_v = torch.optim.Adam(critic.parameters(), lr=lr_critic, eps=1e-5)

    use_srpo = method == "srpo" and tau > 0.0
    if use_srpo:
        adv_pi = MaskedPolicyNet(obs_dim, n_actions, hidden_dim).to(device)
        adv_pi.load_state_dict(pi.state_dict())
        opt_adv = torch.optim.Adam(adv_pi.parameters(), lr=lr_actor, eps=1e-5)

    obs, legal = env.reset()
    n_iters = max(1, total_steps // (num_envs * rollout_len))
    t0 = time.time()
    recent_scores = []

    for it in range(n_iters):
        # For SRPO, randomly pick 1 player slot per env to be the adversary this rollout (Paper D.4)
        adv_slot = np.random.randint(0, num_players, size=num_envs) if use_srpo else None

        b_obs = torch.zeros((rollout_len, num_envs, obs_dim), device=device)
        b_leg = torch.zeros((rollout_len, num_envs, n_actions), dtype=torch.bool, device=device)
        b_act = torch.zeros((rollout_len, num_envs), dtype=torch.long, device=device)
        b_logp = torch.zeros((rollout_len, num_envs), device=device)
        b_val = torch.zeros((rollout_len, num_envs), device=device)
        b_rew = torch.zeros((rollout_len, num_envs), device=device)
        b_done = torch.zeros((rollout_len, num_envs), device=device)
        b_is_adv = torch.zeros((rollout_len, num_envs), dtype=torch.bool, device=device)

        with torch.no_grad():
            for t in range(rollout_len):
                to = torch.from_numpy(obs).to(device)
                tl = torch.from_numpy(legal).to(device)
                cp = env.cur_player
                acts_np = np.zeros(num_envs, dtype=np.int64)
                logp_t = torch.zeros(num_envs, device=device)
                is_adv_np = (cp == adv_slot) if use_srpo else np.zeros(num_envs, dtype=bool)

                idx_main = np.nonzero(~is_adv_np)[0]
                if idx_main.size > 0:
                    im = torch.from_numpy(idx_main).to(device)
                    dm = pi.masked_dist(to[im], tl[im])
                    am = dm.sample()
                    acts_np[idx_main] = am.cpu().numpy()
                    logp_t[im] = dm.log_prob(am)

                if use_srpo:
                    idx_adv = np.nonzero(is_adv_np)[0]
                    if idx_adv.size > 0:
                        ia = torch.from_numpy(idx_adv).to(device)
                        da = adv_pi.masked_dist(to[ia], tl[ia])
                        aa = da.sample()
                        acts_np[idx_adv] = aa.cpu().numpy()
                        logp_t[ia] = da.log_prob(aa)

                b_obs[t] = to
                b_leg[t] = tl
                b_act[t] = torch.from_numpy(acts_np).to(device)
                b_logp[t] = logp_t
                b_val[t] = critic(to)
                b_is_adv[t] = torch.from_numpy(is_adv_np).to(device)

                obs, legal, rew, dones, sc = env.step(acts_np)
                b_rew[t] = torch.from_numpy(rew).to(device)
                b_done[t] = torch.from_numpy(dones.astype(np.float32)).to(device)
                if sc:
                    recent_scores.extend(sc)
                    if len(recent_scores) > 200:
                        recent_scores = recent_scores[-200:]

            next_val = critic(torch.from_numpy(obs).to(device))

        # GAE (cooperative reward shared across turns)
        adv = torch.zeros_like(b_rew)
        last_gae = torch.zeros(num_envs, device=device)
        for t in reversed(range(rollout_len)):
            nnt = 1.0 - b_done[t]
            nv = next_val if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * nnt - b_val[t]
            last_gae = delta + gamma * lam * nnt * last_gae
            adv[t] = last_gae
        ret = adv + b_val

        # Flatten
        f_obs = b_obs.reshape(-1, obs_dim)
        f_leg = b_leg.reshape(-1, n_actions)
        f_act = b_act.reshape(-1)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        f_is_adv = b_is_adv.reshape(-1)

        # Update main policy on non-adversary turns
        main_idx = torch.nonzero(~f_is_adv, as_tuple=False).squeeze(-1)
        if main_idx.numel() > 0:
            m_adv = f_adv[main_idx]
            m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-8)
            M = main_idx.numel()
            for _ in range(epochs):
                perm = torch.randperm(M, device=device)
                for s in range(0, M, mb_size):
                    bi = main_idx[perm[s : s + mb_size]]
                    ba = m_adv[perm[s : s + mb_size]]
                    dist = pi.masked_dist(f_obs[bi], f_leg[bi])
                    ratio = torch.exp(dist.log_prob(f_act[bi]) - f_logp[bi])
                    pg = torch.min(ratio * ba, torch.clamp(ratio, 0.8, 1.2) * ba).mean()
                    loss_pi = -pg - ent_coef * dist.entropy().mean()
                    opt_pi.zero_grad()
                    loss_pi.backward()
                    nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
                    opt_pi.step()

        # Update value net on all turns
        N_all = f_obs.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N_all, device=device)
            for s in range(0, N_all, mb_size):
                bi = perm[s : s + mb_size]
                v_loss = 0.5 * ((critic(f_obs[bi]) - f_ret[bi]) ** 2).mean()
                opt_v.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_v.step()

        # Update adversary on adversary turns (Eq. 9)
        if use_srpo:
            adv_idx = torch.nonzero(f_is_adv, as_tuple=False).squeeze(-1)
            if adv_idx.numel() > 0:
                a_adv = -f_adv[adv_idx]
                a_adv = (a_adv - a_adv.mean()) / (a_adv.std() + 1e-8)
                kl_coef = 1.0 / tau
                A = adv_idx.numel()
                for _ in range(epochs):
                    perm = torch.randperm(A, device=device)
                    for s in range(0, A, mb_size):
                        bi = adv_idx[perm[s : s + mb_size]]
                        ba = a_adv[perm[s : s + mb_size]]
                        da = adv_pi.masked_dist(f_obs[bi], f_leg[bi])
                        ratio = torch.exp(da.log_prob(f_act[bi]) - f_logp[bi])
                        pg = torch.min(ratio * ba, torch.clamp(ratio, 0.8, 1.2) * ba).mean()
                        with torch.no_grad():
                            dr = pi.masked_dist(f_obs[bi], f_leg[bi])
                            ref_lp = torch.log_softmax(dr.logits, dim=-1)
                        adv_lp = torch.log_softmax(da.logits, dim=-1)
                        kl = (torch.exp(adv_lp) * (adv_lp - ref_lp)).sum(dim=-1).mean()
                        loss_a = -pg + kl_coef * kl
                        opt_adv.zero_grad()
                        loss_a.backward()
                        nn.utils.clip_grad_norm_(adv_pi.parameters(), 0.5)
                        opt_adv.step()

    dt = time.time() - t0
    sp = evaluate_hanabi_pair(pi, pi, num_players, device, num_episodes=100, seed=5000 + seed)
    print(f"[Hanabi {num_players}p {method.upper():4s} tau={tau:g} seed={seed}] {n_iters*num_envs*rollout_len} steps in {dt:.1f}s | self-play={sp:.2f}", flush=True)
    return pi, sp, dt


def run_mode(num_players: int, num_seeds: int, total_steps: int, tau: float, ent_coef: float, device: torch.device, out_dir: str):
    hidden_dim = 128 if num_players == 2 else 256
    print(f"\n=== Hanabi {num_players}-player (3c/3r, hidden={hidden_dim}, tau={tau}, eps={ent_coef}) ===", flush=True)
    agents = []
    for s in range(num_seeds):
        pi, _, _ = train_hanabi_one(num_players, "ippo", 0.0, ent_coef, 100 + s, total_steps, device, hidden_dim=hidden_dim)
        agents.append((f"IPPO-{s}", pi))
    for s in range(num_seeds):
        pi, _, _ = train_hanabi_one(num_players, "srpo", tau, ent_coef, 200 + s, total_steps, device, hidden_dim=hidden_dim)
        agents.append((f"SRPO-{s}", pi))

    n = len(agents)
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            M[i, j] = evaluate_hanabi_pair(agents[i][1], agents[j][1], num_players, device, num_episodes=80, seed=7000 + i * 20 + j)

    def stats(start):
        b = M[start : start + num_seeds, start : start + num_seeds]
        tp = np.diag(b)
        cp = b[~np.eye(num_seeds, dtype=bool)]
        drop = 100.0 * (cp.mean() - tp.mean()) / max(abs(tp.mean()), 1e-6)
        return {"tp_m": float(tp.mean()), "tp_s": float(tp.std()), "cp_m": float(cp.mean()), "cp_s": float(cp.std()), "drop_pct": float(drop)}

    ippo_st = stats(0)
    srpo_st = stats(num_seeds)
    print(f"  IPPO: TP={ippo_st['tp_m']:.2f} +- {ippo_st['tp_s']:.2f} | CP={ippo_st['cp_m']:.2f} +- {ippo_st['cp_s']:.2f} | Drop={ippo_st['drop_pct']:+.1f}%", flush=True)
    print(f"  SRPO: TP={srpo_st['tp_m']:.2f} +- {srpo_st['tp_s']:.2f} | CP={srpo_st['cp_m']:.2f} +- {srpo_st['cp_s']:.2f} | Drop={srpo_st['drop_pct']:+.1f}%", flush=True)
    return {"num_players": num_players, "num_seeds": num_seeds, "matrix": M.tolist(), "labels": [a[0] for a in agents], "ippo": ippo_st, "srpo": srpo_st}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-seeds", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=600_000)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\hanabi_srpo\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running native Hanabi 3c/3r SRPO suite on {device}", flush=True)

    res2 = run_mode(2, args.num_seeds, args.total_steps, args.tau, args.ent_coef, device, args.out_dir)
    res4 = run_mode(4, args.num_seeds, args.total_steps, args.tau, args.ent_coef, device, args.out_dir)

    summary = {"total_steps": args.total_steps, "tau": args.tau, "ent_coef": args.ent_coef, "2p": res2, "4p": res4}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2x2 plot mirroring Paper 2 Figures 7 & 8
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for col, (res, title) in enumerate([(res2, "Hanabi 2-player (3c/3r)"), (res4, "Hanabi 4-player (3c/3r)")]):
        M = np.array(res["matrix"])
        k = res["num_seeds"]
        ax = axes[0, col]
        im = ax.imshow(M, cmap="inferno", aspect="auto")
        ax.axhline(k - 0.5, color="white", linewidth=1.5)
        ax.axvline(k - 0.5, color="white", linewidth=1.5)
        ax.set_xticks([k / 2 - 0.5, k + k / 2 - 0.5])
        ax.set_xticklabels(["IPPO", "SRPO"])
        ax.set_yticks([k / 2 - 0.5, k + k / 2 - 0.5])
        ax.set_yticklabels(["IPPO", "SRPO"])
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax2 = axes[1, col]
        vals = [res["ippo"]["tp_m"], res["ippo"]["cp_m"], res["srpo"]["tp_m"], res["srpo"]["cp_m"]]
        errs = [res["ippo"]["tp_s"], res["ippo"]["cp_s"], res["srpo"]["tp_s"], res["srpo"]["cp_s"]]
        ax2.bar([0, 1, 2, 3], vals, yerr=errs, color=["#2b6cb0", "#2b6cb0", "#dd6b20", "#dd6b20"], capsize=4, width=0.65)
        ax2.set_xticks([0, 1, 2, 3])
        ax2.set_xticklabels(["IPPO\nTP", "IPPO\nCP", "SRPO\nTP", "SRPO\nCP"])
        ax2.set_ylabel("Avg Score (max 9)")
        ax2.set_title(f"IPPO {res['ippo']['drop_pct']:+.1f}% vs SRPO {res['srpo']['drop_pct']:+.1f}%")
        ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "hanabi_srpo_results.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved Hanabi figure to {plot_path}", flush=True)


if __name__ == "__main__":
    main()
