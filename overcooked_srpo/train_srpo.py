"""
Minimal, faithful PyTorch implementation of IPPO and SRPO
(Algorithm 1, Eq. 8 & 9, Appendix C.2 & D.2) on the 5x5 Overcooked Gridworld.

Paper: 'Training Generalizable Collaborative Agents via Strategic Risk Aversion'
       (arXiv:2602.21515v2).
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

from overcooked_env import VecOvercookedEnv


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, n_actions), std=0.01),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward(obs))


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_gae(rewards, values, next_value, dones, gamma=0.99, lam=0.95):
    """
    rewards, values, dones: tensors of shape (T, E)
    next_value: tensor of shape (E,)
    """
    T, E = rewards.shape
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(E, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        if t == T - 1:
            next_nonterminal = 1.0 - dones[t]
            next_val = next_value
        else:
            next_nonterminal = 1.0 - dones[t]
            next_val = values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


@torch.no_grad()
def evaluate_pair(
    pi0: PolicyNet,
    pi1: PolicyNet,
    device: torch.device,
    num_episodes: int = 20,
    ep_len: int = 128,
    seed: int = 1000,
):
    env = VecOvercookedEnv(num_envs=num_episodes, max_steps=ep_len, seed=seed)
    obs0, obs1 = env.reset()
    team_r = np.zeros(num_episodes, dtype=np.float64)
    shared_r = np.zeros(num_episodes, dtype=np.float64)
    move_c0 = np.zeros(num_episodes, dtype=np.float64)
    move_c1 = np.zeros(num_episodes, dtype=np.float64)
    coll_c0 = np.zeros(num_episodes, dtype=np.float64)
    coll_c1 = np.zeros(num_episodes, dtype=np.float64)
    deliveries = np.zeros(num_episodes, dtype=np.float64)
    collisions = np.zeros(num_episodes, dtype=np.float64)

    for _ in range(ep_len):
        t0 = torch.from_numpy(obs0).to(device)
        t1 = torch.from_numpy(obs1).to(device)
        a0 = pi0.dist(t0).sample().cpu().numpy()
        a1 = pi1.dist(t1).sample().cpu().numpy()
        (obs0, obs1), _, _, info = env.step(a0, a1)
        team_r += info["team_reward"]
        shared_r += info["shared_reward"]
        move_c0 += info["move_cost"][:, 0]
        move_c1 += info["move_cost"][:, 1]
        coll_c0 += info["collision_cost"][:, 0]
        coll_c1 += info["collision_cost"][:, 1]
        deliveries += info["deliveries"]
        collisions += info["collisions"].sum(axis=1)

    return {
        "team_reward": float(team_r.mean()),
        "shared_reward": float(shared_r.mean()),
        "move_cost_0": float(move_c0.mean()),
        "move_cost_1": float(move_c1.mean()),
        "free_riding_delta": float(abs(move_c0.mean() - move_c1.mean())),
        "collision_cost_0": float(coll_c0.mean()),
        "collision_cost_1": float(coll_c1.mean()),
        "deliveries": float(deliveries.mean()),
        "collisions": float(collisions.mean()),
    }


def rollout_pair(
    env: VecOvercookedEnv,
    obs_state: tuple,
    pi_self: PolicyNet,
    pi_other: PolicyNet,
    critic_self: ValueNet,
    rollout_len: int,
    device: torch.device,
    record_other: bool = True,
):
    """Collect rollout where pi_self controls slot 0 and pi_other controls slot 1."""
    E = env.num_envs
    obs_dim = env.obs_dim
    obs0_np, obs1_np = obs_state

    buf_obs_self = torch.zeros((rollout_len, E, obs_dim), device=device)
    buf_act_self = torch.zeros((rollout_len, E), dtype=torch.long, device=device)
    buf_logp_self = torch.zeros((rollout_len, E), device=device)
    buf_val_self = torch.zeros((rollout_len, E), device=device)
    buf_rew_self = torch.zeros((rollout_len, E), device=device)
    buf_done = torch.zeros((rollout_len, E), device=device)

    buf_obs_other = torch.zeros((rollout_len, E, obs_dim), device=device) if record_other else None
    buf_act_other = torch.zeros((rollout_len, E), dtype=torch.long, device=device) if record_other else None
    buf_logp_other = torch.zeros((rollout_len, E), device=device) if record_other else None

    ep_team_rewards = []
    ep_move_c0 = []
    ep_move_c1 = []
    running_team = np.zeros(E, dtype=np.float64)
    running_mc0 = np.zeros(E, dtype=np.float64)
    running_mc1 = np.zeros(E, dtype=np.float64)

    with torch.no_grad():
        for t in range(rollout_len):
            t_obs0 = torch.from_numpy(obs0_np).to(device)
            t_obs1 = torch.from_numpy(obs1_np).to(device)

            d0 = pi_self.dist(t_obs0)
            a0 = d0.sample()
            logp0 = d0.log_prob(a0)
            v0 = critic_self(t_obs0)

            d1 = pi_other.dist(t_obs1)
            a1 = d1.sample()
            logp1 = d1.log_prob(a1)

            buf_obs_self[t] = t_obs0
            buf_act_self[t] = a0
            buf_logp_self[t] = logp0
            buf_val_self[t] = v0

            if record_other:
                buf_obs_other[t] = t_obs1
                buf_act_other[t] = a1
                buf_logp_other[t] = logp1

            (next_obs0_np, next_obs1_np), (r0, r1), dones, info = env.step(
                a0.cpu().numpy(), a1.cpu().numpy()
            )
            buf_rew_self[t] = torch.from_numpy(r0).to(device)
            buf_done[t] = torch.from_numpy(dones.astype(np.float32)).to(device)

            running_team += info["team_reward"]
            running_mc0 += info["move_cost"][:, 0]
            running_mc1 += info["move_cost"][:, 1]
            if np.any(dones):
                ep_team_rewards.extend(running_team[dones].tolist())
                ep_move_c0.extend(running_mc0[dones].tolist())
                ep_move_c1.extend(running_mc1[dones].tolist())
                running_team[dones] = 0.0
                running_mc0[dones] = 0.0
                running_mc1[dones] = 0.0

            obs0_np, obs1_np = next_obs0_np, next_obs1_np

        next_v0 = critic_self(torch.from_numpy(obs0_np).to(device))

    data = {
        "obs_self": buf_obs_self,
        "act_self": buf_act_self,
        "logp_self": buf_logp_self,
        "val_self": buf_val_self,
        "rew_self": buf_rew_self,
        "done": buf_done,
        "next_val_self": next_v0,
        "obs_other": buf_obs_other,
        "act_other": buf_act_other,
        "logp_other": buf_logp_other,
        "ep_team_rewards": ep_team_rewards,
        "ep_move_c0": ep_move_c0,
        "ep_move_c1": ep_move_c1,
    }
    return (obs0_np, obs1_np), data


def ppo_update_agent(
    pi: PolicyNet,
    critic: ValueNet,
    opt_pi: torch.optim.Optimizer,
    opt_v: torch.optim.Optimizer,
    obs: torch.Tensor,
    act: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ret: torch.Tensor,
    clip_coef: float,
    ent_coef: float,
    epochs: int,
    minibatch_size: int,
    max_grad_norm: float = 0.5,
):
    N = obs.shape[0]
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(epochs):
        perm = torch.randperm(N, device=obs.device)
        for start in range(0, N, minibatch_size):
            idx = perm[start : start + minibatch_size]
            dist = pi.dist(obs[idx])
            new_logp = dist.log_prob(act[idx])
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_logp - old_logp[idx])

            pg1 = ratio * adv_norm[idx]
            pg2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv_norm[idx]
            # Maximize L_CLIP + ent_coef * H_std  ==  Minimize -L_CLIP - ent_coef * H_std
            pg_loss = -torch.min(pg1, pg2).mean() - ent_coef * entropy

            opt_pi.zero_grad()
            pg_loss.backward()
            nn.utils.clip_grad_norm_(pi.parameters(), max_grad_norm)
            opt_pi.step()

            v_pred = critic(obs[idx])
            v_loss = 0.5 * ((v_pred - ret[idx]) ** 2).mean()
            opt_v.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            opt_v.step()


def ppo_update_adversary(
    adv_pi: PolicyNet,
    ref_pi: PolicyNet,
    opt_adv: torch.optim.Optimizer,
    obs_other: torch.Tensor,
    act_other: torch.Tensor,
    old_logp_other: torch.Tensor,
    adv_self: torch.Tensor,
    tau: float,
    clip_coef: float,
    epochs: int,
    minibatch_size: int,
    max_grad_norm: float = 0.5,
):
    """
    Adversary maximizes Eq. (9):
        L_bar_i = -L_CLIP_adv - (1 / tau) * KL(pi_phi || pi_theta_{-i})
    Minimizing -L_bar_i with -adv_self minimizes agent i's expected return
    subject to KL penalty to the real teammate's current policy.
    """
    N = obs_other.shape[0]
    neg_adv_norm = (-adv_self - (-adv_self).mean()) / (adv_self.std() + 1e-8)
    kl_coef = 1.0 / tau

    for _ in range(epochs):
        perm = torch.randperm(N, device=obs_other.device)
        for start in range(0, N, minibatch_size):
            idx = perm[start : start + minibatch_size]
            mb_obs = obs_other[idx]
            adv_logits = adv_pi(mb_obs)
            adv_log_probs = torch.log_softmax(adv_logits, dim=-1)
            adv_probs = torch.exp(adv_log_probs)
            adv_dist = Categorical(logits=adv_logits)

            new_logp = adv_dist.log_prob(act_other[idx])
            ratio = torch.exp(new_logp - old_logp_other[idx])

            pg1 = ratio * neg_adv_norm[idx]
            pg2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * neg_adv_norm[idx]
            adv_pg_loss = -torch.min(pg1, pg2).mean()

            with torch.no_grad():
                ref_log_probs = torch.log_softmax(ref_pi(mb_obs), dim=-1)
            # KL(phi_i || theta_{-i})
            kl = (adv_probs * (adv_log_probs - ref_log_probs)).sum(dim=-1).mean()

            loss = adv_pg_loss + kl_coef * kl
            opt_adv.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(adv_pi.parameters(), max_grad_norm)
            opt_adv.step()


def train_one_run(
    method: str,
    tau: float,
    ent_coef: float,
    seed: int,
    total_steps: int,
    device: torch.device,
    num_envs: int = 64,
    rollout_len: int = 128,
    lr: float = 3e-4,
    clip_coef: float = 0.2,
    epochs: int = 4,
    minibatch_size: int = 512,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    hidden_dim: int = 128,
    eval_interval_iters: int = 20,
):
    set_seed(seed)
    tmp_env = VecOvercookedEnv(num_envs=1, max_steps=128, seed=seed)
    obs_dim, n_actions = tmp_env.obs_dim, tmp_env.n_actions

    pis = [PolicyNet(obs_dim, n_actions, hidden_dim).to(device) for _ in range(2)]
    critics = [ValueNet(obs_dim, hidden_dim).to(device) for _ in range(2)]
    opt_pis = [torch.optim.Adam(p.parameters(), lr=lr, eps=1e-5) for p in pis]
    opt_vs = [torch.optim.Adam(c.parameters(), lr=lr, eps=1e-5) for c in critics]

    use_srpo = method == "srpo" and tau > 0.0
    if use_srpo:
        adv_pis = [PolicyNet(obs_dim, n_actions, hidden_dim).to(device) for _ in range(2)]
        # Warm-start each adversary at the corresponding teammate policy
        adv_pis[0].load_state_dict(pis[1].state_dict())
        adv_pis[1].load_state_dict(pis[0].state_dict())
        opt_advs = [torch.optim.Adam(a.parameters(), lr=lr, eps=1e-5) for a in adv_pis]

        half_envs = num_envs // 2
        envs_srpo = [
            VecOvercookedEnv(num_envs=half_envs, max_steps=128, seed=seed * 10 + 1),
            VecOvercookedEnv(num_envs=half_envs, max_steps=128, seed=seed * 10 + 2),
        ]
        obs_states = [e.reset() for e in envs_srpo]
    else:
        env_ippo = VecOvercookedEnv(num_envs=num_envs, max_steps=128, seed=seed * 10 + 1)
        obs_state = env_ippo.reset()

    steps_per_iter = num_envs * rollout_len
    num_iters = max(1, total_steps // steps_per_iter)

    history = {"iter": [], "env_steps": [], "eval_team_reward": [], "eval_free_riding_delta": [], "eval_deliveries": []}
    t0 = time.time()

    for it in range(1, num_iters + 1):
        if not use_srpo:
            # Shared rollout of (pi_0, pi_1) for exact fair env-step budget
            E = num_envs
            T = rollout_len
            obs0_np, obs1_np = obs_state
            b_obs = [torch.zeros((T, E, obs_dim), device=device) for _ in range(2)]
            b_act = [torch.zeros((T, E), dtype=torch.long, device=device) for _ in range(2)]
            b_logp = [torch.zeros((T, E), device=device) for _ in range(2)]
            b_val = [torch.zeros((T, E), device=device) for _ in range(2)]
            b_rew = [torch.zeros((T, E), device=device) for _ in range(2)]
            b_done = torch.zeros((T, E), device=device)

            with torch.no_grad():
                for t in range(T):
                    to0 = torch.from_numpy(obs0_np).to(device)
                    to1 = torch.from_numpy(obs1_np).to(device)
                    d0 = pis[0].dist(to0)
                    d1 = pis[1].dist(to1)
                    a0, a1 = d0.sample(), d1.sample()
                    b_obs[0][t], b_obs[1][t] = to0, to1
                    b_act[0][t], b_act[1][t] = a0, a1
                    b_logp[0][t], b_logp[1][t] = d0.log_prob(a0), d1.log_prob(a1)
                    b_val[0][t], b_val[1][t] = critics[0](to0), critics[1](to1)

                    (obs0_np, obs1_np), (r0, r1), dones, _ = env_ippo.step(
                        a0.cpu().numpy(), a1.cpu().numpy()
                    )
                    b_rew[0][t] = torch.from_numpy(r0).to(device)
                    b_rew[1][t] = torch.from_numpy(r1).to(device)
                    b_done[t] = torch.from_numpy(dones.astype(np.float32)).to(device)

                nv0 = critics[0](torch.from_numpy(obs0_np).to(device))
                nv1 = critics[1](torch.from_numpy(obs1_np).to(device))
            obs_state = (obs0_np, obs1_np)

            for i, nv in enumerate((nv0, nv1)):
                adv, ret = compute_gae(b_rew[i], b_val[i], nv, b_done, gamma, gae_lambda)
                ppo_update_agent(
                    pis[i], critics[i], opt_pis[i], opt_vs[i],
                    b_obs[i].reshape(-1, obs_dim),
                    b_act[i].reshape(-1),
                    b_logp[i].reshape(-1),
                    adv.reshape(-1),
                    ret.reshape(-1),
                    clip_coef, ent_coef, epochs, minibatch_size,
                )
        else:
            # SRPO: each agent i collects half_envs * rollout_len steps against adversary i
            # Snapshot teammate policies before updates for KL regularization consistency
            for i in range(2):
                other_i = 1 - i
                obs_states[i], data = rollout_pair(
                    envs_srpo[i], obs_states[i], pis[i], adv_pis[i], critics[i],
                    rollout_len, device, record_other=True,
                )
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
                ppo_update_adversary(
                    adv_pis[i], pis[other_i], opt_advs[i],
                    data["obs_other"].reshape(-1, obs_dim),
                    data["act_other"].reshape(-1),
                    data["logp_other"].reshape(-1),
                    flat_adv, tau, clip_coef, epochs, minibatch_size,
                )

        if it == 1 or it % eval_interval_iters == 0 or it == num_iters:
            ev = evaluate_pair(pis[0], pis[1], device, num_episodes=16, ep_len=128, seed=999 + it)
            history["iter"].append(it)
            history["env_steps"].append(it * steps_per_iter)
            history["eval_team_reward"].append(ev["team_reward"])
            history["eval_free_riding_delta"].append(ev["free_riding_delta"])
            history["eval_deliveries"].append(ev["deliveries"])

    elapsed = time.time() - t0
    final_ev = evaluate_pair(pis[0], pis[1], device, num_episodes=30, ep_len=128, seed=5555)
    print(
        f"[{method.upper()} tau={tau:g} eps={ent_coef:g} seed={seed}] "
        f"{num_iters * steps_per_iter} steps in {elapsed:.1f}s | "
        f"TeamR={final_ev['team_reward']:6.1f} | Deliv={final_ev['deliveries']:4.1f} | "
        f"MC=({final_ev['move_cost_0']:4.1f}, {final_ev['move_cost_1']:4.1f}) | "
        f"FR_delta={final_ev['free_riding_delta']:4.1f} | Coll={final_ev['collisions']:4.1f}",
        flush=True,
    )
    return pis, history, final_ev, elapsed


def compute_cross_play_matrix(agents_list, device, num_episodes=20, ep_len=128):
    """
    agents_list: list of (label, pi0, pi1).
    Returns matrix M where M[i, j] = team_reward of (agents_list[i].pi0, agents_list[j].pi1),
    and D[i, j] = free_riding_delta.
    """
    n = len(agents_list)
    M = np.zeros((n, n), dtype=np.float64)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            ev = evaluate_pair(
                agents_list[i][1], agents_list[j][2], device,
                num_episodes=num_episodes, ep_len=ep_len, seed=7000 + i * 100 + j,
            )
            M[i, j] = ev["team_reward"]
            D[i, j] = ev["free_riding_delta"]
    return M, D


def run_suite(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Running Overcooked SRPO suite on device={device}, total_steps={args.total_steps}", flush=True)

    # ---- Experiment 1: IPPO vs SRPO (tau=10, eps=0.1) cross-play matrix ----
    n_seeds = args.num_seeds
    agents_main = []
    histories = {"ippo": [], "srpo": []}
    final_evals = {"ippo": [], "srpo": []}
    train_times = {"ippo": [], "srpo": []}

    for s in range(n_seeds):
        pis, hist, fev, dt = train_one_run(
            "ippo", 0.0, args.ent_coef, seed=100 + s, total_steps=args.total_steps, device=device,
            eval_interval_iters=max(1, args.total_steps // (64 * 128 * 10)),
        )
        agents_main.append((f"IPPO-{s}", pis[0], pis[1]))
        histories["ippo"].append(hist)
        final_evals["ippo"].append(fev)
        train_times["ippo"].append(dt)

    for s in range(n_seeds):
        pis, hist, fev, dt = train_one_run(
            "srpo", args.tau, args.ent_coef, seed=200 + s, total_steps=args.total_steps, device=device,
            eval_interval_iters=max(1, args.total_steps // (64 * 128 * 10)),
        )
        agents_main.append((f"SRPO-{s}", pis[0], pis[1]))
        histories["srpo"].append(hist)
        final_evals["srpo"].append(fev)
        train_times["srpo"].append(dt)

    print(f"\nComputing {2*n_seeds}x{2*n_seeds} cross-play matrix...", flush=True)
    M_main, D_main = compute_cross_play_matrix(agents_main, device, num_episodes=25, ep_len=128)

    # TP = diagonal inside each method block; CP = off-diagonal inside each method block
    def block_stats(M, start, count):
        block = M[start : start + count, start : start + count]
        tp = np.diag(block)
        mask = ~np.eye(count, dtype=bool)
        cp = block[mask]
        return float(tp.mean()), float(tp.std()), float(cp.mean()), float(cp.std())

    ippo_tp_m, ippo_tp_s, ippo_cp_m, ippo_cp_s = block_stats(M_main, 0, n_seeds)
    srpo_tp_m, srpo_tp_s, srpo_cp_m, srpo_cp_s = block_stats(M_main, n_seeds, n_seeds)
    ippo_drop = 100.0 * (ippo_cp_m - ippo_tp_m) / max(abs(ippo_tp_m), 1e-6)
    srpo_drop = 100.0 * (srpo_cp_m - srpo_tp_m) / max(abs(srpo_tp_m), 1e-6)

    ippo_fr = float(np.mean([e["free_riding_delta"] for e in final_evals["ippo"]]))
    srpo_fr = float(np.mean([e["free_riding_delta"] for e in final_evals["srpo"]]))

    print("\n=== Main Cross-Play Summary ===", flush=True)
    print(f"IPPO (eps={args.ent_coef}): TP={ippo_tp_m:.1f} +- {ippo_tp_s:.1f} | CP={ippo_cp_m:.1f} +- {ippo_cp_s:.1f} | Drop={ippo_drop:+.1f}% | Mean FR delta={ippo_fr:.2f}")
    print(f"SRPO (tau={args.tau}, eps={args.ent_coef}): TP={srpo_tp_m:.1f} +- {srpo_tp_s:.1f} | CP={srpo_cp_m:.1f} +- {srpo_cp_s:.1f} | Drop={srpo_drop:+.1f}% | Mean FR delta={srpo_fr:.2f}")

    # ---- Experiment 2: tau ablation (reproducing Paper Fig. 2(ii)) ----
    tau_values = [0.0, 0.1, 1.0, 10.0, 100.0]
    ablation_summary = {}
    agents_abl = []
    if not args.skip_ablation:
        print("\n=== Running tau Ablation ===", flush=True)
        for tv in tau_values:
            method = "ippo" if tv == 0.0 else "srpo"
            tv_evals = []
            for s in range(args.ablation_seeds):
                pis, _, fev, _ = train_one_run(
                    method, tv, args.ent_coef, seed=300 + int(tv * 10) + s,
                    total_steps=args.total_steps, device=device,
                    eval_interval_iters=999999,
                )
                agents_abl.append((f"tau={tv:g}-{s}", pis[0], pis[1]))
                tv_evals.append(fev)
            ablation_summary[str(tv)] = {
                "mean_team_reward": float(np.mean([e["team_reward"] for e in tv_evals])),
                "mean_free_riding_delta": float(np.mean([e["free_riding_delta"] for e in tv_evals])),
                "mean_deliveries": float(np.mean([e["deliveries"] for e in tv_evals])),
                "evals": tv_evals,
            }
        M_abl, _ = compute_cross_play_matrix(agents_abl, device, num_episodes=20, ep_len=128)
    else:
        M_abl = np.zeros((0, 0))

    summary = {
        "device": str(device),
        "total_steps": args.total_steps,
        "num_seeds": n_seeds,
        "tau": args.tau,
        "ent_coef": args.ent_coef,
        "main_stats": {
            "ippo_tp_mean": ippo_tp_m,
            "ippo_tp_std": ippo_tp_s,
            "ippo_cp_mean": ippo_cp_m,
            "ippo_cp_std": ippo_cp_s,
            "ippo_drop_pct": ippo_drop,
            "ippo_free_riding_delta": ippo_fr,
            "srpo_tp_mean": srpo_tp_m,
            "srpo_tp_std": srpo_tp_s,
            "srpo_cp_mean": srpo_cp_m,
            "srpo_cp_std": srpo_cp_s,
            "srpo_drop_pct": srpo_drop,
            "srpo_free_riding_delta": srpo_fr,
            "ippo_mean_time_s": float(np.mean(train_times["ippo"])),
            "srpo_mean_time_s": float(np.mean(train_times["srpo"])),
        },
        "main_matrix": M_main.tolist(),
        "main_labels": [a[0] for a in agents_main],
        "final_evals": final_evals,
        "histories": histories,
        "tau_values": tau_values,
        "ablation_summary": ablation_summary,
        "ablation_matrix": M_abl.tolist(),
        "ablation_labels": [a[0] for a in agents_abl],
    }

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---- Plotting (mirrors Paper Fig. 2) ----
    ncols = 3 if not args.skip_ablation else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.8))

    # Panel (i): Cross-play matrix
    ax = axes[0]
    im = ax.imshow(M_main, cmap="inferno", aspect="auto")
    ax.axhline(n_seeds - 0.5, color="white", linewidth=1.5)
    ax.axvline(n_seeds - 0.5, color="white", linewidth=1.5)
    ax.set_xticks([n_seeds / 2 - 0.5, n_seeds + n_seeds / 2 - 0.5])
    ax.set_xticklabels(["IPPO\nAgent 2", f"SRPO (τ={args.tau:g})\nAgent 2"])
    ax.set_yticks([n_seeds / 2 - 0.5, n_seeds + n_seeds / 2 - 0.5])
    ax.set_yticklabels(["IPPO\nAgent 1", f"SRPO (τ={args.tau:g})\nAgent 1"])
    ax.set_title("(i) Cross-Play Matrix (Team Reward)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel (ii): tau ablation matrix (if run)
    if not args.skip_ablation:
        ax = axes[1]
        im2 = ax.imshow(M_abl, cmap="inferno", aspect="auto")
        k = args.ablation_seeds
        for b in range(1, len(tau_values)):
            ax.axhline(b * k - 0.5, color="white", linewidth=1.0, alpha=0.8)
            ax.axvline(b * k - 0.5, color="white", linewidth=1.0, alpha=0.8)
        centers = [b * k + k / 2 - 0.5 for b in range(len(tau_values))]
        t_labels = [f"{tv:g}" for tv in tau_values]
        ax.set_xticks(centers)
        ax.set_xticklabels(t_labels)
        ax.set_yticks(centers)
        ax.set_yticklabels(t_labels)
        ax.set_xlabel("τ (Risk Aversion)")
        ax.set_ylabel("τ (Risk Aversion)")
        ax.set_title("(ii) τ Ablation Cross-Play")
        plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
        bar_ax = axes[2]
    else:
        bar_ax = axes[1]

    # Panel (iii): TP vs CP bar chart
    x = np.arange(4)
    vals = [ippo_tp_m, ippo_cp_m, srpo_tp_m, srpo_cp_m]
    errs = [ippo_tp_s, ippo_cp_s, srpo_tp_s, srpo_cp_s]
    colors = ["#2b6cb0", "#2b6cb0", "#dd6b20", "#dd6b20"]
    bar_ax.bar(x, vals, yerr=errs, color=colors, alpha=0.9, capsize=4, width=0.65)
    bar_ax.set_xticks(x)
    bar_ax.set_xticklabels(["IPPO\nTP", "IPPO\nCP", "SRPO\nTP", "SRPO\nCP"])
    bar_ax.set_ylabel("Average Team Reward")
    bar_ax.set_title(f"(iii) TP vs CP (IPPO {ippo_drop:+.1f}%, SRPO {srpo_drop:+.1f}%)")
    bar_ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "overcooked_srpo_results.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved summary to {summary_path} and figure to {plot_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--num-seeds", type=int, default=6)
    parser.add_argument("--ablation-seeds", type=int, default=2)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--ent-coef", type=float, default=0.1)
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\overcooked_srpo\results")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()
