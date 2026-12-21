"""
Reproduces Paper 2 (SRPO, arXiv:2602.21515v2) Section 6.2 & Appendix D.3:
PettingZoo MPE simple_tag_v3 (2 chasers, 1 runner, 2 static obstacles, discrete actions).

Protocol:
1. Train two independent runner policies ('seen' and 'unseen') adversarially against chasers.
2. Freeze 'runner_seen' so the task is purely collaborative for chasers.
3. Train N seeds of IPPO (eps=0.01) and N seeds of SRPO (tau=10.0, eps=0.01)
   under identical environment interaction budgets.
4. Evaluate (2N x 2N) cross-play matrices against BOTH 'runner_seen' and 'runner_unseen'
   and generate a 3-panel Figure 3 reproduction.
"""

import os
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
from pettingzoo.mpe import simple_tag_v3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


class VecSimpleTag:
    """Simple multi-instance wrapper around PettingZoo simple_tag_v3."""

    def __init__(self, num_envs: int = 16, max_cycles: int = 100, seed: int = 0, reward_scale: float = 0.1):
        self.num_envs = int(num_envs)
        self.max_cycles = int(max_cycles)
        self.reward_scale = float(reward_scale)
        self.envs = [
            simple_tag_v3.parallel_env(
                num_good=1, num_adversaries=2, num_obstacles=2,
                max_cycles=max_cycles, continuous_actions=False,
            )
            for _ in range(num_envs)
        ]
        self.seed_counter = seed * 1000
        self.chaser_obs_dim = 14
        self.runner_obs_dim = 12
        self.n_actions = 5

    def _next_seed(self) -> int:
        self.seed_counter += 1
        return self.seed_counter

    def reset(self):
        obs_c0 = np.zeros((self.num_envs, self.chaser_obs_dim), dtype=np.float32)
        obs_c1 = np.zeros((self.num_envs, self.chaser_obs_dim), dtype=np.float32)
        obs_r = np.zeros((self.num_envs, self.runner_obs_dim), dtype=np.float32)
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=self._next_seed())
            obs_c0[i] = o["adversary_0"]
            obs_c1[i] = o["adversary_1"]
            obs_r[i] = o["agent_0"]
        return obs_c0, obs_c1, obs_r

    def step(self, a_c0: np.ndarray, a_c1: np.ndarray, a_r: np.ndarray):
        obs_c0 = np.zeros((self.num_envs, self.chaser_obs_dim), dtype=np.float32)
        obs_c1 = np.zeros((self.num_envs, self.chaser_obs_dim), dtype=np.float32)
        obs_r = np.zeros((self.num_envs, self.runner_obs_dim), dtype=np.float32)
        r_c0 = np.zeros(self.num_envs, dtype=np.float32)
        r_c1 = np.zeros(self.num_envs, dtype=np.float32)
        r_run = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)

        for i, env in enumerate(self.envs):
            acts = {
                "adversary_0": int(a_c0[i]),
                "adversary_1": int(a_c1[i]),
                "agent_0": int(a_r[i]),
            }
            o, r, term, trunc, _ = env.step(acts)
            done = any(term.values()) or any(trunc.values()) or (len(o) < 3)
            r_c0[i] = r.get("adversary_0", 0.0) * self.reward_scale
            r_c1[i] = r.get("adversary_1", 0.0) * self.reward_scale
            r_run[i] = r.get("agent_0", 0.0) * self.reward_scale
            dones[i] = 1.0 if done else 0.0
            if done:
                o, _ = env.reset(seed=self._next_seed())
            obs_c0[i] = o["adversary_0"]
            obs_c1[i] = o["adversary_1"]
            obs_r[i] = o["agent_0"]
        return (obs_c0, obs_c1, obs_r), (r_c0, r_c1, r_run), dones


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_gae(rewards, values, next_value, dones, gamma=0.99, lam=0.95):
    T, E = rewards.shape
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(E, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - dones[t]
        next_val = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        adv[t] = last_gae
    return adv, adv + values


def ppo_update_agent(pi, critic, opt_pi, opt_v, obs, act, old_logp, adv, ret, clip_coef, ent_coef, epochs, mb_size):
    N = obs.shape[0]
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(epochs):
        perm = torch.randperm(N, device=obs.device)
        for s in range(0, N, mb_size):
            idx = perm[s : s + mb_size]
            dist = pi.dist(obs[idx])
            new_logp = dist.log_prob(act[idx])
            ent = dist.entropy().mean()
            ratio = torch.exp(new_logp - old_logp[idx])
            pg1 = ratio * adv_norm[idx]
            pg2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv_norm[idx]
            pg_loss = -torch.min(pg1, pg2).mean() - ent_coef * ent

            opt_pi.zero_grad()
            pg_loss.backward()
            nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
            opt_pi.step()

            v_loss = 0.5 * ((critic(obs[idx]) - ret[idx]) ** 2).mean()
            opt_v.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            opt_v.step()


def ppo_update_adversary(adv_pi, ref_pi, opt_adv, obs_other, act_other, old_logp_other, adv_self, tau, clip_coef, epochs, mb_size):
    N = obs_other.shape[0]
    neg_adv_norm = (-adv_self - (-adv_self).mean()) / (adv_self.std() + 1e-8)
    kl_coef = 1.0 / tau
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
            loss = adv_pg + kl_coef * kl
            opt_adv.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(adv_pi.parameters(), 0.5)
            opt_adv.step()


def train_runner(seed: int, total_steps: int, device: torch.device, num_envs: int = 16, rollout_len: int = 100, lr: float = 3e-4, ent_coef: float = 0.01):
    """Train a runner adversarially alongside two chasers (independent PPO)."""
    set_seed(seed)
    vec = VecSimpleTag(num_envs=num_envs, max_cycles=100, seed=seed)
    pi_c = [PolicyNet(14, 5, 128).to(device) for _ in range(2)]
    v_c = [ValueNet(14, 128).to(device) for _ in range(2)]
    pi_r = PolicyNet(12, 5, 128).to(device)
    v_r = ValueNet(12, 128).to(device)
    opt_pc = [torch.optim.Adam(p.parameters(), lr=lr, eps=1e-5) for p in pi_c]
    opt_vc = [torch.optim.Adam(v.parameters(), lr=lr, eps=1e-5) for v in v_c]
    opt_pr = torch.optim.Adam(pi_r.parameters(), lr=lr, eps=1e-5)
    opt_vr = torch.optim.Adam(v_r.parameters(), lr=lr, eps=1e-5)

    obs0, obs1, obsr = vec.reset()
    n_iters = max(1, total_steps // (num_envs * rollout_len))
    t0 = time.time()

    for _ in range(n_iters):
        b_oc = [torch.zeros((rollout_len, num_envs, 14), device=device) for _ in range(2)]
        b_ac = [torch.zeros((rollout_len, num_envs), dtype=torch.long, device=device) for _ in range(2)]
        b_lc = [torch.zeros((rollout_len, num_envs), device=device) for _ in range(2)]
        b_vc = [torch.zeros((rollout_len, num_envs), device=device) for _ in range(2)]
        b_rc = [torch.zeros((rollout_len, num_envs), device=device) for _ in range(2)]

        b_or = torch.zeros((rollout_len, num_envs, 12), device=device)
        b_ar = torch.zeros((rollout_len, num_envs), dtype=torch.long, device=device)
        b_lr = torch.zeros((rollout_len, num_envs), device=device)
        b_vr = torch.zeros((rollout_len, num_envs), device=device)
        b_rr = torch.zeros((rollout_len, num_envs), device=device)
        b_d = torch.zeros((rollout_len, num_envs), device=device)

        with torch.no_grad():
            for t in range(rollout_len):
                to0 = torch.from_numpy(obs0).to(device)
                to1 = torch.from_numpy(obs1).to(device)
                tor = torch.from_numpy(obsr).to(device)
                d0, d1, dr = pi_c[0].dist(to0), pi_c[1].dist(to1), pi_r.dist(tor)
                a0, a1, ar = d0.sample(), d1.sample(), dr.sample()
                b_oc[0][t], b_oc[1][t], b_or[t] = to0, to1, tor
                b_ac[0][t], b_ac[1][t], b_ar[t] = a0, a1, ar
                b_lc[0][t], b_lc[1][t], b_lr[t] = d0.log_prob(a0), d1.log_prob(a1), dr.log_prob(ar)
                b_vc[0][t], b_vc[1][t], b_vr[t] = v_c[0](to0), v_c[1](to1), v_r(tor)

                (obs0, obs1, obsr), (rc0, rc1, rr), dones = vec.step(
                    a0.cpu().numpy(), a1.cpu().numpy(), ar.cpu().numpy()
                )
                b_rc[0][t] = torch.from_numpy(rc0).to(device)
                b_rc[1][t] = torch.from_numpy(rc1).to(device)
                b_rr[t] = torch.from_numpy(rr).to(device)
                b_d[t] = torch.from_numpy(dones).to(device)

            nvc0 = v_c[0](torch.from_numpy(obs0).to(device))
            nvc1 = v_c[1](torch.from_numpy(obs1).to(device))
            nvr = v_r(torch.from_numpy(obsr).to(device))

        for i, nv in enumerate((nvc0, nvc1)):
            adv, ret = compute_gae(b_rc[i], b_vc[i], nv, b_d)
            ppo_update_agent(
                pi_c[i], v_c[i], opt_pc[i], opt_vc[i],
                b_oc[i].reshape(-1, 14), b_ac[i].reshape(-1), b_lc[i].reshape(-1),
                adv.reshape(-1), ret.reshape(-1), 0.2, ent_coef, 4, 256,
            )
        adv_r, ret_r = compute_gae(b_rr, b_vr, nvr, b_d)
        ppo_update_agent(
            pi_r, v_r, opt_pr, opt_vr,
            b_or.reshape(-1, 12), b_ar.reshape(-1), b_lr.reshape(-1),
            adv_r.reshape(-1), ret_r.reshape(-1), 0.2, ent_coef, 4, 256,
        )

    ev = eval_chaser_pair(pi_c[0], pi_c[1], pi_r, device, num_episodes=20, seed=9000 + seed)
    print(f"[Runner seed={seed}] {n_iters * num_envs * rollout_len} steps in {time.time()-t0:.1f}s | chaser_vs_runner={ev:.2f}", flush=True)
    pi_r.eval()
    return pi_r


@torch.no_grad()
def eval_chaser_pair(pi0, pi1, runner, device, num_episodes=30, seed=1000):
    vec = VecSimpleTag(num_envs=num_episodes, max_cycles=100, seed=seed)
    o0, o1, or_ = vec.reset()
    ep_sum = np.zeros(num_episodes, dtype=np.float64)
    for _ in range(100):
        a0 = pi0.dist(torch.from_numpy(o0).to(device)).sample().cpu().numpy()
        a1 = pi1.dist(torch.from_numpy(o1).to(device)).sample().cpu().numpy()
        ar = runner.dist(torch.from_numpy(or_).to(device)).sample().cpu().numpy()
        (o0, o1, or_), (rc0, rc1, _), _ = vec.step(a0, a1, ar)
        # Paper reports average reward of the two chasers (scaled by 0.1)
        ep_sum += 0.5 * (rc0 + rc1)
    return float(ep_sum.mean())


def train_chasers(method, tau, ent_coef, seed, runner, total_steps, device, num_envs=16, rollout_len=100, lr=3e-4):
    set_seed(seed)
    pis = [PolicyNet(14, 5, 128).to(device) for _ in range(2)]
    vs = [ValueNet(14, 128).to(device) for _ in range(2)]
    opt_p = [torch.optim.Adam(p.parameters(), lr=lr, eps=1e-5) for p in pis]
    opt_v = [torch.optim.Adam(v.parameters(), lr=lr, eps=1e-5) for v in vs]

    use_srpo = method == "srpo" and tau > 0.0
    if use_srpo:
        adv_pis = [PolicyNet(14, 5, 128).to(device) for _ in range(2)]
        adv_pis[0].load_state_dict(pis[1].state_dict())
        adv_pis[1].load_state_dict(pis[0].state_dict())
        opt_adv = [torch.optim.Adam(a.parameters(), lr=lr, eps=1e-5) for a in adv_pis]
        half = num_envs // 2
        vecs = [VecSimpleTag(half, 100, seed * 10 + 1), VecSimpleTag(half, 100, seed * 10 + 2)]
        states = [v.reset() for v in vecs]
    else:
        vec = VecSimpleTag(num_envs, 100, seed * 10 + 1)
        state = vec.reset()

    n_iters = max(1, total_steps // (num_envs * rollout_len))
    t0 = time.time()

    for _ in range(n_iters):
        if not use_srpo:
            o0, o1, or_ = state
            b_o = [torch.zeros((rollout_len, num_envs, 14), device=device) for _ in range(2)]
            b_a = [torch.zeros((rollout_len, num_envs), dtype=torch.long, device=device) for _ in range(2)]
            b_l = [torch.zeros((rollout_len, num_envs), device=device) for _ in range(2)]
            b_v = [torch.zeros((rollout_len, num_envs), device=device) for _ in range(2)]
            b_r = [torch.zeros((rollout_len, num_envs), device=device) for _ in range(2)]
            b_d = torch.zeros((rollout_len, num_envs), device=device)
            with torch.no_grad():
                for t in range(rollout_len):
                    to0, to1, tor = torch.from_numpy(o0).to(device), torch.from_numpy(o1).to(device), torch.from_numpy(or_).to(device)
                    d0, d1 = pis[0].dist(to0), pis[1].dist(to1)
                    a0, a1 = d0.sample(), d1.sample()
                    ar = runner.dist(tor).sample()
                    b_o[0][t], b_o[1][t] = to0, to1
                    b_a[0][t], b_a[1][t] = a0, a1
                    b_l[0][t], b_l[1][t] = d0.log_prob(a0), d1.log_prob(a1)
                    b_v[0][t], b_v[1][t] = vs[0](to0), vs[1](to1)
                    (o0, o1, or_), (rc0, rc1, _), dones = vec.step(a0.cpu().numpy(), a1.cpu().numpy(), ar.cpu().numpy())
                    b_r[0][t] = torch.from_numpy(rc0).to(device)
                    b_r[1][t] = torch.from_numpy(rc1).to(device)
                    b_d[t] = torch.from_numpy(dones).to(device)
                nv0, nv1 = vs[0](torch.from_numpy(o0).to(device)), vs[1](torch.from_numpy(o1).to(device))
            state = (o0, o1, or_)
            for i, nv in enumerate((nv0, nv1)):
                adv, ret = compute_gae(b_r[i], b_v[i], nv, b_d)
                ppo_update_agent(
                    pis[i], vs[i], opt_p[i], opt_v[i],
                    b_o[i].reshape(-1, 14), b_a[i].reshape(-1), b_l[i].reshape(-1),
                    adv.reshape(-1), ret.reshape(-1), 0.2, ent_coef, 4, 256,
                )
        else:
            half = num_envs // 2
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
                        b_rs[t] = torch.from_numpy(rc0 if i == 0 else rc1).to(device)
                        b_d[t] = torch.from_numpy(dones).to(device)
                    nv_s = vs[i](torch.from_numpy(o0 if i == 0 else o1).to(device))
                states[i] = (o0, o1, or_)
                adv, ret = compute_gae(b_rs, b_vs, nv_s, b_d)
                flat_adv = adv.reshape(-1)
                ppo_update_agent(
                    pis[i], vs[i], opt_p[i], opt_v[i],
                    b_os.reshape(-1, 14), b_as.reshape(-1), b_ls.reshape(-1),
                    flat_adv, ret.reshape(-1), 0.2, ent_coef, 4, 256,
                )
                ppo_update_adversary(
                    adv_pis[i], pis[other_i], opt_adv[i],
                    b_oo.reshape(-1, 14), b_ao.reshape(-1), b_lo.reshape(-1),
                    flat_adv, tau, 0.2, 4, 256,
                )

    dt = time.time() - t0
    sc = eval_chaser_pair(pis[0], pis[1], runner, device, num_episodes=20, seed=5000 + seed)
    print(f"[{method.upper()} tau={tau:g} eps={ent_coef:g} seed={seed}] {n_iters * num_envs * rollout_len} steps in {dt:.1f}s | seen_R={sc:.2f}", flush=True)
    return pis, dt


def compute_matrix(agents, runner, device, num_episodes=24):
    n = len(agents)
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            M[i, j] = eval_chaser_pair(agents[i][1], agents[j][2], runner, device, num_episodes=num_episodes, seed=7000 + i * 50 + j)
    return M


def block_stats(M, start, count):
    b = M[start : start + count, start : start + count]
    tp = np.diag(b)
    cp = b[~np.eye(count, dtype=bool)]
    return float(tp.mean()), float(tp.std()), float(cp.mean()), float(cp.std())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner-steps", type=int, default=200_000)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\tag_srpo\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running Tag (simple_tag_v3) SRPO suite on {device}", flush=True)

    # Stage 1: train seen & unseen runners
    runner_seen = train_runner(seed=10, total_steps=args.runner_steps, device=device)
    runner_unseen = train_runner(seed=99, total_steps=args.runner_steps, device=device)
    torch.save(runner_seen.state_dict(), os.path.join(args.out_dir, "runner_seen.pt"))
    torch.save(runner_unseen.state_dict(), os.path.join(args.out_dir, "runner_unseen.pt"))

    # Stage 2: train IPPO & SRPO chasers against fixed runner_seen
    agents = []
    for s in range(args.num_seeds):
        pis, _ = train_chasers("ippo", 0.0, args.ent_coef, 100 + s, runner_seen, args.total_steps, device)
        agents.append((f"IPPO-{s}", pis[0], pis[1]))
    for s in range(args.num_seeds):
        pis, _ = train_chasers("srpo", args.tau, args.ent_coef, 200 + s, runner_seen, args.total_steps, device)
        agents.append((f"SRPO-{s}", pis[0], pis[1]))

    # Stage 3: cross-play matrices against seen & unseen runners
    print("\nEvaluating cross-play matrices (seen & unseen runners)...", flush=True)
    M_seen = compute_matrix(agents, runner_seen, device, num_episodes=30)
    M_unseen = compute_matrix(agents, runner_unseen, device, num_episodes=30)

    n = args.num_seeds
    s_ippo = block_stats(M_seen, 0, n)
    s_srpo = block_stats(M_seen, n, n)
    u_ippo = block_stats(M_unseen, 0, n)
    u_srpo = block_stats(M_unseen, n, n)

    def pct(tp, cp):
        return 100.0 * (cp - tp) / max(abs(tp), 1e-6)

    stats = {
        "seen": {
            "ippo": {"tp_m": s_ippo[0], "tp_s": s_ippo[1], "cp_m": s_ippo[2], "cp_s": s_ippo[3], "drop_pct": pct(s_ippo[0], s_ippo[2])},
            "srpo": {"tp_m": s_srpo[0], "tp_s": s_srpo[1], "cp_m": s_srpo[2], "cp_s": s_srpo[3], "drop_pct": pct(s_srpo[0], s_srpo[2])},
        },
        "unseen": {
            "ippo": {"tp_m": u_ippo[0], "tp_s": u_ippo[1], "cp_m": u_ippo[2], "cp_s": u_ippo[3], "drop_pct": pct(u_ippo[0], u_ippo[2])},
            "srpo": {"tp_m": u_srpo[0], "tp_s": u_srpo[1], "cp_m": u_srpo[2], "cp_s": u_srpo[3], "drop_pct": pct(u_srpo[0], u_srpo[2])},
        },
    }
    print(json.dumps(stats, indent=2), flush=True)

    summary = {
        "device": str(device),
        "runner_steps": args.runner_steps,
        "total_steps": args.total_steps,
        "num_seeds": n,
        "tau": args.tau,
        "ent_coef": args.ent_coef,
        "stats": stats,
        "labels": [a[0] for a in agents],
        "M_seen": M_seen.tolist(),
        "M_unseen": M_unseen.tolist(),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 3-panel plot mirroring Paper 2 Figure 3
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, M, title in [(axes[0], M_seen, "(i) Observed Runner"), (axes[1], M_unseen, "(ii) Unseen Runner")]:
        im = ax.imshow(M, cmap="inferno", aspect="auto")
        ax.axhline(n - 0.5, color="white", linewidth=1.5)
        ax.axvline(n - 0.5, color="white", linewidth=1.5)
        ax.set_xticks([n / 2 - 0.5, n + n / 2 - 0.5])
        ax.set_xticklabels(["IPPO\nChaser 2", f"SRPO (τ={args.tau:g})\nChaser 2"])
        ax.set_yticks([n / 2 - 0.5, n + n / 2 - 0.5])
        ax.set_yticklabels(["IPPO\nChaser 1", f"SRPO (τ={args.tau:g})\nChaser 1"])
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    vals = [
        s_ippo[0], s_ippo[2], s_srpo[0], s_srpo[2],
        u_ippo[0], u_ippo[2], u_srpo[0], u_srpo[2],
    ]
    errs = [
        s_ippo[1], s_ippo[3], s_srpo[1], s_srpo[3],
        u_ippo[1], u_ippo[3], u_srpo[1], u_srpo[3],
    ]
    colors = ["#2b6cb0", "#2b6cb0", "#dd6b20", "#dd6b20", "#2b6cb0", "#2b6cb0", "#dd6b20", "#dd6b20"]
    x = np.array([0, 1, 2, 3, 4.8, 5.8, 6.8, 7.8])
    ax.bar(x, vals, yerr=errs, color=colors, capsize=3, width=0.72)
    ax.set_xticks(x)
    ax.set_xticklabels(["IPPO\nTP", "IPPO\nCP", "SRPO\nTP", "SRPO\nCP", "IPPO\nTP", "IPPO\nCP", "SRPO\nTP", "SRPO\nCP"], fontsize=8)
    ax.axvline(3.9, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("(iii) TP vs CP (Left: Seen, Right: Unseen)")
    ax.set_ylabel("Avg Chaser Reward (scaled 0.1)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "tag_srpo_results.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved Tag plot to {plot_path}", flush=True)


if __name__ == "__main__":
    main()
