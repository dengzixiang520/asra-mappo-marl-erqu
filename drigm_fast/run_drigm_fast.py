"""
Fast batched 600-episode reproduction of Paper 1 (DrIGM, ICLR 2026) on SustainGym BuildingEnv.
Uses a single batched parameter-sharing DRQN with 6-dim agent-ID one-hot encoding
(standard QMIX/PyMARL implementation) -> ~45x faster updates than 6 separate CUDA loops,
finishing all 9 full 600-episode algorithms + Experiments 1-3 in ~25-35 min on RTX 4060.

Algorithms (official rho values from robust-coMARL evaluate_saved_networks.py PLOT_RHO_VALUES):
  - VDN   : Non-robust (0.0), rho-contam (0.008), TV (0.5)
  - QMIX  : Non-robust (0.0), rho-contam (0.008), TV (0.2)
  - QTRAN : Non-robust (0.0), rho-contam (0.02),  TV (0.2)

Evaluations:
  - Exp 1 (Climatic shifts)     : Env_1..Env_6 (Day 0..200)   -> Fig. 2
  - Exp 2 (Seasonal shifts)     : Env_1 (Day 260..364 & 400..600) -> Table 1
  - Exp 3 (Climatic + Seasonal) : Env_6 (Day 260..364 & 400..600) -> Table 2
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = r"d:\erqu\robust-coMARL"
sys.path.insert(0, REPO_DIR)

from configs.config import TRAINING_CONFIG, EVAL_CONFIGS, NETWORK_PARAMS
from environments.env_utils import create_environment, process_obs_dict_partial
from networks.networks import QMixer, GNetwork, JointActionValueNetwork, StateValueNetwork

PAPER_ORDER = [
    ("Training_Config", "Env_1\nTucson"),
    ("Hot_Humid_Miami", "Env_2\nTampa"),
    ("Very_Hot_Humid_Honolulu", "Env_3\nHonolulu"),
    ("Warm_Dry_ElPaso", "Env_4\nElPaso"),
    ("Cool_Marine_Seattle", "Env_5\nSeattle"),
    ("Cold_Chicago", "Env_6\nNewYork"),
]

RUN_SPECS = [
    {"id": "vdn_nr",      "fam": "VDN",   "mode": "contam", "rho": 0.0,   "label": "Non-robust"},
    {"id": "vdn_contam",  "fam": "VDN",   "mode": "contam", "rho": 0.008, "label": "Robust (rho-contam)"},
    {"id": "vdn_tv",      "fam": "VDN",   "mode": "tv",     "rho": 0.5,   "label": "Robust (TV)"},
    {"id": "qmix_nr",     "fam": "QMIX",  "mode": "contam", "rho": 0.0,   "label": "Non-robust"},
    {"id": "qmix_contam", "fam": "QMIX",  "mode": "contam", "rho": 0.008, "label": "Robust (rho-contam)"},
    {"id": "qmix_tv",     "fam": "QMIX",  "mode": "tv",     "rho": 0.2,   "label": "Robust (TV)"},
    {"id": "qtran_nr",    "fam": "QTRAN", "mode": "contam", "rho": 0.0,   "label": "Non-robust"},
    {"id": "qtran_contam","fam": "QTRAN", "mode": "contam", "rho": 0.02,  "label": "Robust (rho-contam)"},
    {"id": "qtran_tv",    "fam": "QTRAN", "mode": "tv",     "rho": 0.2,   "label": "Robust (TV)"},
]


class BatchedDRQN(nn.Module):
    """Parameter-sharing DRQN with agent-ID one-hot input for fast batched CUDA training."""

    def __init__(self, obs_dim: int, n_agents: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.fc1 = nn.Linear(obs_dim + n_actions + n_agents, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, n_actions)
        self.register_buffer("agent_eye", torch.eye(n_agents))

    def forward(self, obs_b: torch.Tensor, act_h_b: torch.Tensor, return_phi: bool = False):
        """
        obs_b:   (B, N, L, obs_dim)
        act_h_b: (B, N, L) long
        Returns: q (B, N, n_actions) [, phi (B, N, hidden_dim)]
        """
        B, N, L, _ = obs_b.shape
        act_oh = F.one_hot(act_h_b, num_classes=self.n_actions).float()
        id_oh = self.agent_eye.view(1, N, 1, N).expand(B, N, L, N)
        x = torch.cat([obs_b, act_oh, id_oh], dim=-1).view(B * N, L, -1)
        h = F.relu(self.fc1(x))
        out, _ = self.lstm(h)
        phi = out[:, -1, :]
        q = self.fc_out(F.relu(phi)).view(B, N, self.n_actions)
        if return_phi:
            return q, phi.view(B, N, -1)
        return q


class FastNumpyBuffer:
    def __init__(self, capacity, n_agents, hist_len, obs_dim, state_dim):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((capacity, n_agents, hist_len, obs_dim), dtype=np.float32)
        self.act_h = np.zeros((capacity, n_agents, hist_len), dtype=np.int64)
        self.n_obs = np.zeros((capacity, n_agents, hist_len, obs_dim), dtype=np.float32)
        self.n_act_h = np.zeros((capacity, n_agents, hist_len), dtype=np.int64)
        self.actions = np.zeros((capacity, n_agents), dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.n_states = np.zeros((capacity, state_dim), dtype=np.float32)

    def add(self, obs_h, act_h, acts, r, n_obs_h, n_act_h, done, st, n_st):
        i = self.ptr
        self.obs[i] = obs_h
        self.act_h[i] = act_h
        self.actions[i] = acts
        self.rewards[i] = r
        self.n_obs[i] = n_obs_h
        self.n_act_h[i] = n_act_h
        self.dones[i] = 1.0 if done else 0.0
        self.states[i] = st
        self.n_states[i] = n_st
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(device),
            torch.from_numpy(self.act_h[idx]).to(device),
            torch.from_numpy(self.actions[idx]).to(device),
            torch.from_numpy(self.rewards[idx]).to(device),
            torch.from_numpy(self.n_obs[idx]).to(device),
            torch.from_numpy(self.n_act_h[idx]).to(device),
            torch.from_numpy(self.dones[idx]).to(device),
            torch.from_numpy(self.states[idx]).to(device),
            torch.from_numpy(self.n_states[idx]).to(device),
        )


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(q_net, env, device, episode_seeds, hist_len=8, obs_dim=5):
    ep_rewards = []
    for s in episode_seeds:
        obs_dict, _ = env.reset(int(s))
        agent_list = list(env.agents)
        n_agents = len(agent_list)
        obs_h = np.zeros((n_agents, hist_len, obs_dim), dtype=np.float32)
        act_h = np.zeros((n_agents, hist_len), dtype=np.int64)
        partial = process_obs_dict_partial(obs_dict, env, obs_dim)
        for i, ag in enumerate(agent_list):
            obs_h[i, -1] = partial[ag]

        done = False
        total_r = 0.0
        while not done:
            to = torch.from_numpy(obs_h).unsqueeze(0).to(device)
            ta = torch.from_numpy(act_h).unsqueeze(0).to(device)
            acts = q_net(to, ta).squeeze(0).argmax(dim=-1).cpu().numpy()
            action_dict = {ag: int(acts[i]) for i, ag in enumerate(agent_list)}
            next_obs, rewards, dones, _, _ = env.step(action_dict)
            total_r += sum(rewards.values())
            done = any(dones.values())
            if done:
                break
            next_partial = process_obs_dict_partial(next_obs, env, obs_dim)
            obs_h[:, :-1] = obs_h[:, 1:]
            act_h[:, :-1] = act_h[:, 1:]
            for i, ag in enumerate(agent_list):
                obs_h[i, -1] = next_partial[ag]
                act_h[i, -1] = int(acts[i])
        ep_rewards.append(float(total_r))

    raw = np.array(ep_rewards, dtype=np.float64)
    norm = (raw + 9000.0) / 9000.0
    return {
        "raw_mean": float(raw.mean()),
        "raw_se": float(raw.std(ddof=1) / np.sqrt(len(raw))),
        "norm_mean": float(norm.mean()),
        "norm_se": float(norm.std(ddof=1) / np.sqrt(len(norm))),
    }


def train_one(spec, num_episodes, seed, device, out_dir):
    set_seed(seed)
    action_rng = np.random.default_rng(seed)
    env_rng = np.random.default_rng(seed)
    ep_seeds = env_rng.integers(0, 200, size=num_episodes, dtype=int).tolist()

    env = create_environment(TRAINING_CONFIG)
    n_agents = len(env.agents)
    agent_list = list(env.agents)
    n_actions = env.action_spaces[agent_list[0]].n
    obs_dim = NETWORK_PARAMS["obs_dim"]
    state_dim = NETWORK_PARAMS["state_dim"]
    hist_len = NETWORK_PARAMS["history_len"]
    hidden_dim = NETWORK_PARAMS["hidden_dim"]
    batch_size = NETWORK_PARAMS["batch_size"]
    gamma = NETWORK_PARAMS["gamma"]
    eps_start = NETWORK_PARAMS["epsilon_start"]
    eps_end = NETWORK_PARAMS["epsilon_end"]
    eps_decay = int(NETWORK_PARAMS["epsilon_decay"] * (num_episodes / 600.0))
    target_freq = int(25000 * (num_episodes / 600.0))
    update_freq = 8 if spec["mode"] == "tv" else 2

    fam = spec["fam"]
    mode = spec["mode"]
    rho = spec["rho"]
    is_qtran = fam == "QTRAN"

    q_net = BatchedDRQN(obs_dim, n_agents, n_actions, hidden_dim).to(device)
    t_net = BatchedDRQN(obs_dim, n_agents, n_actions, hidden_dim).to(device)
    t_net.load_state_dict(q_net.state_dict())

    if fam == "QMIX":
        mixer = QMixer(state_dim, NETWORK_PARAMS["mixing_embed_dim"], n_agents, device).to(device)
        t_mixer = QMixer(state_dim, NETWORK_PARAMS["mixing_embed_dim"], n_agents, device).to(device)
        t_mixer.load_state_dict(mixer.state_dict())
        opt_q = torch.optim.RMSprop(list(q_net.parameters()) + list(mixer.parameters()), lr=5e-4, eps=1e-5)
    elif fam == "QTRAN":
        joint_q = JointActionValueNetwork(n_agents, n_actions, hidden_dim=hidden_dim).to(device)
        t_joint_q = JointActionValueNetwork(n_agents, n_actions, hidden_dim=hidden_dim).to(device)
        t_joint_q.load_state_dict(joint_q.state_dict())
        v_net = StateValueNetwork(state_dim, n_agents, hidden_dim=hidden_dim).to(device)
        opt_q = torch.optim.RMSprop(q_net.parameters(), lr=5e-4, eps=1e-5)
        opt_qtran = torch.optim.Adam(list(joint_q.parameters()) + list(v_net.parameters()), lr=1e-3)
    else:
        opt_q = torch.optim.RMSprop(q_net.parameters(), lr=5e-4, eps=1e-5)

    if mode == "tv":
        g_net = GNetwork(state_dim, n_agents, n_actions, hidden_dim=hidden_dim).to(device)
        opt_g = torch.optim.Adam(g_net.parameters(), lr=1e-3)

    buf = FastNumpyBuffer(NETWORK_PARAMS["buffer_capacity"], n_agents, hist_len, obs_dim, state_dim)

    def mix_cur(chosen_q, st):
        if fam == "QMIX":
            return mixer.mix(chosen_q.unsqueeze(-1), st).squeeze(-1)
        return chosen_q.sum(dim=1)

    def mix_tgt(next_max_q, n_st):
        if fam == "QMIX":
            return t_mixer.mix(next_max_q.unsqueeze(-1), n_st).squeeze(-1)
        return next_max_q.sum(dim=1)

    def update_g_step():
        if buf.size < batch_size:
            return
        _, _, acts, _, n_obs, n_act_h, _, st, n_st = buf.sample(batch_size, device)
        with torch.no_grad():
            if is_qtran:
                n_qs, n_phis = t_net(n_obs, n_act_h, return_phi=True)
                n_opt_acts = n_qs.argmax(dim=-1)
                g_next, _ = t_joint_q(n_opt_acts, list(n_phis.unbind(dim=1)))
                g_next = g_next.squeeze(-1)
            else:
                n_max = t_net(n_obs, n_act_h).max(dim=-1)[0]
                g_next = mix_tgt(n_max, n_st)
        g_val = g_net(st, acts).squeeze(-1)
        # Paper 1 Eq. (17) convex dual objective
        g_loss = torch.mean(F.relu(g_val - g_next) - (1.0 - rho) * g_val)
        opt_g.zero_grad()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(g_net.parameters(), 10.0)
        opt_g.step()

    def update_q_step():
        if buf.size < batch_size:
            return
        obs_b, act_h_b, acts_b, rew_b, n_obs_b, n_act_h_b, done_b, st_b, n_st_b = buf.sample(batch_size, device)
        if is_qtran:
            all_q, phis = q_net(obs_b, act_h_b, return_phi=True)
            chosen_q = all_q.gather(2, acts_b.unsqueeze(-1)).squeeze(-1)
            vdn_sum = chosen_q.sum(dim=1)
            opt_acts = all_q.argmax(dim=-1)
            opt_q_sum = all_q.gather(2, opt_acts.unsqueeze(-1)).squeeze(-1).sum(dim=1)
            phi_list = [p.detach() for p in phis.unbind(dim=1)]

            q_jt, _ = joint_q(acts_b, phi_list)
            q_jt = q_jt.squeeze(-1)
            q_jt_opt, _ = joint_q(opt_acts, phi_list)
            q_jt_opt = q_jt_opt.squeeze(-1)
            v_val = v_net(st_b, phi_list).squeeze(-1)

            with torch.no_grad():
                n_qs, n_phis = t_net(n_obs_b, n_act_h_b, return_phi=True)
                n_opt_acts = n_qs.argmax(dim=-1)
                n_q_jt, _ = t_joint_q(n_opt_acts, list(n_phis.unbind(dim=1)))
                n_q_jt = n_q_jt.squeeze(-1)
                if mode == "tv":
                    eta = g_net(st_b, acts_b).squeeze(-1)
                    target = rew_b + gamma * ((1.0 - rho) * eta - F.relu(eta - n_q_jt)) * (1.0 - done_b)
                else:
                    target = rew_b + gamma * (1.0 - rho) * n_q_jt * (1.0 - done_b)

            l_td = F.mse_loss(q_jt, target)
            l_opt = torch.mean((opt_q_sum - q_jt_opt.detach() + v_val) ** 2)
            l_nopt = torch.mean(torch.clamp(vdn_sum - q_jt.detach() + v_val, max=0.0) ** 2)
            loss = l_td + l_opt + l_nopt

            opt_q.zero_grad()
            opt_qtran.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            torch.nn.utils.clip_grad_norm_(list(joint_q.parameters()) + list(v_net.parameters()), 10.0)
            opt_q.step()
            opt_qtran.step()
        else:
            all_q = q_net(obs_b, act_h_b)
            chosen_q = all_q.gather(2, acts_b.unsqueeze(-1)).squeeze(-1)
            q_tot = mix_cur(chosen_q, st_b)

            with torch.no_grad():
                n_max = t_net(n_obs_b, n_act_h_b).max(dim=-1)[0]
                n_q_tot = mix_tgt(n_max, n_st_b)
                if mode == "tv":
                    eta = g_net(st_b, acts_b).squeeze(-1)
                    target = rew_b + gamma * ((1.0 - rho) * eta - F.relu(eta - n_q_tot)) * (1.0 - done_b)
                else:
                    target = rew_b + gamma * (1.0 - rho) * n_q_tot * (1.0 - done_b)

            loss = F.mse_loss(q_tot, target)
            opt_q.zero_grad()
            loss.backward()
            all_p = list(q_net.parameters()) + (list(mixer.parameters()) if fam == "QMIX" else [])
            torch.nn.utils.clip_grad_norm_(all_p, 10.0)
            opt_q.step()

    t0 = time.time()
    global_step = 0
    train_rewards = []
    for ep in range(num_episodes):
        obs_dict, _ = env.reset(int(ep_seeds[ep]))
        state = np.asarray(obs_dict[0], dtype=np.float32)
        obs_h = np.zeros((n_agents, hist_len, obs_dim), dtype=np.float32)
        act_h = np.zeros((n_agents, hist_len), dtype=np.int64)
        partial = process_obs_dict_partial(obs_dict, env, obs_dim)
        for i, ag in enumerate(agent_list):
            obs_h[i, -1] = partial[ag]

        done = False
        ep_r = 0.0
        while not done:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * global_step / max(1, eps_decay))
            if action_rng.random() < eps:
                acts = action_rng.integers(0, n_actions, size=n_agents, dtype=np.int64)
            else:
                with torch.no_grad():
                    to = torch.from_numpy(obs_h).unsqueeze(0).to(device)
                    ta = torch.from_numpy(act_h).unsqueeze(0).to(device)
                    acts = q_net(to, ta).squeeze(0).argmax(dim=-1).cpu().numpy()

            action_dict = {ag: int(acts[i]) for i, ag in enumerate(agent_list)}
            next_obs_dict, rewards, dones, _, _ = env.step(action_dict)
            reward = float(sum(rewards.values()))
            done = any(dones.values())
            if done:
                break

            next_state = np.asarray(next_obs_dict[0], dtype=np.float32)
            next_partial = process_obs_dict_partial(next_obs_dict, env, obs_dim)
            n_obs_h = np.empty_like(obs_h)
            n_act_h = np.empty_like(act_h)
            n_obs_h[:, :-1] = obs_h[:, 1:]
            n_act_h[:, :-1] = act_h[:, 1:]
            for i, ag in enumerate(agent_list):
                n_obs_h[i, -1] = next_partial[ag]
                n_act_h[i, -1] = int(acts[i])

            buf.add(obs_h, act_h, acts, reward, n_obs_h, n_act_h, done, state, next_state)
            obs_h, act_h, state = n_obs_h, n_act_h, next_state
            ep_r += reward
            global_step += 1

            if global_step % update_freq == 0:
                if mode == "tv":
                    for _ in range(4):
                        update_g_step()
                    for _ in range(4):
                        update_q_step()
                else:
                    update_q_step()

            if global_step % target_freq == 0:
                t_net.load_state_dict(q_net.state_dict())
                if fam == "QMIX":
                    t_mixer.load_state_dict(mixer.state_dict())
                elif fam == "QTRAN":
                    t_joint_q.load_state_dict(joint_q.state_dict())

        train_rewards.append(ep_r)
        if (ep + 1) % 200 == 0:
            print(f"  [{spec['id']}] ep {ep+1}/{num_episodes} | recent20={np.mean(train_rewards[-20:]):.1f} | elapsed={time.time()-t0:.1f}s", flush=True)

    dt = time.time() - t0
    last20 = float(np.mean(train_rewards[-20:]))
    print(f"[{spec['id']:12s}] {fam:5s} {spec['label']:20s} rho={rho:<5g} | {num_episodes} eps in {dt:5.1f}s | last20={last20:8.1f}", flush=True)

    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(q_net.state_dict(), os.path.join(ckpt_dir, f"{spec['id']}.pt"))
    return q_net, train_rewards, dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\drigm_fast\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running fast batched DrIGM SustainGym suite ({len(RUN_SPECS)} runs x {args.episodes} eps) on {device}", flush=True)

    envs = {c["name"]: create_environment(c) for c in EVAL_CONFIGS}
    s1_seeds = np.random.default_rng(11).integers(0, 200, size=args.eval_episodes, dtype=int).tolist()
    s2_seeds = np.random.default_rng(22).integers(260, 364, size=args.eval_episodes, dtype=int).tolist()
    s2_paper_seeds = np.random.default_rng(33).integers(400, 600, size=args.eval_episodes, dtype=int).tolist()

    summary = {"episodes": args.episodes, "eval_episodes": args.eval_episodes, "seed": args.seed, "runs": {}}
    t_all = time.time()

    for spec in RUN_SPECS:
        q_net, train_rewards, dt = train_one(spec, args.episodes, args.seed, device, args.out_dir)

        exp1 = {cname: evaluate_model(q_net, envs[cname], device, s1_seeds) for cname, _ in PAPER_ORDER}
        exp2_w = evaluate_model(q_net, envs["Training_Config"], device, s2_seeds)
        exp2_p = evaluate_model(q_net, envs["Training_Config"], device, s2_paper_seeds)
        exp3_w = evaluate_model(q_net, envs["Cold_Chicago"], device, s2_seeds)
        exp3_p = evaluate_model(q_net, envs["Cold_Chicago"], device, s2_paper_seeds)

        summary["runs"][spec["id"]] = {
            "spec": spec,
            "elapsed_sec": round(dt, 2),
            "train_rewards": train_rewards,
            "exp1_climatic": exp1,
            "exp2_seasonal_d260_364": exp2_w,
            "exp2_seasonal_d400_600": exp2_p,
            "exp3_both_d260_364": exp3_w,
            "exp3_both_d400_600": exp3_p,
        }
        print(
            f"  -> Exp1 Env1={exp1['Training_Config']['norm_mean']:.3f}, Env6={exp1['Cold_Chicago']['norm_mean']:.3f} | "
            f"Exp2(d260)={exp2_w['norm_mean']:.3f}, Exp2(d400)={exp2_p['norm_mean']:.3f} | "
            f"Exp3(d260)={exp3_w['norm_mean']:.3f}, Exp3(d400)={exp3_p['norm_mean']:.3f}",
            flush=True,
        )

    summary["total_elapsed_sec"] = round(time.time() - t_all, 2)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot 1x3 panels matching Paper 1 Figure 2 (VDN, QMIX, QTRAN)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    style = {
        "Non-robust": ("#2b6cb0", "-"),
        "Robust (rho-contam)": ("#dd6b20", "--"),
        "Robust (TV)": ("#2f855a", "-"),
    }
    x = np.arange(len(PAPER_ORDER))
    xlabels = [lbl for _, lbl in PAPER_ORDER]

    for ax, fam in zip(axes, ["VDN", "QMIX", "QTRAN"]):
        for spec in RUN_SPECS:
            if spec["fam"] != fam:
                continue
            ev = summary["runs"][spec["id"]]["exp1_climatic"]
            means = [ev[c]["norm_mean"] for c, _ in PAPER_ORDER]
            ses = [ev[c]["norm_se"] for c, _ in PAPER_ORDER]
            color, ls = style[spec["label"]]
            ax.errorbar(x, means, yerr=ses, marker="o", linestyle=ls, color=color, capsize=3, linewidth=2, label=f"{spec['label']} (ρ={spec['rho']})")
        ax.set_title(f"{fam} ({args.episodes} eps)")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylabel("Normalized Team Return")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "drigm_full600_fig2.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nAll 9 runs + Exp 1-3 finished in {summary['total_elapsed_sec']:.1f}s! Plot: {plot_path}", flush=True)


if __name__ == "__main__":
    main()
