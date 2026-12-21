"""
5 MARL Algorithms for Stage 3 Multi-Mobile-Sensor Cooperative Coverage:
  1. MAPPO          (CTDE centralized critic + parameter-sharing MLP actor)
  2. QMIX           (Non-robust monotonic value factorization)
  3. DrIGM-QMIX(TV) (ICLR 2026 TV-uncertainty robust Bellman + QMIX mixer)
  4. SRPO (Fixed τ) (NeurIPS 2026 Oral decentralized IPPO + shared adversary, fixed τ)
  5. ASRA-MAPPO     (Ours: CTDE + Local Comm-Masked Multi-Head Attention + KL-Feedback Adaptive τ_t)
"""

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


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


# -------------------------
# Networks
# -------------------------
class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, n_actions), std=0.01),
        )

    def dist(self, obs: torch.Tensor, nbr: torch.Tensor = None, mask: torch.Tensor = None) -> Categorical:
        return Categorical(logits=self.net(obs))


class LocalAttnPolicy(nn.Module):
    """
    Decentralized actor with lightweight Local Communication-Masked Multi-Head Attention.
    Aggregates neighbor relative features strictly within R_c (via comm_mask).
    At deployment, takes ONLY local obs + local neighbor features (zero centralized state).
    """

    def __init__(self, obs_dim: int, nbr_dim: int, n_actions: int, hidden_dim: int = 128, attn_dim: int = 64, n_heads: int = 2):
        super().__init__()
        assert attn_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.attn_dim = attn_dim

        self.ego_enc = nn.Sequential(layer_init(nn.Linear(obs_dim, attn_dim)), nn.ReLU())
        self.nbr_enc = nn.Sequential(layer_init(nn.Linear(nbr_dim, attn_dim)), nn.ReLU())
        self.wq = layer_init(nn.Linear(attn_dim, attn_dim))
        self.wk = layer_init(nn.Linear(attn_dim, attn_dim))
        self.wv = layer_init(nn.Linear(attn_dim, attn_dim))
        self.proj_out = layer_init(nn.Linear(attn_dim, attn_dim))

        self.head = nn.Sequential(
            layer_init(nn.Linear(attn_dim * 2, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, n_actions), std=0.01),
        )

    def dist(self, obs: torch.Tensor, nbr: torch.Tensor, mask: torch.Tensor) -> Categorical:
        """
        obs:  (B, obs_dim)
        nbr:  (B, N, nbr_dim)   neighbor features relative to ego agent
        mask: (B, N) bool       True for valid in-range alive neighbors (self always True)
        """
        B, N, _ = nbr.shape
        ego = self.ego_enc(obs)            # (B, D)
        nf = self.nbr_enc(nbr)             # (B, N, D)

        q = self.wq(ego).view(B, self.n_heads, 1, self.head_dim)              # (B, H, 1, d)
        k = self.wk(nf).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)
        v = self.wv(nf).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, N, d)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, 1, N)
        attn_mask = mask.view(B, 1, 1, N)
        scores = scores.masked_fill(~attn_mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, self.attn_dim)
        ctx = F.relu(self.proj_out(ctx))

        logits = self.head(torch.cat([ego, ctx], dim=-1))
        return Categorical(logits=logits)


class ValueNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(in_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class QNet(nn.Module):
    """Batched parameter-sharing Q-network with agent-ID one-hot."""

    def __init__(self, obs_dim: int, n_agents: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.register_buffer("eye", torch.eye(n_agents))
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_agents, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (B, N, obs_dim)
        B, N, _ = obs.shape
        ids = self.eye.unsqueeze(0).expand(B, N, N)
        return self.net(torch.cat([obs, ids], dim=-1))


class MonotoneQMixer(nn.Module):
    def __init__(self, state_dim: int, n_agents: int, embed_dim: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def forward(self, qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # qs: (B, N), state: (B, state_dim)
        B = qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        h = F.elu(torch.bmm(qs.unsqueeze(1), w1) + b1)
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        return (torch.bmm(h, w2) + b2).squeeze(-1).squeeze(-1)


class DualGNet(nn.Module):
    """TV-uncertainty dual network eta_xi(state, joint_action) matching Paper 1 Eq. (17)."""

    def __init__(self, state_dim: int, n_agents: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.n_actions = n_actions
        self.s_enc = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.ReLU())
        self.a_enc = nn.Sequential(nn.Linear(n_agents * n_actions, hidden_dim), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, state: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        a_oh = F.one_hot(acts, num_classes=self.n_actions).float().reshape(state.shape[0], -1)
        return self.out(torch.cat([self.s_enc(state), self.a_enc(a_oh)], dim=-1)).squeeze(-1)


# -------------------------
# Unified Policy-Gradient Trainer (MAPPO, SRPO, ASRA-MAPPO)
# -------------------------
def train_pg_algo(
    algo: str,
    env_cls,
    num_agents: int,
    seed: int,
    total_steps: int,
    device: torch.device,
    num_envs: int = 32,
    rollout_len: int = 100,
    lr: float = 3e-4,
    ent_coef: float = 0.02,
    gamma: float = 0.99,
    lam_gae: float = 0.95,
    epochs: int = 4,
    mb_size: int = 512,
    fixed_tau: float = 10.0,
    tau_init: float = 2.0,
    kl_start: float = 0.12,
    kl_end: float = 0.005,
    eta_lam: float = 0.35,
):
    assert algo in ("mappo", "gat_mappo", "srpo", "sr_gat_mappo", "asra_mappo")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = env_cls(num_envs=num_envs, num_agents=num_agents, max_steps=100, seed=seed)
    obs_dim, nbr_dim, state_dim, n_actions = env.obs_dim, env.nbr_dim, env.state_dim, env.n_actions

    use_attn = algo in ("gat_mappo", "sr_gat_mappo", "asra_mappo")
    use_ctde = algo in ("mappo", "gat_mappo", "sr_gat_mappo", "asra_mappo")
    use_adv = algo in ("srpo", "sr_gat_mappo", "asra_mappo")
    adaptive_tau = algo == "asra_mappo"

    if use_attn:
        actor = LocalAttnPolicy(obs_dim, nbr_dim, n_actions).to(device)
        adv_actor = LocalAttnPolicy(obs_dim, nbr_dim, n_actions).to(device) if use_adv else None
    else:
        actor = MLPPolicy(obs_dim, n_actions).to(device)
        adv_actor = MLPPolicy(obs_dim, n_actions).to(device) if use_adv else None

    critic_in = state_dim if use_ctde else obs_dim
    critic = ValueNet(critic_in).to(device)
    opt_pi = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
    opt_v = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)

    if use_adv:
        adv_actor.load_state_dict(actor.state_dict())
        opt_adv = torch.optim.Adam(adv_actor.parameters(), lr=lr, eps=1e-5)
    dual = AdaptiveDualTau(tau_init=tau_init, eta_lam=eta_lam, lam_min=0.01, lam_max=500.0) if adaptive_tau else None

    obs, nbr, mask, st = env.reset()
    steps_per_iter = num_envs * rollout_len
    n_iters = max(1, total_steps // steps_per_iter)
    curve = []
    dynamics = []
    t0 = time.time()

    for it in range(1, n_iters + 1):
        adv_slot = np.random.randint(0, num_agents, size=num_envs) if use_adv else None
        if adaptive_tau:
            target_kl = cosine_kl_target(it / n_iters, kl_start, kl_end)
            cur_lam, cur_tau = dual.lam, dual.tau
        elif use_adv:
            target_kl, cur_tau, cur_lam = None, fixed_tau, 1.0 / fixed_tau
        else:
            target_kl, cur_tau, cur_lam = None, 0.0, 0.0

        b_obs = torch.zeros((rollout_len, num_envs, num_agents, obs_dim), device=device)
        b_nbr = torch.zeros((rollout_len, num_envs, num_agents, num_agents, nbr_dim), device=device)
        b_mask = torch.zeros((rollout_len, num_envs, num_agents, num_agents), dtype=torch.bool, device=device)
        b_st = torch.zeros((rollout_len, num_envs, state_dim), device=device)
        b_act = torch.zeros((rollout_len, num_envs, num_agents), dtype=torch.long, device=device)
        b_logp = torch.zeros((rollout_len, num_envs, num_agents), device=device)
        b_val = torch.zeros((rollout_len, num_envs, num_agents), device=device)
        b_rew = torch.zeros((rollout_len, num_envs, num_agents), device=device)
        b_done = torch.zeros((rollout_len, num_envs), device=device)
        b_is_adv = torch.zeros((rollout_len, num_envs, num_agents), dtype=torch.bool, device=device)

        ep_team_r = np.zeros(num_envs, dtype=np.float64)
        finished_r = []
        finished_cov = []

        with torch.no_grad():
            for t in range(rollout_len):
                to = torch.from_numpy(obs).to(device)
                tn = torch.from_numpy(nbr).to(device)
                tm = torch.from_numpy(mask).to(device)
                ts = torch.from_numpy(st).to(device)

                fo = to.reshape(num_envs * num_agents, obs_dim)
                fn = tn.reshape(num_envs * num_agents, num_agents, nbr_dim)
                fm = tm.reshape(num_envs * num_agents, num_agents)

                dm = actor.dist(fo, fn, fm)
                am = dm.sample()
                lm = dm.log_prob(am)

                if use_adv:
                    is_adv_np = np.zeros((num_envs, num_agents), dtype=bool)
                    is_adv_np[np.arange(num_envs), adv_slot] = True
                    ia_flat = torch.from_numpy(is_adv_np.reshape(-1)).to(device)
                    da = adv_actor.dist(fo[ia_flat], fn[ia_flat], fm[ia_flat])
                    aa = da.sample()
                    la = da.log_prob(aa)
                    am[ia_flat] = aa
                    lm[ia_flat] = la
                else:
                    is_adv_np = np.zeros((num_envs, num_agents), dtype=bool)

                if use_ctde:
                    v = critic(ts).unsqueeze(-1).expand(num_envs, num_agents)
                else:
                    v = critic(fo).view(num_envs, num_agents)

                b_obs[t], b_nbr[t], b_mask[t], b_st[t] = to, tn, tm, ts
                b_act[t] = am.view(num_envs, num_agents)
                b_logp[t] = lm.view(num_envs, num_agents)
                b_val[t] = v
                b_is_adv[t] = torch.from_numpy(is_adv_np).to(device)

                acts_np = b_act[t].cpu().numpy()
                (obs, nbr, mask, st), rew, dones, info = env.step(acts_np)
                b_rew[t] = torch.from_numpy(rew).to(device)
                b_done[t] = torch.from_numpy(dones.astype(np.float32)).to(device)

                ep_team_r += info["team_reward"]
                if np.any(dones):
                    finished_r.extend(ep_team_r[dones].tolist())
                    finished_cov.extend(info["coverage_rate"][dones].tolist())
                    ep_team_r[dones] = 0.0

            if use_ctde:
                nv = critic(torch.from_numpy(st).to(device)).unsqueeze(-1).expand(num_envs, num_agents)
            else:
                nv = critic(torch.from_numpy(obs).to(device).reshape(-1, obs_dim)).view(num_envs, num_agents)

        # GAE
        adv = torch.zeros_like(b_rew)
        last_gae = torch.zeros((num_envs, num_agents), device=device)
        for t in reversed(range(rollout_len)):
            nnt = (1.0 - b_done[t]).unsqueeze(-1)
            nxt = nv if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nxt * nnt - b_val[t]
            last_gae = delta + gamma * lam_gae * nnt * last_gae
            adv[t] = last_gae
        ret = adv + b_val

        f_obs = b_obs.reshape(-1, obs_dim)
        f_nbr = b_nbr.reshape(-1, num_agents, nbr_dim)
        f_mask = b_mask.reshape(-1, num_agents)
        f_st = b_st.unsqueeze(2).expand(rollout_len, num_envs, num_agents, state_dim).reshape(-1, state_dim)
        f_act = b_act.reshape(-1)
        f_lp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        f_is_adv = b_is_adv.reshape(-1)

        # Actor update (non-adversary samples)
        main_idx = torch.nonzero(~f_is_adv, as_tuple=False).squeeze(-1)
        ma = f_adv[main_idx]
        ma_n = (ma - ma.mean()) / (ma.std() + 1e-8)
        M = main_idx.numel()
        for _ in range(epochs):
            perm = torch.randperm(M, device=device)
            for s in range(0, M, mb_size):
                pidx = perm[s : s + mb_size]
                bi = main_idx[pidx]
                dist = actor.dist(f_obs[bi], f_nbr[bi], f_mask[bi])
                ratio = torch.exp(dist.log_prob(f_act[bi]) - f_lp[bi])
                pg = torch.min(ratio * ma_n[pidx], torch.clamp(ratio, 0.8, 1.2) * ma_n[pidx]).mean()
                loss = -pg - ent_coef * dist.entropy().mean()
                opt_pi.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_pi.step()

        # Critic update
        vc_in = f_st if use_ctde else f_obs
        N_all = vc_in.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N_all, device=device)
            for s in range(0, N_all, mb_size):
                bi = perm[s : s + mb_size]
                v_loss = 0.5 * ((critic(vc_in[bi]) - f_ret[bi]) ** 2).mean()
                opt_v.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_v.step()

        # Adversary update (SRPO / ASRA-MAPPO)
        actual_kl = 0.0
        if use_adv:
            adv_idx = torch.nonzero(f_is_adv, as_tuple=False).squeeze(-1)
            aa_r = -f_adv[adv_idx]
            aa_n = (aa_r - aa_r.mean()) / (aa_r.std() + 1e-8)
            A = adv_idx.numel()
            for _ in range(epochs):
                perm = torch.randperm(A, device=device)
                for s in range(0, A, mb_size):
                    pidx = perm[s : s + mb_size]
                    bi = adv_idx[pidx]
                    da = adv_actor.dist(f_obs[bi], f_nbr[bi], f_mask[bi])
                    ratio = torch.exp(da.log_prob(f_act[bi]) - f_lp[bi])
                    pg = torch.min(ratio * aa_n[pidx], torch.clamp(ratio, 0.8, 1.2) * aa_n[pidx]).mean()
                    with torch.no_grad():
                        dr = actor.dist(f_obs[bi], f_nbr[bi], f_mask[bi])
                        ref_lp = torch.log_softmax(dr.logits, dim=-1)
                    adv_lp = torch.log_softmax(da.logits, dim=-1)
                    kl = (torch.exp(adv_lp) * (adv_lp - ref_lp)).sum(dim=-1).mean()
                    loss_a = -pg + cur_lam * kl
                    opt_adv.zero_grad()
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(adv_actor.parameters(), 0.5)
                    opt_adv.step()

            with torch.no_grad():
                da_all = adv_actor.dist(f_obs[adv_idx], f_nbr[adv_idx], f_mask[adv_idx])
                dr_all = actor.dist(f_obs[adv_idx], f_nbr[adv_idx], f_mask[adv_idx])
                alp = torch.log_softmax(da_all.logits, dim=-1)
                rlp = torch.log_softmax(dr_all.logits, dim=-1)
                actual_kl = float((torch.exp(alp) * (alp - rlp)).sum(dim=-1).mean().item())
            if adaptive_tau:
                dual.update(actual_kl, target_kl)

        mean_r = float(np.mean(finished_r)) if finished_r else 0.0
        mean_cov = float(np.mean(finished_cov)) if finished_cov else 0.0
        curve.append({"step": it * steps_per_iter, "team_return": mean_r, "coverage_rate": mean_cov})
        if adaptive_tau:
            dynamics.append({
                "step": it * steps_per_iter,
                "tau_t": cur_tau,
                "actual_kl": actual_kl,
                "target_kl": target_kl,
                "ep_return": mean_r,
            })

    dt = time.time() - t0
    actor.eval()
    return actor, curve, dynamics, dt


# -------------------------
# Value-Factorization Trainer (QMIX, DrIGM-QMIX TV)
# -------------------------
def train_qmix_algo(
    algo: str,
    env_cls,
    num_agents: int,
    seed: int,
    total_steps: int,
    device: torch.device,
    num_envs: int = 16,
    rho: float = 0.2,
    lr: float = 5e-4,
    gamma: float = 0.99,
    batch_size: int = 64,
    buf_cap: int = 20000,
):
    assert algo in ("qmix", "drigm_qmix_tv")
    use_tv = algo == "drigm_qmix_tv"
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = env_cls(num_envs=num_envs, num_agents=num_agents, max_steps=100, seed=seed)
    obs_dim, state_dim, n_actions = env.obs_dim, env.state_dim, env.n_actions

    qnet = QNet(obs_dim, num_agents, n_actions, 128).to(device)
    tqnet = QNet(obs_dim, num_agents, n_actions, 128).to(device)
    tqnet.load_state_dict(qnet.state_dict())
    mixer = MonotoneQMixer(state_dim, num_agents, 32).to(device)
    tmixer = MonotoneQMixer(state_dim, num_agents, 32).to(device)
    tmixer.load_state_dict(mixer.state_dict())
    opt_q = torch.optim.RMSprop(list(qnet.parameters()) + list(mixer.parameters()), lr=lr, eps=1e-5)

    if use_tv:
        gnet = DualGNet(state_dim, num_agents, n_actions, 64).to(device)
        opt_g = torch.optim.Adam(gnet.parameters(), lr=1e-3)

    # Ring buffer in NumPy
    b_obs = np.zeros((buf_cap, num_agents, obs_dim), dtype=np.float32)
    b_nobs = np.zeros((buf_cap, num_agents, obs_dim), dtype=np.float32)
    b_st = np.zeros((buf_cap, state_dim), dtype=np.float32)
    b_nst = np.zeros((buf_cap, state_dim), dtype=np.float32)
    b_act = np.zeros((buf_cap, num_agents), dtype=np.int64)
    b_rew = np.zeros(buf_cap, dtype=np.float32)
    b_done = np.zeros(buf_cap, dtype=np.float32)
    ptr, size = 0, 0

    obs, _, _, st = env.reset()
    n_outer = max(1, total_steps // num_envs)
    eps_decay = int(0.65 * total_steps)
    target_freq = 2000
    g_step = 0
    ep_r = np.zeros(num_envs, dtype=np.float64)
    curve = []
    rec_r, rec_cov = [], []
    t0 = time.time()

    for it in range(1, n_outer + 1):
        eps = max(0.05, 1.0 - 0.95 * (g_step / max(1, eps_decay)))
        rand_mask = np.random.random((num_envs, num_agents)) < eps
        with torch.no_grad():
            g_acts = qnet(torch.from_numpy(obs).to(device)).argmax(dim=-1).cpu().numpy()
        r_acts = np.random.randint(0, n_actions, size=(num_envs, num_agents))
        acts = np.where(rand_mask, r_acts, g_acts)

        (nobs, _, _, nst), rew, dones, info = env.step(acts)
        team_r = info["team_reward"]

        # Store transitions
        for e in range(num_envs):
            b_obs[ptr], b_nobs[ptr] = obs[e], nobs[e]
            b_st[ptr], b_nst[ptr] = st[e], nst[e]
            b_act[ptr] = acts[e]
            b_rew[ptr] = team_r[e]
            b_done[ptr] = 1.0 if dones[e] else 0.0
            ptr = (ptr + 1) % buf_cap
            size = min(size + 1, buf_cap)

        ep_r += team_r
        if np.any(dones):
            rec_r.extend(ep_r[dones].tolist())
            rec_cov.extend(info["coverage_rate"][dones].tolist())
            ep_r[dones] = 0.0

        obs, st = nobs, nst
        g_step += num_envs

        if size >= batch_size and it % 2 == 0:
            idx = np.random.randint(0, size, size=batch_size)
            to = torch.from_numpy(b_obs[idx]).to(device)
            tno = torch.from_numpy(b_nobs[idx]).to(device)
            ts = torch.from_numpy(b_st[idx]).to(device)
            tns = torch.from_numpy(b_nst[idx]).to(device)
            ta = torch.from_numpy(b_act[idx]).to(device)
            tr = torch.from_numpy(b_rew[idx]).to(device)
            td = torch.from_numpy(b_done[idx]).to(device)

            if use_tv:
                with torch.no_grad():
                    nq_max = tqnet(tno).max(dim=-1)[0]
                    nq_tot = tmixer(nq_max, tns)
                eta = gnet(ts, ta)
                # Paper 1 Eq. (17) convex dual loss
                g_loss = torch.mean(F.relu(eta - nq_tot) - (1.0 - rho) * eta)
                opt_g.zero_grad()
                g_loss.backward()
                nn.utils.clip_grad_norm_(gnet.parameters(), 10.0)
                opt_g.step()

            qs = qnet(to).gather(2, ta.unsqueeze(-1)).squeeze(-1)
            q_tot = mixer(qs, ts)
            with torch.no_grad():
                nq_max = tqnet(tno).max(dim=-1)[0]
                nq_tot = tmixer(nq_max, tns)
                if use_tv:
                    eta = gnet(ts, ta)
                    target = tr + gamma * ((1.0 - rho) * eta - F.relu(eta - nq_tot)) * (1.0 - td)
                else:
                    target = tr + gamma * nq_tot * (1.0 - td)
            loss = F.mse_loss(q_tot, target)
            opt_q.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(qnet.parameters()) + list(mixer.parameters()), 10.0)
            opt_q.step()

        if g_step % target_freq < num_envs:
            tqnet.load_state_dict(qnet.state_dict())
            tmixer.load_state_dict(mixer.state_dict())

        if g_step % 10000 < num_envs and rec_r:
            curve.append({"step": g_step, "team_return": float(np.mean(rec_r[-64:])), "coverage_rate": float(np.mean(rec_cov[-64:]))})

    dt = time.time() - t0
    qnet.eval()
    return qnet, curve, [], dt
