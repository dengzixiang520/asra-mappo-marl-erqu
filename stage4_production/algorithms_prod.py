"""
Stage 4 Production Algorithms (100% Information Parity: ALL PG & Q algos receive agent_id one-hot!):

Core baselines (Exp 1 & 2):
  - mappo            : CTDE MLP + agent_id
  - qmix             : Monotonic value factorization + agent_id
  - drigm_qmix_tv    : ICLR 2026 TV-robust value factorization (rho=0.2) + agent_id
  - wall_mappo       : ICML 2025 Wolfpack cooperative adversarial defense MAPPO + agent_id
  - srpo             : NeurIPS 2026 Oral IPPO + fixed tau=10 + agent_id

Ablations & Ours (Part 0 & Exp 3):
  - gat_mappo             : CTDE + LocalAttn + agent_id (no risk aversion)
  - sr_gat_mappo          : CTDE + LocalAttn + agent_id + fixed tau (0.5 / 10 / 50)
  - timedecay_gat_mappo   : Open-loop cosine tau(t): 10.0 -> 0.5 (no KL feedback)
  - asra_mappo_noreg      : Soft-capped rel-KL [0.05, 15.0] + RiskMix + LN-LocalAttn
  - asra_mappo_noriskmix  : Same as fixedNoiseReg WITHOUT RiskMix (p_adv=1.0)
  - asra_mappo_fixedreg   : FULL with FIXED continuous-only obs_reg (stored directly in PPO buffer!)

Key v4 bugfixes:
  1. Fair `agent_id` one-hot concatenated inside every PG Actor & Critic (matches QNet).
  2. `obs_reg` perturbs ONLY continuous features: obs[:, :2], obs[:, -6:-2], nbr[:, :, :3],
     and stores the exact noisy tensors in PPO buffer so logp_old and logp_new match identically.
  3. Soft dual bounds: tau_init=2.0, eta_lam=0.35, lam_min=0.067 (tau_max=15.0),
     lam_max=20.0 (tau_min=0.05), cosine delta_KL: kl_start -> 0.005.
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


def cosine_schedule(progress: float, start: float, end: float) -> float:
    p = max(0.0, min(1.0, progress))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p))


def risk_mix_prob(progress: float, hold_frac: float = 0.6, p_end: float = 0.25) -> float:
    if progress <= hold_frac:
        return 1.0
    t = min(1.0, (progress - hold_frac) / max(1e-6, 1.0 - hold_frac))
    return 1.0 - (1.0 - p_end) * t


class AdaptiveDualTauV4:
    """Soft-bounded relative-KL Lagrangian dual: tau in [0.05, 15.0]."""

    def __init__(self, tau_init=2.0, eta_lam=0.35, lam_min=0.067, lam_max=20.0):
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
            np.clip(self.log_lam + self.eta_lam * rel_err, self.log_lam_min, self.log_lam_max)
        )
        return self.tau


def apply_continuous_obs_reg(obs: torch.Tensor, nbr: torch.Tensor, std: float):
    """
    Applies Gaussian smoothing noise ONLY to continuous sensor features:
      - obs[:, :2]     (self normalized coordinates)
      - obs[:, -6:-2]  (coarse 2x2 sector AoI staleness mean)
      - nbr[:, :, :3]  (relative dr, dc, dist)
    Leaves ALL binary obstacle/target/dropped masks and agent_id untouched.
    """
    if std <= 0.0:
        return obs, nbr
    o_n = obs.clone()
    n_n = nbr.clone()
    o_n[:, :2] = o_n[:, :2] + torch.randn_like(o_n[:, :2]) * std
    o_n[:, -6:-2] = o_n[:, -6:-2] + torch.randn_like(o_n[:, -6:-2]) * std
    n_n[:, :, :3] = n_n[:, :, :3] + torch.randn_like(n_n[:, :, :3]) * std
    return o_n, n_n


def make_agent_ids(batch_envs: int, num_agents: int, device: torch.device) -> torch.Tensor:
    eye = torch.eye(num_agents, device=device)
    return eye.unsqueeze(0).expand(batch_envs, num_agents, num_agents).reshape(batch_envs * num_agents, num_agents)


# -------------------------
# Networks (all with agent_id one-hot parity)
# -------------------------
class MLPPolicyID(nn.Module):
    def __init__(self, obs_dim: int, n_agents: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.n_agents = n_agents
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim + n_agents, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, n_actions), std=0.01),
        )

    def forward_logits(self, obs: torch.Tensor, nbr: torch.Tensor, mask: torch.Tensor, aid: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, aid], dim=-1))

    def dist(self, obs: torch.Tensor, nbr: torch.Tensor, mask: torch.Tensor, aid: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward_logits(obs, nbr, mask, aid))


class LocalAttnPolicyID(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        nbr_dim: int,
        n_agents: int,
        n_actions: int,
        hidden_dim: int = 128,
        attn_dim: int = 64,
        n_heads: int = 2,
        use_layernorm: bool = False,
    ):
        super().__init__()
        assert attn_dim % n_heads == 0
        self.n_agents = n_agents
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.attn_dim = attn_dim

        in_dim = obs_dim + n_agents
        if use_layernorm:
            self.ego_enc = nn.Sequential(layer_init(nn.Linear(in_dim, attn_dim)), nn.LayerNorm(attn_dim), nn.ReLU())
            self.nbr_enc = nn.Sequential(layer_init(nn.Linear(nbr_dim, attn_dim)), nn.LayerNorm(attn_dim), nn.ReLU())
            self.ctx_ln = nn.LayerNorm(attn_dim)
        else:
            self.ego_enc = nn.Sequential(layer_init(nn.Linear(in_dim, attn_dim)), nn.ReLU())
            self.nbr_enc = nn.Sequential(layer_init(nn.Linear(nbr_dim, attn_dim)), nn.ReLU())
            self.ctx_ln = nn.Identity()

        self.wq = layer_init(nn.Linear(attn_dim, attn_dim))
        self.wk = layer_init(nn.Linear(attn_dim, attn_dim))
        self.wv = layer_init(nn.Linear(attn_dim, attn_dim))
        self.proj_out = layer_init(nn.Linear(attn_dim, attn_dim))

        self.head = nn.Sequential(
            layer_init(nn.Linear(attn_dim * 2, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, n_actions), std=0.01),
        )

    def forward_logits(self, obs: torch.Tensor, nbr: torch.Tensor, mask: torch.Tensor, aid: torch.Tensor) -> torch.Tensor:
        B, N, _ = nbr.shape
        ego = self.ego_enc(torch.cat([obs, aid], dim=-1))
        nf = self.nbr_enc(nbr)

        q = self.wq(ego).view(B, self.n_heads, 1, self.head_dim)
        k = self.wk(nf).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(nf).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask.view(B, 1, 1, N), -1e9)
        w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, self.attn_dim)
        ctx = F.relu(self.ctx_ln(self.proj_out(ctx)))

        return self.head(torch.cat([ego, ctx], dim=-1))

    def dist(self, obs: torch.Tensor, nbr: torch.Tensor, mask: torch.Tensor, aid: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward_logits(obs, nbr, mask, aid))


class ValueNetID(nn.Module):
    def __init__(self, in_dim: int, n_agents: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(in_dim + n_agents, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, x: torch.Tensor, aid: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, aid], dim=-1)).squeeze(-1)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_agents: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.n_agents = n_agents
        self.register_buffer("eye", torch.eye(n_agents))
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_agents, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B, N, _ = obs.shape
        ids = self.eye.unsqueeze(0).expand(B, N, N)
        return self.net(torch.cat([obs, ids], dim=-1))


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, n_agents * embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, embed_dim))
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def forward(self, qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B = qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        h = F.elu(torch.bmm(qs.unsqueeze(1), w1) + b1)
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        return (torch.bmm(h, w2) + b2).squeeze(-1).squeeze(-1)


class DualGNet(nn.Module):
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
# Unified Policy-Gradient Trainer (Stage 4 Production)
# -------------------------
PG_ALGOS = (
    "mappo",
    "gat_mappo",
    "wall_mappo",
    "srpo",
    "sr_gat_mappo",
    "timedecay_gat_mappo",
    "asra_mappo_noreg",
    "asra_mappo_noriskmix",
    "asra_mappo_fixedreg",
    "asra_mappo_fault",
)


def train_pg_prod(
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
    lam_min: float = 0.067,
    lam_max: float = 20.0,
    obs_reg_std: float = 0.05,
    wall_obs_eps: float = 0.15,
    wall_act_eps: float = 0.15,
    p_freeze: float = 0.25,
):
    assert algo in PG_ALGOS, f"Unknown PG algo: {algo}"
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = env_cls(num_envs=num_envs, num_agents=num_agents, max_steps=100, seed=seed)
    obs_dim, nbr_dim, state_dim, n_actions = env.obs_dim, env.nbr_dim, env.state_dim, env.n_actions

    is_asra = algo in ("asra_mappo_noreg", "asra_mappo_noriskmix", "asra_mappo_fixedreg", "asra_mappo_fault")
    is_wall = algo == "wall_mappo"
    is_timedecay = algo == "timedecay_gat_mappo"
    use_attn = algo in ("gat_mappo", "sr_gat_mappo", "timedecay_gat_mappo", "asra_mappo_noreg", "asra_mappo_noriskmix", "asra_mappo_fixedreg", "asra_mappo_fault")
    use_ln = is_asra
    use_ctde = algo != "srpo"
    use_adv = algo in ("srpo", "sr_gat_mappo", "timedecay_gat_mappo", "asra_mappo_noreg", "asra_mappo_noriskmix", "asra_mappo_fixedreg", "asra_mappo_fault")
    adaptive_tau = is_asra
    use_risk_mix = algo in ("asra_mappo_noreg", "asra_mappo_fixedreg", "asra_mappo_fault")
    use_fault_mode = algo == "asra_mappo_fault"
    reg_std = obs_reg_std if algo in ("asra_mappo_noriskmix", "asra_mappo_fixedreg") else 0.0

    if use_attn:
        actor = LocalAttnPolicyID(obs_dim, nbr_dim, num_agents, n_actions, use_layernorm=use_ln).to(device)
        adv_actor = LocalAttnPolicyID(obs_dim, nbr_dim, num_agents, n_actions, use_layernorm=use_ln).to(device) if use_adv else None
    else:
        actor = MLPPolicyID(obs_dim, num_agents, n_actions).to(device)
        adv_actor = MLPPolicyID(obs_dim, num_agents, n_actions).to(device) if use_adv else None

    critic_in = state_dim if use_ctde else obs_dim
    critic = ValueNetID(critic_in, num_agents).to(device)
    opt_pi = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
    opt_v = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)

    if use_adv:
        adv_actor.load_state_dict(actor.state_dict())
        opt_adv = torch.optim.Adam(adv_actor.parameters(), lr=lr, eps=1e-5)
    dual = (
        AdaptiveDualTauV4(tau_init=tau_init, eta_lam=eta_lam, lam_min=lam_min, lam_max=lam_max)
        if adaptive_tau else None
    )

    aid_step = make_agent_ids(num_envs, num_agents, device)
    obs, nbr, mask, st = env.reset()
    steps_per_iter = num_envs * rollout_len
    n_iters = max(1, total_steps // steps_per_iter)
    curve = []
    dynamics = []
    t0 = time.time()

    for it in range(1, n_iters + 1):
        progress = it / n_iters
        p_adv = risk_mix_prob(progress, hold_frac=0.6, p_end=0.25) if use_risk_mix else (1.0 if use_adv else 0.0)
        if use_adv:
            adv_active = np.random.random(num_envs) < p_adv
            adv_slot = np.random.randint(0, num_agents, size=num_envs)
            if use_fault_mode:
                # Dual failure mode: strategic adversary (1-p_freeze) vs silent hardware stall (p_freeze)
                freeze_active = adv_active & (np.random.random(num_envs) < p_freeze)
                adv_only_active = adv_active & (~freeze_active)
            else:
                freeze_active = np.zeros(num_envs, dtype=bool)
                adv_only_active = adv_active
        else:
            adv_active, adv_only_active, freeze_active, adv_slot = None, None, None, None

        # WALL-MAPPO (ICML 2025): select Wolfpack pair (primary + nearest alive neighbor) per env
        if is_wall:
            wall_pair = np.zeros((num_envs, num_agents), dtype=bool)
            for e in range(num_envs):
                u = np.random.randint(0, num_agents)
                wall_pair[e, u] = True
                dists = np.linalg.norm(env.pos[e] - env.pos[e, u], axis=-1)
                dists[u] = 1e9
                v = int(np.argmin(dists))
                wall_pair[e, v] = True
            wall_pair_t = torch.from_numpy(wall_pair.reshape(-1)).to(device)
        else:
            wall_pair_t = None

        if adaptive_tau:
            target_kl = cosine_schedule(progress, kl_start, kl_end)
            cur_lam, cur_tau = dual.lam, dual.tau
        elif is_timedecay:
            target_kl = None
            cur_tau = cosine_schedule(progress, 10.0, 0.5)
            cur_lam = 1.0 / max(cur_tau, 1e-4)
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
        b_is_freeze = torch.zeros((rollout_len, num_envs, num_agents), dtype=torch.bool, device=device)

        ep_team_r = np.zeros(num_envs, dtype=np.float64)
        finished_r, finished_cov = [], []

        with torch.no_grad():
            for t in range(rollout_len):
                to = torch.from_numpy(obs).to(device)
                tn = torch.from_numpy(nbr).to(device)
                tm = torch.from_numpy(mask).to(device)
                if use_fault_mode and np.any(freeze_active):
                    # Silent dropout communication mask on stalled sensor slot (self diagonal stays True)
                    tm = tm.clone()
                    fe = np.nonzero(freeze_active)[0]
                    for e_idx in fe:
                        sl = int(adv_slot[e_idx])
                        tm[e_idx, :, sl] = False
                        tm[e_idx, sl, sl] = True
                ts = torch.from_numpy(st).to(device)

                fo = to.reshape(num_envs * num_agents, obs_dim)
                fn = tn.reshape(num_envs * num_agents, num_agents, nbr_dim)
                fm = tm.reshape(num_envs * num_agents, num_agents)

                # BUGFIX 2: apply continuous-only obs_reg AND store exact noisy tensors in buffer!
                fo_in, fn_in = apply_continuous_obs_reg(fo, fn, reg_std)

                if is_wall:
                    # Bounded Wolfpack cooperative observation perturbation on selected pair
                    wp = wall_pair_t
                    noise_o = torch.clamp(torch.randn_like(fo_in[wp, :2]) * wall_obs_eps, -wall_obs_eps, wall_obs_eps)
                    fo_in = fo_in.clone()
                    fo_in[wp, :2] = fo_in[wp, :2] + noise_o
                    noise_s = torch.clamp(torch.randn_like(fo_in[wp, -6:-2]) * wall_obs_eps, -wall_obs_eps, wall_obs_eps)
                    fo_in[wp, -6:-2] = fo_in[wp, -6:-2] + noise_s

                dm = actor.dist(fo_in, fn_in, fm, aid_step)
                am = dm.sample()
                if is_wall:
                    # Small bounded Wolfpack action perturbation on selected pair (consistent logp stored!)
                    jitter = (torch.rand(num_envs * num_agents, device=device) < wall_act_eps) & wall_pair_t
                    if jitter.any():
                        am = am.clone()
                        am[jitter] = torch.randint(0, n_actions, (int(jitter.sum().item()),), device=device)
                lm = dm.log_prob(am)

                is_adv_np = np.zeros((num_envs, num_agents), dtype=bool)
                is_freeze_np = np.zeros((num_envs, num_agents), dtype=bool)
                if use_adv and np.any(adv_only_active):
                    ae = np.nonzero(adv_only_active)[0]
                    is_adv_np[ae, adv_slot[ae]] = True
                    ia_flat = torch.from_numpy(is_adv_np.reshape(-1)).to(device)
                    da = adv_actor.dist(fo_in[ia_flat], fn_in[ia_flat], fm[ia_flat], aid_step[ia_flat])
                    aa = da.sample()
                    la = da.log_prob(aa)
                    am[ia_flat] = aa
                    lm[ia_flat] = la
                if use_fault_mode and np.any(freeze_active):
                    fe = np.nonzero(freeze_active)[0]
                    is_freeze_np[fe, adv_slot[fe]] = True
                    if_flat = torch.from_numpy(is_freeze_np.reshape(-1)).to(device)
                    am[if_flat] = 4  # force stay (silent hardware stall)
                    lm[if_flat] = 0.0

                if use_ctde:
                    st_rep = ts.unsqueeze(1).expand(num_envs, num_agents, state_dim).reshape(-1, state_dim)
                    v = critic(st_rep, aid_step).view(num_envs, num_agents)
                else:
                    v = critic(fo_in, aid_step).view(num_envs, num_agents)

                # Store EXACT (fo_in, fn_in) so logp_old == logp_new during PPO ratio computation!
                b_obs[t] = fo_in.view(num_envs, num_agents, obs_dim)
                b_nbr[t] = fn_in.view(num_envs, num_agents, num_agents, nbr_dim)
                b_mask[t] = tm
                b_st[t] = ts
                b_act[t] = am.view(num_envs, num_agents)
                b_logp[t] = lm.view(num_envs, num_agents)
                b_val[t] = v
                b_is_adv[t] = torch.from_numpy(is_adv_np).to(device)
                b_is_freeze[t] = torch.from_numpy(is_freeze_np).to(device)

                (obs, nbr, mask, st), rew, dones, info = env.step(b_act[t].cpu().numpy())
                b_rew[t] = torch.from_numpy(rew).to(device)
                b_done[t] = torch.from_numpy(dones.astype(np.float32)).to(device)

                ep_team_r += info["team_reward"]
                if np.any(dones):
                    finished_r.extend(ep_team_r[dones].tolist())
                    finished_cov.extend(info["coverage_rate"][dones].tolist())
                    ep_team_r[dones] = 0.0

            if use_ctde:
                ns_rep = torch.from_numpy(st).to(device).unsqueeze(1).expand(num_envs, num_agents, state_dim).reshape(-1, state_dim)
                nv = critic(ns_rep, aid_step).view(num_envs, num_agents)
            else:
                no_f = torch.from_numpy(obs).to(device).reshape(-1, obs_dim)
                nv = critic(no_f, aid_step).view(num_envs, num_agents)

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
        f_aid = aid_step.unsqueeze(0).expand(rollout_len, num_envs * num_agents, num_agents).reshape(-1, num_agents)
        f_act = b_act.reshape(-1)
        f_lp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)
        f_is_adv = b_is_adv.reshape(-1)
        f_is_freeze = b_is_freeze.reshape(-1)

        # Actor update (non-adversary AND non-frozen samples!)
        main_idx = torch.nonzero((~f_is_adv) & (~f_is_freeze), as_tuple=False).squeeze(-1)
        ma = f_adv[main_idx]
        ma_n = (ma - ma.mean()) / (ma.std() + 1e-8)
        M = main_idx.numel()
        for _ in range(epochs):
            perm = torch.randperm(M, device=device)
            for s in range(0, M, mb_size):
                pidx = perm[s : s + mb_size]
                bi = main_idx[pidx]
                dist = actor.dist(f_obs[bi], f_nbr[bi], f_mask[bi], f_aid[bi])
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
                v_loss = 0.5 * ((critic(vc_in[bi], f_aid[bi]) - f_ret[bi]) ** 2).mean()
                opt_v.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_v.step()

        # Adversary update
        actual_kl = 0.0
        if use_adv:
            adv_idx = torch.nonzero(f_is_adv, as_tuple=False).squeeze(-1)
            A = adv_idx.numel()
            if A >= 16:
                aa_r = -f_adv[adv_idx]
                aa_n = (aa_r - aa_r.mean()) / (aa_r.std() + 1e-8)
                for _ in range(epochs):
                    perm = torch.randperm(A, device=device)
                    for s in range(0, A, mb_size):
                        pidx = perm[s : s + mb_size]
                        bi = adv_idx[pidx]
                        da = adv_actor.dist(f_obs[bi], f_nbr[bi], f_mask[bi], f_aid[bi])
                        ratio = torch.exp(da.log_prob(f_act[bi]) - f_lp[bi])
                        pg = torch.min(ratio * aa_n[pidx], torch.clamp(ratio, 0.8, 1.2) * aa_n[pidx]).mean()
                        with torch.no_grad():
                            ref_lp = torch.log_softmax(actor.forward_logits(f_obs[bi], f_nbr[bi], f_mask[bi], f_aid[bi]), dim=-1)
                        adv_lp = torch.log_softmax(da.logits, dim=-1)
                        kl = (torch.exp(adv_lp) * (adv_lp - ref_lp)).sum(dim=-1).mean()
                        loss_a = -pg + cur_lam * kl
                        opt_adv.zero_grad()
                        loss_a.backward()
                        nn.utils.clip_grad_norm_(adv_actor.parameters(), 0.5)
                        opt_adv.step()

                with torch.no_grad():
                    alp = torch.log_softmax(adv_actor.forward_logits(f_obs[adv_idx], f_nbr[adv_idx], f_mask[adv_idx], f_aid[adv_idx]), dim=-1)
                    rlp = torch.log_softmax(actor.forward_logits(f_obs[adv_idx], f_nbr[adv_idx], f_mask[adv_idx], f_aid[adv_idx]), dim=-1)
                    actual_kl = float((torch.exp(alp) * (alp - rlp)).sum(dim=-1).mean().item())
                if adaptive_tau:
                    dual.update(actual_kl, target_kl)

        mean_r = float(np.mean(finished_r)) if finished_r else 0.0
        mean_cov = float(np.mean(finished_cov)) if finished_cov else 0.0
        curve.append({"step": it * steps_per_iter, "team_return": mean_r, "coverage_rate": mean_cov})
        if adaptive_tau or is_timedecay:
            dynamics.append({
                "step": it * steps_per_iter,
                "tau_t": cur_tau,
                "actual_kl": actual_kl,
                "target_kl": float(target_kl) if target_kl is not None else 0.0,
                "p_adv": p_adv,
                "ep_return": mean_r,
            })

    dt = time.time() - t0
    actor.eval()
    return actor, curve, dynamics, dt


def build_pg_actor(algo: str, obs_dim: int, nbr_dim: int, num_agents: int, n_actions: int, device: torch.device):
    is_asra = algo in ("asra_mappo_noreg", "asra_mappo_noriskmix", "asra_mappo_fixedreg", "asra_mappo_fault")
    use_attn = algo in ("gat_mappo", "sr_gat_mappo", "timedecay_gat_mappo", "asra_mappo_noreg", "asra_mappo_noriskmix", "asra_mappo_fixedreg", "asra_mappo_fault")
    if use_attn:
        return LocalAttnPolicyID(obs_dim, nbr_dim, num_agents, n_actions, use_layernorm=is_asra).to(device)
    return MLPPolicyID(obs_dim, num_agents, n_actions).to(device)


# -------------------------
# Value-Factorization Trainer (QMIX, DrIGM-QMIX TV)
# -------------------------
def train_qmix_prod(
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

    qnet = QNet(obs_dim, num_agents, n_actions).to(device)
    tqnet = QNet(obs_dim, num_agents, n_actions).to(device)
    tqnet.load_state_dict(qnet.state_dict())
    mixer = QMixer(num_agents, state_dim).to(device)
    tmixer = QMixer(num_agents, state_dim).to(device)
    tmixer.load_state_dict(mixer.state_dict())
    params = list(qnet.parameters()) + list(mixer.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    if use_tv:
        dual_g = DualGNet(state_dim, num_agents, n_actions).to(device)
        opt_g = torch.optim.Adam(dual_g.parameters(), lr=lr)
    else:
        dual_g, opt_g = None, None

    rb_o = np.zeros((buf_cap, num_agents, obs_dim), dtype=np.float32)
    rb_no = np.zeros((buf_cap, num_agents, obs_dim), dtype=np.float32)
    rb_s = np.zeros((buf_cap, state_dim), dtype=np.float32)
    rb_ns = np.zeros((buf_cap, state_dim), dtype=np.float32)
    rb_a = np.zeros((buf_cap, num_agents), dtype=np.int64)
    rb_r = np.zeros(buf_cap, dtype=np.float32)
    rb_d = np.zeros(buf_cap, dtype=np.float32)
    ptr, size = 0, 0

    obs, _, _, st = env.reset()
    ep_r = np.zeros(num_envs, dtype=np.float64)
    fin_r, fin_cov = [], []
    curve = []
    n_steps = max(1, total_steps // num_envs)
    t0 = time.time()

    for t in range(1, n_steps + 1):
        cur_env_steps = t * num_envs
        eps = max(0.05, 1.0 - 0.95 * (cur_env_steps / (0.6 * total_steps)))
        with torch.no_grad():
            greedy = qnet(torch.from_numpy(obs).to(device)).argmax(dim=-1).cpu().numpy()
        rnd = np.random.randint(0, n_actions, size=(num_envs, num_agents))
        acts = np.where(np.random.random((num_envs, num_agents)) < eps, rnd, greedy)

        (nobs, _, _, nst), _, dones, info = env.step(acts)
        tr = info["team_reward"]
        ep_r += tr
        if np.any(dones):
            fin_r.extend(ep_r[dones].tolist())
            fin_cov.extend(info["coverage_rate"][dones].tolist())
            ep_r[dones] = 0.0

        for e in range(num_envs):
            rb_o[ptr] = obs[e]
            rb_no[ptr] = nobs[e]
            rb_s[ptr] = st[e]
            rb_ns[ptr] = nst[e]
            rb_a[ptr] = acts[e]
            rb_r[ptr] = tr[e]
            rb_d[ptr] = float(dones[e])
            ptr = (ptr + 1) % buf_cap
            size = min(size + 1, buf_cap)
        obs, st = nobs, nst

        if size >= batch_size * 4 and t % 2 == 0:
            idx = np.random.randint(0, size, size=batch_size)
            bo = torch.from_numpy(rb_o[idx]).to(device)
            bno = torch.from_numpy(rb_no[idx]).to(device)
            bs = torch.from_numpy(rb_s[idx]).to(device)
            bns = torch.from_numpy(rb_ns[idx]).to(device)
            ba = torch.from_numpy(rb_a[idx]).to(device)
            br = torch.from_numpy(rb_r[idx]).to(device)
            bd = torch.from_numpy(rb_d[idx]).to(device)

            chosen_qs = qnet(bo).gather(-1, ba.unsqueeze(-1)).squeeze(-1)
            q_tot = mixer(chosen_qs, bs)

            with torch.no_grad():
                v_next = tmixer(tqnet(bno).max(dim=-1).values, bns)

            if use_tv:
                eta = dual_g(bs, ba)
                loss_g = (rho * eta + (1.0 - bd) * F.relu(v_next - eta) * 0.5 + 0.01 * eta * eta).mean()
                opt_g.zero_grad()
                loss_g.backward()
                nn.utils.clip_grad_norm_(dual_g.parameters(), 10.0)
                opt_g.step()
                with torch.no_grad():
                    eta_d = dual_g(bs, ba).detach()
                    target = br + gamma * (1.0 - bd) * (v_next - torch.clamp(rho * F.relu(eta_d), max=15.0))
            else:
                target = br + gamma * (1.0 - bd) * v_next

            loss_q = F.smooth_l1_loss(q_tot, target)
            opt.zero_grad()
            loss_q.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()

        if t % 200 == 0:
            tqnet.load_state_dict(qnet.state_dict())
            tmixer.load_state_dict(mixer.state_dict())

        if cur_env_steps % 10000 == 0 or t == n_steps:
            mr = float(np.mean(fin_r[-64:])) if fin_r else 0.0
            mc = float(np.mean(fin_cov[-64:])) if fin_cov else 0.0
            curve.append({"step": cur_env_steps, "team_return": mr, "coverage_rate": mc})

    dt = time.time() - t0
    qnet.eval()
    return qnet, curve, [], dt
