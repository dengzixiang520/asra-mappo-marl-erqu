"""
Stage 3 v3 Gate Benchmark Runner (14x14 Dynamic AoI Coverage + Social Dilemma + Fair Argmax Eval):
Runs 2 seeds (10, 20) x 200,000 steps x N=4 across 7 groups:
  1. MAPPO
  2. GAT-MAPPO             (no adversary, no noise reg)
  3. DrIGM-QMIX(TV)        (ICLR 2026, rho=0.2)
  4. SRPO(tau=10)          (NeurIPS 2026 Oral, decentralized IPPO + fixed tau=10)
  5. SR-GAT-MAPPO(tau=10)  (fixed tau=10 ablation on GAT+CTDE)
  6. ASRA-MAPPO(noNoiseReg)(soft-capped rel-KL + Risk-Mixed Rollout + LN-LocalAttn, obs_reg=0)
  7. ASRA-MAPPO(v3)        (FULL: + training-only obs_reg_std=0.05)

Fairness guarantees:
- ALL 7 algorithms evaluated with deterministic greedy `logits.argmax(dim=-1)`
  (PG `sample` return also recorded in JSON as auxiliary reference).
- 5 test-time stress conditions (32 eps each):
    Normal | Dropout-1 | Noise 0.2 | Dropout-1 + Noise 0.15 | Cross-Play
- Unified independent 1000-step pure-inference latency benchmark at end of script
  using direct `forward_logits(...).argmax(dim=-1)` (NO Categorical overhead).
"""

import os
import csv
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sensor_coverage_env_v3 import VecSensorCoverageEnvV3, STATIC_OBSTACLES, GRID_SIZE
from algorithms_v3 import train_pg_algo_v3, train_qmix_algo_v3


@torch.no_grad()
def eval_models(
    model_a,
    model_b,
    is_q: bool,
    num_agents: int,
    device: torch.device,
    num_episodes: int = 32,
    dropout_k: int = 0,
    obs_noise_std: float = 0.0,
    seed: int = 999,
    greedy: bool = True,
    record_traj: bool = False,
):
    env = VecSensorCoverageEnvV3(
        num_envs=num_episodes, num_agents=num_agents, max_steps=100,
        dropout_k=dropout_k, obs_noise_std=obs_noise_std, seed=seed,
    )
    obs, nbr, mask, _ = env.reset()
    team_r = np.zeros(num_episodes, dtype=np.float64)
    captures = np.zeros(num_episodes, dtype=np.float64)
    move_costs = np.zeros((num_episodes, num_agents), dtype=np.float64)
    collisions = np.zeros(num_episodes, dtype=np.float64)
    aoi_cov_hist = np.zeros(num_episodes, dtype=np.float64)
    last_uniq_cov = np.zeros(num_episodes, dtype=np.float64)
    traj = [env.pos[0].copy()] if record_traj else None
    t_pos_last = None
    half = num_agents // 2

    for _ in range(100):
        to = torch.from_numpy(obs).to(device)
        tn = torch.from_numpy(nbr).to(device)
        tm = torch.from_numpy(mask).to(device)
        if is_q:
            if model_b is None:
                acts = model_a(to).argmax(dim=-1).cpu().numpy()
            else:
                aa = model_a(to).argmax(dim=-1).cpu().numpy()
                ab = model_b(to).argmax(dim=-1).cpu().numpy()
                acts = np.concatenate([aa[:, :half], ab[:, half:]], axis=1)
        else:
            fo = to.reshape(-1, env.obs_dim)
            fn = tn.reshape(-1, num_agents, env.nbr_dim)
            fm = tm.reshape(-1, num_agents)
            if greedy:
                if model_b is None:
                    acts = model_a.forward_logits(fo, fn, fm).argmax(dim=-1).view(num_episodes, num_agents).cpu().numpy()
                else:
                    aa = model_a.forward_logits(fo, fn, fm).argmax(dim=-1).view(num_episodes, num_agents).cpu().numpy()
                    ab = model_b.forward_logits(fo, fn, fm).argmax(dim=-1).view(num_episodes, num_agents).cpu().numpy()
                    acts = np.concatenate([aa[:, :half], ab[:, half:]], axis=1)
            else:
                if model_b is None:
                    acts = model_a.dist(fo, fn, fm).sample().view(num_episodes, num_agents).cpu().numpy()
                else:
                    aa = model_a.dist(fo, fn, fm).sample().view(num_episodes, num_agents).cpu().numpy()
                    ab = model_b.dist(fo, fn, fm).sample().view(num_episodes, num_agents).cpu().numpy()
                    acts = np.concatenate([aa[:, :half], ab[:, half:]], axis=1)

        (obs, nbr, mask, _), _, dones, info = env.step(acts)
        team_r += info["team_reward"]
        captures += info["captures"]
        move_costs += info["move_cost"]
        collisions += info["collisions"]
        aoi_cov_hist += info["coverage_rate"]
        last_uniq_cov = info["unique_coverage_rate"]
        if record_traj:
            traj.append(info["positions"][0].copy())
            t_pos_last = info["target_pos"][0].copy()

    res = {
        "team_return": float(team_r.mean()),
        "coverage_rate": float((aoi_cov_hist / 100.0).mean()),
        "unique_coverage_rate": float(last_uniq_cov.mean()),
        "target_captures": float(captures.mean()),
        "energy_std": float(move_costs.std(axis=1).mean()),
        "collision_rate": float(collisions.mean() / (num_agents * 100.0)),
    }
    if record_traj:
        res["traj"] = np.stack(traj, axis=0)
        res["target_pos_last"] = t_pos_last
    return res


@torch.no_grad()
def benchmark_unified_inference(deployed_models, num_agents: int, device: torch.device,
                                batch_envs: int = 1, n_warmup: int = 50, n_steps: int = 1000):
    tmp_env = VecSensorCoverageEnvV3(num_envs=batch_envs, num_agents=num_agents, max_steps=100, seed=777)
    obs, nbr, mask, _ = tmp_env.reset()
    to = torch.from_numpy(obs).to(device)
    tn = torch.from_numpy(nbr).to(device)
    tm = torch.from_numpy(mask).to(device)
    fo = to.reshape(-1, tmp_env.obs_dim)
    fn = tn.reshape(-1, num_agents, tmp_env.nbr_dim)
    fm = tm.reshape(-1, num_agents)

    out = {}
    for label, model, is_q in deployed_models:
        model.eval()
        for _ in range(n_warmup):
            if is_q:
                _ = model(to).argmax(dim=-1)
            else:
                _ = model.forward_logits(fo, fn, fm).argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            if is_q:
                _ = model(to).argmax(dim=-1)
            else:
                _ = model.forward_logits(fo, fn, fm).argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        out[label] = float((time.perf_counter() - t0) * 1000.0 / n_steps)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=200000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\stage3_sensor_coverage\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running Stage 3 v3 Gate (14x14, N={args.num_agents}, steps={args.total_steps}, seeds={args.seeds}) on {device}", flush=True)

    algos = [
        ("MAPPO",                  "mappo",             False),
        ("GAT-MAPPO",              "gat_mappo",         False),
        ("DrIGM-QMIX(TV)",         "drigm_qmix_tv",     True),
        ("SRPO(tau=10)",           "srpo",              False),
        ("SR-GAT-MAPPO(tau=10)",   "sr_gat_mappo",      False),
        ("ASRA-MAPPO(noNoiseReg)", "asra_mappo_noreg",  False),
        ("ASRA-MAPPO(v3)",         "asra_mappo_v3",     False),
    ]

    summary = {
        "version": "v3_14x14_fair_argmax",
        "num_agents": args.num_agents,
        "total_steps": args.total_steps,
        "seeds": args.seeds,
        "algos": {},
        "unified_infer_ms_per_step": {},
    }
    trajs_demo = {}
    asra_dyn_all = []
    deployed_for_bench = []

    for label, key, is_q in algos:
        print(f"\n=== Training {label} ===", flush=True)
        models, curves, times = [], [], []
        for s in args.seeds:
            if is_q:
                m, c, d, dt = train_qmix_algo_v3(key, VecSensorCoverageEnvV3, args.num_agents, s, args.total_steps, device, rho=0.2)
            else:
                m, c, d, dt = train_pg_algo_v3(
                    key, VecSensorCoverageEnvV3, args.num_agents, s, args.total_steps, device,
                    fixed_tau=10.0, tau_init=2.0, kl_start=0.12, kl_end=0.004,
                    eta_lam=0.35, lam_min=0.067, lam_max=500.0, obs_reg_std=0.05,
                )
            models.append(m)
            curves.append(c)
            times.append(dt)
            if key == "asra_mappo_v3" and d:
                asra_dyn_all.append(d)
            print(f"  seed={s} done in {dt:.1f}s | last_ret={c[-1]['team_return']:.2f} | last_aoi={c[-1]['coverage_rate']:.3f}", flush=True)

        deployed_for_bench.append((label, models[0], is_q))

        norm_l, drop_l, noise_l, dn_l, sample_l = [], [], [], [], []
        for idx, m in enumerate(models):
            norm_l.append(eval_models(m, None, is_q, args.num_agents, device, 32, 0, 0.0, 1000 + idx, greedy=True, record_traj=(idx == 0)))
            drop_l.append(eval_models(m, None, is_q, args.num_agents, device, 32, 1, 0.0, 2000 + idx, greedy=True))
            noise_l.append(eval_models(m, None, is_q, args.num_agents, device, 32, 0, 0.2, 3000 + idx, greedy=True))
            dn_l.append(eval_models(m, None, is_q, args.num_agents, device, 32, 1, 0.15, 5000 + idx, greedy=True))
            if not is_q:
                sample_l.append(eval_models(m, None, False, args.num_agents, device, 32, 0, 0.0, 1000 + idx, greedy=False))

        cp_l = []
        if len(models) >= 2:
            cp_l.append(eval_models(models[0], models[1], is_q, args.num_agents, device, 32, 0, 0.0, 4000, greedy=True))
            cp_l.append(eval_models(models[1], models[0], is_q, args.num_agents, device, 32, 0, 0.0, 4001, greedy=True))
        else:
            cp_l.append(norm_l[0])

        trajs_demo[label] = (normal_traj := norm_l[0].pop("traj"), norm_l[0].pop("target_pos_last"))

        def agg(lst):
            keys = ["team_return", "coverage_rate", "unique_coverage_rate", "target_captures", "energy_std", "collision_rate"]
            return {k: float(np.mean([x[k] for x in lst])) for k in keys}

        algo_res = {
            "train_time_mean_s": float(np.mean(times)),
            "normal": agg(norm_l),
            "dropout_1": agg(drop_l),
            "obs_noise_0.2": agg(noise_l),
            "dropout_noise": agg(dn_l),
            "cross_play": agg(cp_l),
            "normal_sample_ref": agg(sample_l) if sample_l else None,
            "curves": curves,
        }
        summary["algos"][label] = algo_res
        print(
            f"  [Eval {label:22s}] Norm={algo_res['normal']['team_return']:6.2f} "
            f"(aoi={algo_res['normal']['coverage_rate']:.3f}, coll={algo_res['normal']['collision_rate']:.4f}, E={algo_res['normal']['energy_std']:.2f}) | "
            f"Drop1={algo_res['dropout_1']['team_return']:6.2f} | N0.2={algo_res['obs_noise_0.2']['team_return']:6.2f} | "
            f"D+N={algo_res['dropout_noise']['team_return']:6.2f} | CP={algo_res['cross_play']['team_return']:6.2f}",
            flush=True,
        )

    print("\n=== Unified 1000-step Pure Inference Benchmark (batch=1, direct argmax logits) ===", flush=True)
    infer_ms = benchmark_unified_inference(deployed_for_bench, args.num_agents, device, batch_envs=1, n_warmup=50, n_steps=1000)
    summary["unified_infer_ms_per_step"] = infer_ms
    for label, ms in infer_ms.items():
        print(f"  {label:22s}: {ms:.4f} ms/step", flush=True)

    if asra_dyn_all:
        csv_path = os.path.join(args.out_dir, "asra_v3_tau_kl_dynamics.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "tau_t_mean", "actual_kl_mean", "target_kl", "p_adv", "ep_return_mean"])
            for t in range(len(asra_dyn_all[0])):
                w.writerow([
                    asra_dyn_all[0][t]["step"],
                    f"{np.mean([d[t]['tau_t'] for d in asra_dyn_all]):.6f}",
                    f"{np.mean([d[t]['actual_kl'] for d in asra_dyn_all]):.6f}",
                    f"{asra_dyn_all[0][t]['target_kl']:.6f}",
                    f"{asra_dyn_all[0][t]['p_adv']:.4f}",
                    f"{np.mean([d[t]['ep_return'] for d in asra_dyn_all]):.4f}",
                ])

    out_json = os.path.join(args.out_dir, "smoke_v3_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2x2 Summary Figure
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))
    palette = {
        "MAPPO": "#718096",
        "GAT-MAPPO": "#2b6cb0",
        "DrIGM-QMIX(TV)": "#805ad5",
        "SRPO(tau=10)": "#dd6b20",
        "SR-GAT-MAPPO(tau=10)": "#d69e2e",
        "ASRA-MAPPO(noNoiseReg)": "#38b2ac",
        "ASRA-MAPPO(v3)": "#2f855a",
    }

    ax = axes[0, 0]
    for label, _, _ in algos:
        cs = summary["algos"][label]["curves"]
        ml = min(len(c) for c in cs)
        xs = np.array([cs[0][i]["step"] for i in range(ml)]) / 1000.0
        ys = np.mean([[c[i]["team_return"] for i in range(ml)] for c in cs], axis=0)
        ax.plot(xs, ys, label=label, color=palette[label], linewidth=1.9)
    ax.set_title("(a) Training Curves (14x14 Dynamic AoI, Social Dilemma)")
    ax.set_xlabel("Env Steps (k)")
    ax.set_ylabel("Episode Team Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    conds = [
        ("normal", "Normal"),
        ("dropout_1", "Drop-1"),
        ("obs_noise_0.2", "Noise 0.2"),
        ("dropout_noise", "D1+N0.15"),
        ("cross_play", "Cross-Play"),
    ]
    x = np.arange(len(conds))
    w_bar = 0.115
    for i, (label, _, _) in enumerate(algos):
        vals = [summary["algos"][label][ck]["team_return"] for ck, _ in conds]
        ax.bar(x + (i - 3.0) * w_bar, vals, width=w_bar, color=palette[label], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([cn for _, cn in conds], fontsize=9)
    ax.set_ylabel("Team Return (Fair Argmax)")
    ax.set_title("(b) 5-Condition Fair Argmax Stress Tests (2 Seeds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2)

    ax = axes[1, 0]
    if asra_dyn_all:
        xs = np.array([d["step"] for d in asra_dyn_all[0]]) / 1000.0
        akls = np.mean([[d[t]["actual_kl"] for t in range(len(xs))] for d in asra_dyn_all], axis=0)
        tkls = np.array([d["target_kl"] for d in asra_dyn_all[0]])
        taus = np.mean([[d[t]["tau_t"] for t in range(len(xs))] for d in asra_dyn_all], axis=0)
        l1 = ax.plot(xs, tkls, "--", color="#e53e3e", linewidth=2, label="Target KL $\\delta_{KL}(t)$")
        l2 = ax.plot(xs, akls, "-", color="#2b6cb0", linewidth=2, label="Actual KL")
        ax.set_ylabel("KL Divergence")
        ax.set_xlabel("Env Steps (k)")
        ax2 = ax.twinx()
        l3 = ax2.plot(xs, taus, "-", color="#2f855a", linewidth=2, label="Adaptive $\\tau_t$ (cap 15)")
        ax2.set_yscale("log")
        ax2.set_ylabel("Adaptive $\\tau_t$ (log)")
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
    ax.set_title("(c) ASRA-MAPPO(v3) Soft-Capped Rel-KL Tracking")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in STATIC_OBSTACLES:
        grid[r, c] = 1.0
    ax.imshow(grid, cmap="Greys", alpha=0.35, origin="upper")
    demo_traj, t_pos_last = trajs_demo["ASRA-MAPPO(v3)"]
    ax.scatter(t_pos_last[:, 1], t_pos_last[:, 0], marker="*", s=130, color="#d69e2e", edgecolor="black", zorder=5, label="Final PoI")
    ag_colors = ["#2b6cb0", "#2f855a", "#dd6b20", "#805ad5"]
    for i in range(args.num_agents):
        pts = demo_traj[:, i, :]
        ax.plot(pts[:, 1], pts[:, 0], color=ag_colors[i % len(ag_colors)], alpha=0.75, linewidth=1.8, label=f"Sensor {i}")
        ax.scatter([pts[0, 1]], [pts[0, 0]], marker="o", s=45, color=ag_colors[i % len(ag_colors)], zorder=6)
        ax.scatter([pts[-1, 1]], [pts[-1, 0]], marker="s", s=50, color=ag_colors[i % len(ag_colors)], edgecolor="black", zorder=6)
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(GRID_SIZE - 0.5, -0.5)
    ax.set_title("(d) ASRA-MAPPO(v3) 14x14 Patrol Trajectory (1 ep)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "smoke_v3_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {out_json} and {plot_path}", flush=True)


if __name__ == "__main__":
    main()
