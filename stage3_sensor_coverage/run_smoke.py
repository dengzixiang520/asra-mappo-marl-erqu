"""
Task B Smoke Benchmark Runner:
Trains 2 seeds (10, 20) of 5 algorithms on N=4 12x12 Sensor Coverage:
  1. MAPPO
  2. QMIX
  3. DrIGM-QMIX (TV)
  4. SRPO (Fixed tau=10)
  5. ASRA-MAPPO (Ours: Local Attention + KL-Feedback Adaptive tau_t)

Evaluates across 4 test-time stress conditions:
  - Normal      (dropout_k=0, obs_noise_std=0.0)
  - Dropout-1   (dropout_k=1 at 30% step)
  - ObsNoise    (obs_noise_std=0.2)
  - Cross-Play  (seed A controls half sensors, seed B controls other half)

Also measures deployment inference latency (ms/step) and generates:
  - stage3_sensor_coverage/results/smoke_summary.json
  - stage3_sensor_coverage/results/asra_tau_kl_dynamics.csv
  - stage3_sensor_coverage/results/smoke_comparison.png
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

from sensor_coverage_env import VecSensorCoverageEnv, STATIC_OBSTACLES, DEFAULT_TARGETS, GRID_SIZE
from algorithms import train_pg_algo, train_qmix_algo


@torch.no_grad()
def eval_models(model_a, model_b, is_q: bool, num_agents: int, device: torch.device,
                num_episodes: int = 32, dropout_k: int = 0, obs_noise_std: float = 0.0,
                seed: int = 999, record_traj: bool = False):
    env = VecSensorCoverageEnv(
        num_envs=num_episodes, num_agents=num_agents, max_steps=100,
        dropout_k=dropout_k, obs_noise_std=obs_noise_std, seed=seed,
    )
    obs, nbr, mask, _ = env.reset()
    team_r = np.zeros(num_episodes, dtype=np.float64)
    captures = np.zeros(num_episodes, dtype=np.float64)
    move_costs = np.zeros((num_episodes, num_agents), dtype=np.float64)
    collisions = np.zeros(num_episodes, dtype=np.float64)
    last_cov = np.zeros(num_episodes, dtype=np.float64)
    traj = [env.pos[0].copy()] if record_traj else None
    dropped_traj = [env.dropped[0].copy()] if record_traj else None

    infer_times = []
    half = num_agents // 2

    for _ in range(100):
        t0 = time.perf_counter()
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
            if model_b is None:
                acts = model_a.dist(fo, fn, fm).sample().view(num_episodes, num_agents).cpu().numpy()
            else:
                aa = model_a.dist(fo, fn, fm).sample().view(num_episodes, num_agents).cpu().numpy()
                ab = model_b.dist(fo, fn, fm).sample().view(num_episodes, num_agents).cpu().numpy()
                acts = np.concatenate([aa[:, :half], ab[:, half:]], axis=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_times.append((time.perf_counter() - t0) * 1000.0)

        (obs, nbr, mask, _), _, dones, info = env.step(acts)
        team_r += info["team_reward"]
        captures += info["captures"]
        move_costs += info["move_cost"]
        collisions += info["collisions"]
        last_cov = info["coverage_rate"]
        if record_traj:
            traj.append(info["positions"][0].copy())
            dropped_traj.append(info["dropped"][0].copy())

    res = {
        "team_return": float(team_r.mean()),
        "coverage_rate": float(last_cov.mean()),
        "target_captures": float(captures.mean()),
        "energy_std": float(move_costs.std(axis=1).mean()),
        "collision_rate": float(collisions.mean() / (num_agents * 100.0)),
        "infer_ms_per_step": float(np.mean(infer_times)),
    }
    if record_traj:
        res["traj"] = np.stack(traj, axis=0)
        res["dropped_traj"] = np.stack(dropped_traj, axis=0)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=160000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\stage3_sensor_coverage\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running Task B Sensor Coverage Smoke (N={args.num_agents}, steps={args.total_steps}, seeds={args.seeds}) on {device}", flush=True)

    algos = [
        ("MAPPO",         "mappo",         False),
        ("QMIX",          "qmix",          True),
        ("DrIGM-QMIX(TV)","drigm_qmix_tv", True),
        ("SRPO(tau=10)",  "srpo",          False),
        ("ASRA-MAPPO",    "asra_mappo",    False),
    ]

    summary = {"num_agents": args.num_agents, "total_steps": args.total_steps, "seeds": args.seeds, "algos": {}}
    trajs_demo = {}
    asra_dyn_all = []

    for label, key, is_q in algos:
        print(f"\n=== Training {label} ===", flush=True)
        models, curves, times = [], [], []
        for s in args.seeds:
            if is_q:
                m, c, d, dt = train_qmix_algo(key, VecSensorCoverageEnv, args.num_agents, s, args.total_steps, device)
            else:
                m, c, d, dt = train_pg_algo(
                    key, VecSensorCoverageEnv, args.num_agents, s, args.total_steps, device,
                    fixed_tau=10.0, kl_start=0.12, kl_end=0.01, eta_lam=0.25,
                )
            models.append(m)
            curves.append(c)
            times.append(dt)
            if key == "asra_mappo" and d:
                asra_dyn_all.append(d)
            print(f"  seed={s} done in {dt:.1f}s | last_ret={c[-1]['team_return']:.2f} | last_cov={c[-1]['coverage_rate']:.3f}", flush=True)

        # Evaluate 4 stress conditions (averaged across seeds)
        normal_list, drop_list, noise_list = [], [], []
        for idx, m in enumerate(models):
            normal_list.append(eval_models(m, None, is_q, args.num_agents, device, dropout_k=0, obs_noise_std=0.0, seed=1000 + idx, record_traj=(idx == 0)))
            drop_list.append(eval_models(m, None, is_q, args.num_agents, device, dropout_k=1, obs_noise_std=0.0, seed=2000 + idx))
            noise_list.append(eval_models(m, None, is_q, args.num_agents, device, dropout_k=0, obs_noise_std=0.2, seed=3000 + idx))

        # Cross-play (seed 0 + seed 1, and reversed)
        cp_list = []
        if len(models) >= 2:
            cp_list.append(eval_models(models[0], models[1], is_q, args.num_agents, device, seed=4000))
            cp_list.append(eval_models(models[1], models[0], is_q, args.num_agents, device, seed=4001))
        else:
            cp_list.append(normal_list[0])

        trajs_demo[label] = (normal_list[0].pop("traj"), normal_list[0].pop("dropped_traj"))

        def agg(lst):
            keys = ["team_return", "coverage_rate", "target_captures", "energy_std", "collision_rate", "infer_ms_per_step"]
            return {k: float(np.mean([x[k] for x in lst])) for k in keys}

        algo_res = {
            "train_time_mean_s": float(np.mean(times)),
            "normal": agg(normal_list),
            "dropout_1": agg(drop_list),
            "obs_noise_0.2": agg(noise_list),
            "cross_play": agg(cp_list),
            "curves": curves,
        }
        summary["algos"][label] = algo_res
        print(
            f"  [Eval {label:15s}] NormR={algo_res['normal']['team_return']:6.2f} (cov={algo_res['normal']['coverage_rate']:.3f}) | "
            f"Drop1={algo_res['dropout_1']['team_return']:6.2f} | Noise0.2={algo_res['obs_noise_0.2']['team_return']:6.2f} | "
            f"CP={algo_res['cross_play']['team_return']:6.2f} | E_std={algo_res['normal']['energy_std']:.2f} | "
            f"Infer={algo_res['normal']['infer_ms_per_step']:.3f}ms",
            flush=True,
        )

    # Save ASRA-MAPPO dynamics CSV
    if asra_dyn_all:
        csv_path = os.path.join(args.out_dir, "asra_tau_kl_dynamics.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "tau_t_mean", "actual_kl_mean", "target_kl", "ep_return_mean"])
            for t in range(len(asra_dyn_all[0])):
                w.writerow([
                    asra_dyn_all[0][t]["step"],
                    f"{np.mean([d[t]['tau_t'] for d in asra_dyn_all]):.6f}",
                    f"{np.mean([d[t]['actual_kl'] for d in asra_dyn_all]):.6f}",
                    f"{asra_dyn_all[0][t]['target_kl']:.6f}",
                    f"{np.mean([d[t]['ep_return'] for d in asra_dyn_all]):.4f}",
                ])

    out_json = os.path.join(args.out_dir, "smoke_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2x2 Summary Figure: Curves + Stress Tests + ASRA tau/KL + Trajectory demo
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    palette = {
        "MAPPO": "#2b6cb0",
        "QMIX": "#718096",
        "DrIGM-QMIX(TV)": "#805ad5",
        "SRPO(tau=10)": "#dd6b20",
        "ASRA-MAPPO": "#2f855a",
    }

    # (1) Convergence curves
    ax = axes[0, 0]
    for label, _, _ in algos:
        cs = summary["algos"][label]["curves"]
        min_len = min(len(c) for c in cs)
        xs = np.array([cs[0][i]["step"] for i in range(min_len)]) / 1000.0
        ys = np.mean([[c[i]["team_return"] for i in range(min_len)] for c in cs], axis=0)
        ax.plot(xs, ys, label=label, color=palette[label], linewidth=2)
    ax.set_title("(a) Training Curves (N=4 Sensor Coverage)")
    ax.set_xlabel("Env Steps (k)")
    ax.set_ylabel("Episode Team Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (2) 4 Stress Tests Grouped Bar Chart
    ax = axes[0, 1]
    conds = [("normal", "Normal"), ("dropout_1", "Dropout-1"), ("obs_noise_0.2", "Noise 0.2"), ("cross_play", "Cross-Play")]
    x = np.arange(len(conds))
    w_bar = 0.16
    for i, (label, _, _) in enumerate(algos):
        vals = [summary["algos"][label][ck]["team_return"] for ck, _ in conds]
        ax.bar(x + (i - 2) * w_bar, vals, width=w_bar, color=palette[label], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([cn for _, cn in conds])
    ax.set_ylabel("Team Return")
    ax.set_title("(b) Stress-Test Comparison (Smoke, 2 Seeds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (3) ASRA-MAPPO tau_t & KL dynamics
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
        l3 = ax2.plot(xs, taus, "-", color="#2f855a", linewidth=2, label="Adaptive $\\tau_t$")
        ax2.set_yscale("log")
        ax2.set_ylabel("Adaptive $\\tau_t$ (log)")
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
    ax.set_title("(c) ASRA-MAPPO Adaptive $\\tau_t$ & KL Tracking")
    ax.grid(True, alpha=0.3)

    # (4) 4-node Trajectory Demo (ASRA-MAPPO)
    ax = axes[1, 1]
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in STATIC_OBSTACLES:
        grid[r, c] = 1.0
    ax.imshow(grid, cmap="Greys", alpha=0.35, origin="upper")
    tr_pos = np.array([t for t in DEFAULT_TARGETS])
    ax.scatter(tr_pos[:, 1], tr_pos[:, 0], marker="*", s=140, color="#d69e2e", edgecolor="black", zorder=5, label="PoI Targets")
    demo_traj, _ = trajs_demo["ASRA-MAPPO"]
    ag_colors = ["#2b6cb0", "#2f855a", "#dd6b20", "#805ad5"]
    for i in range(args.num_agents):
        pts = demo_traj[:, i, :]
        ax.plot(pts[:, 1], pts[:, 0], color=ag_colors[i % len(ag_colors)], alpha=0.75, linewidth=1.8, label=f"Sensor {i}")
        ax.scatter([pts[0, 1]], [pts[0, 0]], marker="o", s=50, color=ag_colors[i % len(ag_colors)], zorder=6)
        ax.scatter([pts[-1, 1]], [pts[-1, 0]], marker="s", s=55, color=ag_colors[i % len(ag_colors)], edgecolor="black", zorder=6)
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(GRID_SIZE - 0.5, -0.5)
    ax.set_title("(d) ASRA-MAPPO 4-Sensor Trajectory (1 ep)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "smoke_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved smoke_summary.json and {plot_path}", flush=True)


if __name__ == "__main__":
    main()
