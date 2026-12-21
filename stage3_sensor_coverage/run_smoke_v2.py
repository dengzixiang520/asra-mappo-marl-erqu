"""
Task B v2 Smoke Benchmark Runner (AoI Dynamic Coverage + Relative-KL AdaptiveDualTau):
Trains 2 seeds (10, 20) of 6 algorithms on N=4 12x12 Dynamic Sensor Coverage:
  1. MAPPO                (CTDE MLP baseline)
  2. GAT-MAPPO            (Ablation 1: CTDE + LocalAttnPolicy, no SRPO)
  3. DrIGM-QMIX(TV)       (ICLR 2026 TV-robust value factorization)
  4. SRPO(tau=10)         (NeurIPS 2026 Oral decentralized IPPO + fixed tau=10)
  5. SR-GAT-MAPPO(tau=10) (Ablation 2: CTDE + LocalAttnPolicy + fixed tau=10)
  6. ASRA-MAPPO           (Ours: CTDE + LocalAttnPolicy + relative-KL adaptive tau_t)

Evaluates 4 stress conditions (Normal, Dropout-1, Noise 0.2, Cross-Play) AND runs a
UNIFIED independent 1000-step pure-inference latency benchmark at the end of the run
(with critic & adversary discarded) so ms/step is strictly apples-to-apples!

Outputs:
  - stage3_sensor_coverage/results/smoke_v2_summary.json
  - stage3_sensor_coverage/results/asra_v2_tau_kl_dynamics.csv
  - stage3_sensor_coverage/results/smoke_v2_comparison.png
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

from sensor_coverage_env import VecSensorCoverageEnv, STATIC_OBSTACLES, GRID_SIZE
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
    aoi_cov_hist = np.zeros(num_episodes, dtype=np.float64)
    last_uniq_cov = np.zeros(num_episodes, dtype=np.float64)
    traj = [env.pos[0].copy()] if record_traj else None
    t_pos_last = None
    t_act_last = None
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
            t_act_last = info["target_active"][0].copy()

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
        res["target_active_last"] = t_act_last
    return res


@torch.no_grad()
def benchmark_unified_inference(deployed_models, num_agents: int, device: torch.device,
                                batch_envs: int = 1, n_warmup: int = 50, n_steps: int = 1000):
    """Unified standalone pure-inference timing (deployment actors/Q-nets only, critic & adv discarded)."""
    tmp_env = VecSensorCoverageEnv(num_envs=batch_envs, num_agents=num_agents, max_steps=100, seed=777)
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
                _ = model.dist(fo, fn, fm).logits.argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            if is_q:
                _ = model(to).argmax(dim=-1)
            else:
                _ = model.dist(fo, fn, fm).logits.argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
        out[label] = float(dt_ms)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=160000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\stage3_sensor_coverage\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running Task B v2 Sensor Coverage Smoke (N={args.num_agents}, steps={args.total_steps}, seeds={args.seeds}) on {device}", flush=True)

    algos = [
        ("MAPPO",               "mappo",         False),
        ("GAT-MAPPO",           "gat_mappo",     False),
        ("DrIGM-QMIX(TV)",      "drigm_qmix_tv", True),
        ("SRPO(tau=10)",        "srpo",          False),
        ("SR-GAT-MAPPO(tau=10)","sr_gat_mappo",  False),
        ("ASRA-MAPPO",          "asra_mappo",    False),
    ]

    summary = {"version": "v2_aoi_relkl", "num_agents": args.num_agents, "total_steps": args.total_steps, "seeds": args.seeds, "algos": {}, "unified_infer_ms_per_step": {}}
    trajs_demo = {}
    asra_dyn_all = []
    deployed_for_bench = []

    for label, key, is_q in algos:
        print(f"\n=== Training {label} ===", flush=True)
        models, curves, times = [], [], []
        for s in args.seeds:
            if is_q:
                m, c, d, dt = train_qmix_algo(key, VecSensorCoverageEnv, args.num_agents, s, args.total_steps, device)
            else:
                m, c, d, dt = train_pg_algo(
                    key, VecSensorCoverageEnv, args.num_agents, s, args.total_steps, device,
                    fixed_tau=10.0, tau_init=2.0, kl_start=0.12, kl_end=0.005, eta_lam=0.35,
                )
            models.append(m)
            curves.append(c)
            times.append(dt)
            if key == "asra_mappo" and d:
                asra_dyn_all.append(d)
            print(f"  seed={s} done in {dt:.1f}s | last_ret={c[-1]['team_return']:.2f} | last_aoi_cov={c[-1]['coverage_rate']:.3f}", flush=True)

        deployed_for_bench.append((label, models[0], is_q))

        normal_list, drop_list, noise_list = [], [], []
        for idx, m in enumerate(models):
            normal_list.append(eval_models(m, None, is_q, args.num_agents, device, dropout_k=0, obs_noise_std=0.0, seed=1000 + idx, record_traj=(idx == 0)))
            drop_list.append(eval_models(m, None, is_q, args.num_agents, device, dropout_k=1, obs_noise_std=0.0, seed=2000 + idx))
            noise_list.append(eval_models(m, None, is_q, args.num_agents, device, dropout_k=0, obs_noise_std=0.2, seed=3000 + idx))

        cp_list = []
        if len(models) >= 2:
            cp_list.append(eval_models(models[0], models[1], is_q, args.num_agents, device, seed=4000))
            cp_list.append(eval_models(models[1], models[0], is_q, args.num_agents, device, seed=4001))
        else:
            cp_list.append(normal_list[0])

        trajs_demo[label] = (
            normal_list[0].pop("traj"),
            normal_list[0].pop("target_pos_last"),
            normal_list[0].pop("target_active_last"),
        )

        def agg(lst):
            keys = ["team_return", "coverage_rate", "unique_coverage_rate", "target_captures", "energy_std", "collision_rate"]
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
            f"  [Eval {label:20s}] NormR={algo_res['normal']['team_return']:6.2f} "
            f"(aoi={algo_res['normal']['coverage_rate']:.3f}, uniq={algo_res['normal']['unique_coverage_rate']:.3f}, "
            f"caps={algo_res['normal']['target_captures']:4.1f}, coll={algo_res['normal']['collision_rate']:.4f}) | "
            f"Drop1={algo_res['dropout_1']['team_return']:6.2f} | Noise0.2={algo_res['obs_noise_0.2']['team_return']:6.2f} | "
            f"CP={algo_res['cross_play']['team_return']:6.2f} | E_std={algo_res['normal']['energy_std']:.2f}",
            flush=True,
        )

    # Unified independent 1000-step pure-inference timing benchmark
    print("\n=== Unified 1000-step Pure Inference Benchmark (batch=1, deployed net only) ===", flush=True)
    infer_ms = benchmark_unified_inference(deployed_for_bench, args.num_agents, device, batch_envs=1, n_warmup=50, n_steps=1000)
    summary["unified_infer_ms_per_step"] = infer_ms
    for label, ms in infer_ms.items():
        print(f"  {label:20s}: {ms:.4f} ms/step", flush=True)

    # Save ASRA-MAPPO v2 dynamics CSV
    if asra_dyn_all:
        csv_path = os.path.join(args.out_dir, "asra_v2_tau_kl_dynamics.csv")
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

    out_json = os.path.join(args.out_dir, "smoke_v2_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2x2 Summary Figure
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    palette = {
        "MAPPO": "#718096",
        "GAT-MAPPO": "#2b6cb0",
        "DrIGM-QMIX(TV)": "#805ad5",
        "SRPO(tau=10)": "#dd6b20",
        "SR-GAT-MAPPO(tau=10)": "#d69e2e",
        "ASRA-MAPPO": "#2f855a",
    }

    # (a) Convergence curves
    ax = axes[0, 0]
    for label, _, _ in algos:
        cs = summary["algos"][label]["curves"]
        min_len = min(len(c) for c in cs)
        xs = np.array([cs[0][i]["step"] for i in range(min_len)]) / 1000.0
        ys = np.mean([[c[i]["team_return"] for i in range(min_len)] for c in cs], axis=0)
        ax.plot(xs, ys, label=label, color=palette[label], linewidth=2)
    ax.set_title("(a) Training Curves (N=4 Dynamic AoI Coverage)")
    ax.set_xlabel("Env Steps (k)")
    ax.set_ylabel("Episode Team Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # (b) Stress Tests Grouped Bar Chart
    ax = axes[0, 1]
    conds = [("normal", "Normal"), ("dropout_1", "Dropout-1"), ("obs_noise_0.2", "Noise 0.2"), ("cross_play", "Cross-Play")]
    x = np.arange(len(conds))
    w_bar = 0.13
    for i, (label, _, _) in enumerate(algos):
        vals = [summary["algos"][label][ck]["team_return"] for ck, _ in conds]
        ax.bar(x + (i - 2.5) * w_bar, vals, width=w_bar, color=palette[label], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([cn for _, cn in conds])
    ax.set_ylabel("Team Return")
    ax.set_title("(b) Stress-Test Comparison (v2 Smoke, 2 Seeds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    # (c) ASRA-MAPPO tau_t & KL dynamics (relative-KL dual)
    ax = axes[1, 0]
    if asra_dyn_all:
        xs = np.array([d["step"] for d in asra_dyn_all[0]]) / 1000.0
        akls = np.mean([[d[t]["actual_kl"] for t in range(len(xs))] for d in asra_dyn_all], axis=0)
        tkls = np.array([d["target_kl"] for d in asra_dyn_all[0]])
        taus = np.mean([[d[t]["tau_t"] for t in range(len(xs))] for d in asra_dyn_all], axis=0)
        l1 = ax.plot(xs, tkls, "--", color="#e53e3e", linewidth=2, label="Target KL $\\delta_{KL}(t)$")
        l2 = ax.plot(xs, akls, "-", color="#2b6cb0", linewidth=2, label="Actual KL (rel-err)")
        ax.set_ylabel("KL Divergence")
        ax.set_xlabel("Env Steps (k)")
        ax2 = ax.twinx()
        l3 = ax2.plot(xs, taus, "-", color="#2f855a", linewidth=2, label="Adaptive $\\tau_t$")
        ax2.set_yscale("log")
        ax2.set_ylabel("Adaptive $\\tau_t$ (log)")
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
    ax.set_title("(c) ASRA-MAPPO Relative-KL $\\tau_t$ Tracking")
    ax.grid(True, alpha=0.3)

    # (d) 4-node Trajectory Demo (ASRA-MAPPO)
    ax = axes[1, 1]
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for r, c in STATIC_OBSTACLES:
        grid[r, c] = 1.0
    ax.imshow(grid, cmap="Greys", alpha=0.35, origin="upper")
    demo_traj, t_pos_last, t_act_last = trajs_demo["ASRA-MAPPO"]
    ax.scatter(t_pos_last[:, 1], t_pos_last[:, 0], marker="*", s=140, color="#d69e2e", edgecolor="black", zorder=5, label="Final PoI Pos")
    ag_colors = ["#2b6cb0", "#2f855a", "#dd6b20", "#805ad5"]
    for i in range(args.num_agents):
        pts = demo_traj[:, i, :]
        ax.plot(pts[:, 1], pts[:, 0], color=ag_colors[i % len(ag_colors)], alpha=0.75, linewidth=1.8, label=f"Sensor {i}")
        ax.scatter([pts[0, 1]], [pts[0, 0]], marker="o", s=50, color=ag_colors[i % len(ag_colors)], zorder=6)
        ax.scatter([pts[-1, 1]], [pts[-1, 0]], marker="s", s=55, color=ag_colors[i % len(ag_colors)], edgecolor="black", zorder=6)
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(GRID_SIZE - 0.5, -0.5)
    ax.set_title("(d) ASRA-MAPPO 4-Sensor AoI Patrol (1 ep)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "smoke_v2_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {out_json} and {plot_path}", flush=True)


if __name__ == "__main__":
    main()
