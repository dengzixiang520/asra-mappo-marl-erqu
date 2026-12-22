"""
Stage 4 Part 0: Pre-production Gate Verification (N=4, 14x14, 400k steps, 2 seeds 10 & 20)
Verifies all 3 fixes:
  1. Fair agent_id one-hot on ALL PG Actors & Critics (100% parity with QNet)
  2. Fixed continuous-only obs_reg stored directly into PPO buffer (zero mismatch!)
  3. Locked tau bounds [0.05, 15.0] + rel-KL [0.12 -> 0.005] + RiskMix [1.0 -> 0.25]

Compares 5 groups (all greedy argmax eval, 32 eps/condition):
  MAPPO | GAT-MAPPO | DrIGM-QMIX(TV) | ASRA-MAPPO(noNoiseReg) | ASRA-MAPPO(fixedNoiseReg)

Automatically selects the stronger ASRA-MAPPO variant as `locked_asra_algo`, saves
stage4_production/results/gate_summary.json & gate_comparison.png.
"""

import os
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_production import VecSensorCoverageEnvProd
from algorithms_prod import train_pg_prod, train_qmix_prod, make_agent_ids


@torch.no_grad()
def eval_prod(
    model_a,
    model_b,
    is_q: bool,
    num_agents: int,
    device: torch.device,
    num_episodes: int = 32,
    dropout_k: int = 0,
    obs_noise_std: float = 0.0,
    seed: int = 999,
    fixed_init: bool = False,
    fixed_drop_ids=None,
    record_traj: bool = False,
):
    env = VecSensorCoverageEnvProd(
        num_envs=num_episodes, num_agents=num_agents, max_steps=100,
        dropout_k=dropout_k, obs_noise_std=obs_noise_std,
        fixed_init=fixed_init, seed=seed,
    )
    aid = make_agent_ids(num_episodes, num_agents, device) if not is_q else None
    obs, nbr, mask, _ = env.reset()
    team_r = np.zeros(num_episodes, dtype=np.float64)
    captures = np.zeros(num_episodes, dtype=np.float64)
    move_costs = np.zeros((num_episodes, num_agents), dtype=np.float64)
    collisions = np.zeros(num_episodes, dtype=np.float64)
    aoi_cov = np.zeros(num_episodes, dtype=np.float64)
    traj = [env.pos[0].copy()] if record_traj else None
    dropped_traj = [env.dropped[0].copy()] if record_traj else None
    t_pos_last = None
    half = num_agents // 2

    for _ in range(100):
        to = torch.from_numpy(obs).to(device)
        if is_q:
            if model_b is None:
                acts = model_a(to).argmax(dim=-1).cpu().numpy()
            else:
                aa = model_a(to).argmax(dim=-1).cpu().numpy()
                ab = model_b(to).argmax(dim=-1).cpu().numpy()
                acts = np.concatenate([aa[:, :half], ab[:, half:]], axis=1)
        else:
            tn = torch.from_numpy(nbr).to(device)
            tm = torch.from_numpy(mask).to(device)
            fo = to.reshape(-1, env.obs_dim)
            fn = tn.reshape(-1, num_agents, env.nbr_dim)
            fm = tm.reshape(-1, num_agents)
            if model_b is None:
                acts = model_a.forward_logits(fo, fn, fm, aid).argmax(dim=-1).view(num_episodes, num_agents).cpu().numpy()
            else:
                aa = model_a.forward_logits(fo, fn, fm, aid).argmax(dim=-1).view(num_episodes, num_agents).cpu().numpy()
                ab = model_b.forward_logits(fo, fn, fm, aid).argmax(dim=-1).view(num_episodes, num_agents).cpu().numpy()
                acts = np.concatenate([aa[:, :half], ab[:, half:]], axis=1)

        (obs, nbr, mask, _), _, _, info = env.step(acts, fixed_drop_ids=fixed_drop_ids)
        team_r += info["team_reward"]
        captures += info["captures"]
        move_costs += info["move_cost"]
        collisions += info["collisions"]
        aoi_cov += info["coverage_rate"]
        if record_traj:
            traj.append(info["positions"][0].copy())
            dropped_traj.append(info["dropped"][0].copy())
            t_pos_last = info["target_pos"][0].copy()

    res = {
        "team_return": float(team_r.mean()),
        "coverage_rate": float((aoi_cov / 100.0).mean()),
        "target_captures": float(captures.mean()),
        "energy_std": float(move_costs.std(axis=1).mean()),
        "collision_rate": float(collisions.mean() / (num_agents * 100.0)),
    }
    if record_traj:
        res["traj"] = np.stack(traj, axis=0)
        res["dropped_traj"] = np.stack(dropped_traj, axis=0)
        res["target_pos_last"] = t_pos_last
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=400000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\stage4_production\results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    N = 4
    print(f"Running Stage 4 Part 0 Gate (N=4, 14x14, steps={args.total_steps}, seeds={args.seeds}) on {device}", flush=True)

    groups = [
        ("MAPPO",                    "mappo",               False),
        ("GAT-MAPPO",                "gat_mappo",           False),
        ("DrIGM-QMIX(TV)",           "drigm_qmix_tv",       True),
        ("ASRA-MAPPO(noNoiseReg)",   "asra_mappo_noreg",    False),
        ("ASRA-MAPPO(fixedNoiseReg)","asra_mappo_fixedreg", False),
    ]

    summary = {"total_steps": args.total_steps, "seeds": args.seeds, "algos": {}}
    conds = [
        ("normal",        0, 0.0,  1000),
        ("dropout_1",     1, 0.0,  2000),
        ("obs_noise_0.2", 0, 0.2,  3000),
        ("dropout_noise", 1, 0.15, 5000),
    ]

    for label, key, is_q in groups:
        print(f"\n=== Gate Training {label} ===", flush=True)
        models, times, curves = [], [], []
        for s in args.seeds:
            if is_q:
                m, c, _, dt = train_qmix_prod(key, VecSensorCoverageEnvProd, N, s, args.total_steps, device, rho=0.2)
            else:
                m, c, _, dt = train_pg_prod(
                    key, VecSensorCoverageEnvProd, N, s, args.total_steps, device,
                    tau_init=2.0, kl_start=0.12, kl_end=0.005, eta_lam=0.35,
                    lam_min=0.067, lam_max=20.0, obs_reg_std=0.05,
                )
            models.append(m)
            times.append(dt)
            curves.append(c)
            print(f"  seed={s} done in {dt:.1f}s | last_ret={c[-1]['team_return']:.2f} | last_aoi={c[-1]['coverage_rate']:.3f}", flush=True)

        algo_res = {"train_time_mean_s": float(np.mean(times))}
        for cname, dk, ns, sbase in conds:
            lst = [eval_prod(m, None, is_q, N, device, 32, dk, ns, sbase + i) for i, m in enumerate(models)]
            algo_res[cname] = {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
        cp_l = [
            eval_prod(models[0], models[1], is_q, N, device, 32, 0, 0.0, 4000),
            eval_prod(models[1], models[0], is_q, N, device, 32, 0, 0.0, 4001),
        ]
        algo_res["cross_play"] = {k: float(np.mean([x[k] for x in cp_l])) for k in cp_l[0]}
        algo_res["last_curve"] = curves[0][-1]
        summary["algos"][label] = algo_res
        print(
            f"  [Gate {label:26s}] Norm={algo_res['normal']['team_return']:6.2f} (aoi={algo_res['normal']['coverage_rate']:.3f}, "
            f"coll={algo_res['normal']['collision_rate']:.4f}, E={algo_res['normal']['energy_std']:.2f}) | "
            f"Drop1={algo_res['dropout_1']['team_return']:6.2f} | N0.2={algo_res['obs_noise_0.2']['team_return']:6.2f} | "
            f"D+N={algo_res['dropout_noise']['team_return']:6.2f} | CP={algo_res['cross_play']['team_return']:6.2f}",
            flush=True,
        )

    # Auto-select stronger ASRA-MAPPO version across all 5 conditions
    all_5 = ["normal", "dropout_1", "obs_noise_0.2", "dropout_noise", "cross_play"]
    s_noreg = float(np.mean([summary["algos"]["ASRA-MAPPO(noNoiseReg)"][c]["team_return"] for c in all_5]))
    s_fix = float(np.mean([summary["algos"]["ASRA-MAPPO(fixedNoiseReg)"][c]["team_return"] for c in all_5]))
    if s_fix >= s_noreg:
        locked_label, locked_key = "ASRA-MAPPO(fixedNoiseReg)", "asra_mappo_fixedreg"
    else:
        locked_label, locked_key = "ASRA-MAPPO(noNoiseReg)", "asra_mappo_noreg"

    summary["selection"] = {
        "score_noNoiseReg": s_noreg,
        "score_fixedNoiseReg": s_fix,
        "locked_label": locked_label,
        "locked_key": locked_key,
    }
    print(f"\n=== GATE DECISION: noNoiseReg={s_noreg:.2f} vs fixedNoiseReg={s_fix:.2f} -> LOCKED: {locked_key} ===", flush=True)

    # Compare against baselines mean across 5 conditions
    for base in ("MAPPO", "GAT-MAPPO", "DrIGM-QMIX(TV)"):
        sb = float(np.mean([summary["algos"][base][c]["team_return"] for c in all_5]))
        summary["selection"][f"score_{base}"] = sb
        print(f"  Baseline 5-cond mean {base:16s}: {sb:.2f}", flush=True)

    out_json = os.path.join(args.out_dir, "gate_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Gate comparison bar chart
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(all_5))
    w = 0.16
    colors = ["#718096", "#2b6cb0", "#805ad5", "#38b2ac", "#2f855a"]
    for i, (label, _, _) in enumerate(groups):
        vals = [summary["algos"][label][c]["team_return"] for c in all_5]
        ax.bar(x + (i - 2) * w, vals, width=w, color=colors[i], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(["Normal", "Drop-1", "Noise 0.2", "D1+N0.15", "Cross-Play"])
    ax.set_ylabel("Team Return (Fair Argmax, 400k)")
    ax.set_title(f"Stage 4 Part 0 Gate Verification -> Locked: {locked_label}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    plot_p = os.path.join(args.out_dir, "gate_comparison.png")
    plt.savefig(plot_p, dpi=150)
    plt.close(fig)
    print(f"Saved {out_json} and {plot_p}", flush=True)


if __name__ == "__main__":
    main()
