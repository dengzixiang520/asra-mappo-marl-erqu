"""
Quick 6-minute Option A verification: ASRA-MAPPO(fault-aware) on N=4 (14x14, 400k, seeds 10 & 20).
Compares directly against Part 0 gate_summary.json baselines (strictly apples-to-apples, zero env change!).
"""

import os
import json
import numpy as np
import torch
from env_production import VecSensorCoverageEnvProd
from algorithms_prod import train_pg_prod
from verify_gate import eval_prod


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_dir = r"d:\erqu\stage4_production\results"
    prev = json.load(open(os.path.join(res_dir, "gate_summary.json"), "r", encoding="utf-8"))
    N, total_steps, seeds = 4, 400000, [10, 20]

    print(f"Running Option A Fault-Aware ASRA-MAPPO (p_freeze=0.25, N=4, 400k, seeds={seeds}) on {device}", flush=True)
    models, times = [], []
    for s in seeds:
        m, c, _, dt = train_pg_prod(
            "asra_mappo_fault", VecSensorCoverageEnvProd, N, s, total_steps, device,
            tau_init=2.0, kl_start=0.12, kl_end=0.005, eta_lam=0.35,
            lam_min=0.067, lam_max=20.0, p_freeze=0.25,
        )
        models.append(m)
        times.append(dt)
        print(f"  seed={s} done in {dt:.1f}s | last_ret={c[-1]['team_return']:.2f} | last_aoi={c[-1]['coverage_rate']:.3f}", flush=True)

    conds = [("normal", 0, 0.0, 1000), ("dropout_1", 1, 0.0, 2000), ("obs_noise_0.2", 0, 0.2, 3000), ("dropout_noise", 1, 0.15, 5000)]
    out = {"train_time_mean_s": float(np.mean(times))}
    for cname, dk, ns, sbase in conds:
        lst = [eval_prod(m, None, False, N, device, 32, dk, ns, sbase + i) for i, m in enumerate(models)]
        out[cname] = {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
    cp_l = [
        eval_prod(models[0], models[1], False, N, device, 32, 0, 0.0, 4000),
        eval_prod(models[1], models[0], False, N, device, 32, 0, 0.0, 4001),
    ]
    out["cross_play"] = {k: float(np.mean([x[k] for x in cp_l])) for k in cp_l[0]}

    all5 = ["normal", "dropout_1", "obs_noise_0.2", "dropout_noise", "cross_play"]
    score_fault = float(np.mean([out[c]["team_return"] for c in all5]))
    print(
        f"\n[Gate ASRA-MAPPO(fault)] Norm={out['normal']['team_return']:6.2f} (aoi={out['normal']['coverage_rate']:.3f}, "
        f"coll={out['normal']['collision_rate']:.4f}, E={out['normal']['energy_std']:.2f}) | "
        f"Drop1={out['dropout_1']['team_return']:6.2f} (coll={out['dropout_1']['collision_rate']:.4f}) | "
        f"N0.2={out['obs_noise_0.2']['team_return']:6.2f} | D+N={out['dropout_noise']['team_return']:6.2f} | "
        f"CP={out['cross_play']['team_return']:6.2f} | MEAN5={score_fault:.2f}",
        flush=True,
    )
    print("\nReference Part 0 5-cond means:")
    for k in ("MAPPO", "GAT-MAPPO", "DrIGM-QMIX(TV)", "ASRA-MAPPO(noNoiseReg)"):
        sc = float(np.mean([prev["algos"][k][c]["team_return"] for c in all5]))
        print(f"  {k:24s}: MEAN5={sc:.2f} | Drop1={prev['algos'][k]['dropout_1']['team_return']:.2f}", flush=True)

    prev["algos"]["ASRA-MAPPO(fault)"] = out
    prev["selection"]["score_fault"] = score_fault
    if score_fault >= prev["selection"]["score_noNoiseReg"]:
        prev["selection"]["locked_label"] = "ASRA-MAPPO(fault)"
        prev["selection"]["locked_key"] = "asra_mappo_fault"
    with open(os.path.join(res_dir, "gate_summary_optionA.json"), "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2)
    print(f"Saved gate_summary_optionA.json | WINNER: {prev['selection']['locked_key']}", flush=True)


if __name__ == "__main__":
    main()
