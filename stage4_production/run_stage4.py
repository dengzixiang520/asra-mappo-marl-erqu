"""
Stage 4 Production Part 1: Full Resumable 5-Seed Paper Experiment Suite
Covers:
  - Exp 1: Main Benchmark & Scalability (N = 4, 6, 8; 6 core algos; 5 seeds 0..4; 400k steps; 50 eps/cond)
  - Exp 2: Zero-Retrain Sensor Noise Sweep on N=4 (sigma in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
  - Exp 3: Full Ablation Chain + kl_start Sensitivity on N=4 (5 seeds for ablations, 3 seeds for sens.)
  - Exp 4: Wilcoxon / Mann-Whitney U Statistical Tests + Unified 1000-step Pure Inference Benchmark
           + 5 Publication-Grade 300 DPI Figures (both .png and .pdf vector outputs!)

Resumability:
  - Every (exp, scale, algo, seed) immediately caches lightweight JSON to:
      stage4_production/cache/<key>.json
    and local-only model weights (gitignored!) to:
      stage4_production/checkpoints/<key>.pt
  - Re-running this script automatically loads cached JSONs & skips finished seeds.
"""

import os
import csv
import json
import time
import argparse
import numpy as np
import torch
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_production import VecSensorCoverageEnvProd, SCALE_PRESETS
from algorithms_prod import train_pg_prod, train_qmix_prod, build_pg_actor, QNet, make_agent_ids
from verify_gate import eval_prod


def setup_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


PALETTE = {
    "MAPPO": "#718096",
    "QMIX": "#a0aec0",
    "DrIGM-QMIX(TV)": "#805ad5",
    "WALL-MAPPO": "#e53e3e",
    "SRPO(tau=10)": "#dd6b20",
    "ASRA-MAPPO": "#2f855a",
    "GAT-MAPPO": "#2b6cb0",
    "SR-GAT(tau=0.5)": "#d69e2e",
    "SR-GAT(tau=10)": "#b7791f",
    "SR-GAT(tau=50)": "#975a16",
    "TimeDecay-GAT": "#3182ce",
    "ASRA(w/o RiskMix)": "#38b2ac",
    "ASRA(w/o NoiseReg)": "#68d391",
    "ASRA(+NoiseReg)": "#68d391",
}


def load_or_train(
    cache_dir, ckpt_dir, key_name, algo_key, is_q, num_agents, seed, total_steps, device, kwargs
):
    cpath = os.path.join(cache_dir, f"{key_name}.json")
    wpath = os.path.join(ckpt_dir, f"{key_name}.pt")
    if os.path.exists(cpath) and os.path.exists(wpath):
        with open(cpath, "r", encoding="utf-8") as f:
            rec = json.load(f)
        env_tmp = VecSensorCoverageEnvProd(num_envs=1, num_agents=num_agents)
        if is_q:
            m = QNet(env_tmp.obs_dim, num_agents, env_tmp.n_actions).to(device)
        else:
            m = build_pg_actor(algo_key, env_tmp.obs_dim, env_tmp.nbr_dim, num_agents, env_tmp.n_actions, device)
        m.load_state_dict(torch.load(wpath, map_location=device, weights_only=True))
        m.eval()
        print(f"  [SKIP cached] {key_name}", flush=True)
        return m, rec

    if is_q:
        m, curve, dyn, dt = train_qmix_prod(algo_key, VecSensorCoverageEnvProd, num_agents, seed, total_steps, device, **kwargs)
    else:
        m, curve, dyn, dt = train_pg_prod(algo_key, VecSensorCoverageEnvProd, num_agents, seed, total_steps, device, **kwargs)

    torch.save(m.state_dict(), wpath)
    # Per-seed single-team eval (50 eps per stress condition)
    drop_k = 1 if num_agents == 4 else 2
    ev = {
        "normal": eval_prod(m, None, is_q, num_agents, device, 50, 0, 0.0, 1000 + seed),
        "dropout": eval_prod(m, None, is_q, num_agents, device, 50, drop_k, 0.0, 2000 + seed),
        "obs_noise_0.2": eval_prod(m, None, is_q, num_agents, device, 50, 0, 0.2, 3000 + seed),
        "dropout_noise": eval_prod(m, None, is_q, num_agents, device, 50, drop_k, 0.15, 5000 + seed),
    }
    if num_agents == 6:
        ev["dropout_1"] = eval_prod(m, None, is_q, num_agents, device, 50, 1, 0.0, 2500 + seed)
    rec = {
        "key": key_name,
        "algo_key": algo_key,
        "num_agents": num_agents,
        "seed": seed,
        "train_time_s": float(dt),
        "eval": ev,
        "curve": curve,
        "dynamics": dyn,
    }
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(
        f"  [DONE] {key_name:36s} {dt:5.1f}s | Norm={ev['normal']['team_return']:6.2f} "
        f"(aoi={ev['normal']['coverage_rate']:.3f}, coll={ev['normal']['collision_rate']:.4f}) | "
        f"Drop={ev['dropout']['team_return']:6.2f} | N0.2={ev['obs_noise_0.2']['team_return']:6.2f} | "
        f"D+N={ev['dropout_noise']['team_return']:6.2f}",
        flush=True,
    )
    return m, rec


def compute_cross_play(models, is_q, num_agents, device, num_eps=50):
    K = len(models)
    vals, covs, estds, colls = [], [], [], []
    if K < 2:
        return {"mean": 0.0, "std": 0.0, "coverage_rate": 0.0, "energy_std": 0.0, "collision_rate": 0.0, "pairs": []}
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            r = eval_prod(models[i], models[j], is_q, num_agents, device, num_eps, 0, 0.0, 4000 + i * 10 + j)
            vals.append(r["team_return"])
            covs.append(r["coverage_rate"])
            estds.append(r["energy_std"])
            colls.append(r["collision_rate"])
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "coverage_rate": float(np.mean(covs)),
        "energy_std": float(np.mean(estds)),
        "collision_rate": float(np.mean(colls)),
        "pairs": [float(v) for v in vals],
    }


@torch.no_grad()
def bench_inference(deployed, num_agents, device, n_warmup=50, n_steps=1000):
    env = VecSensorCoverageEnvProd(num_envs=1, num_agents=num_agents, max_steps=100, seed=777)
    obs, nbr, mask, _ = env.reset()
    to = torch.from_numpy(obs).to(device)
    tn = torch.from_numpy(nbr).to(device)
    tm = torch.from_numpy(mask).to(device)
    fo = to.reshape(-1, env.obs_dim)
    fn = tn.reshape(-1, num_agents, env.nbr_dim)
    fm = tm.reshape(-1, num_agents)
    aid = make_agent_ids(1, num_agents, device)
    out = {}
    for label, model, is_q in deployed:
        model.eval()
        for _ in range(n_warmup):
            _ = model(to).argmax(dim=-1) if is_q else model.forward_logits(fo, fn, fm, aid).argmax(dim=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            _ = model(to).argmax(dim=-1) if is_q else model.forward_logits(fo, fn, fm, aid).argmax(dim=-1)
        torch.cuda.synchronize()
        out[label] = float((time.perf_counter() - t0) * 1000.0 / n_steps)
    return out


def agg_group(recs, cp):
    def ms(cond, metric):
        arr = [r["eval"][cond][metric] for r in recs]
        return float(np.mean(arr)), float(np.std(arr))

    out = {
        "train_time_mean_s": float(np.mean([r["train_time_s"] for r in recs])),
        "cross_play": cp,
    }
    conds = ["normal", "dropout", "obs_noise_0.2", "dropout_noise"]
    if "dropout_1" in recs[0]["eval"]:
        conds.append("dropout_1")
    for c in conds:
        out[c] = {}
        for m in ("team_return", "coverage_rate", "target_captures", "energy_std", "collision_rate"):
            mean, std = ms(c, m)
            out[c][m] = mean
            out[c][f"{m}_std"] = std
        out[c]["per_seed_return"] = [float(r["eval"][c]["team_return"]) for r in recs]
    return out


def save_fig(fig, res_dir, stem):
    fig.savefig(os.path.join(res_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(res_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.png & {stem}.pdf", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asra-key", type=str, required=True, help="Locked ASRA key from Part 0 gate")
    parser.add_argument("--total-steps", type=int, default=400000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--sens-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out-dir", type=str, default=r"d:\erqu\stage4_production\results")
    parser.add_argument("--cache-dir", type=str, default=r"d:\erqu\stage4_production\cache")
    parser.add_argument("--ckpt-dir", type=str, default=r"d:\erqu\stage4_production\checkpoints")
    args = parser.parse_args()

    setup_pub_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for d in (args.out_dir, args.cache_dir, args.ckpt_dir):
        os.makedirs(d, exist_ok=True)

    asra_base_kw = dict(tau_init=2.0, kl_start=0.12, kl_end=0.005, eta_lam=0.35, lam_min=0.067, lam_max=20.0, obs_reg_std=0.05)

    core_algos = [
        ("MAPPO",          "mappo",         False, {}),
        ("QMIX",           "qmix",          True,  {}),
        ("DrIGM-QMIX(TV)", "drigm_qmix_tv", True,  {"rho": 0.2}),
        ("WALL-MAPPO",     "wall_mappo",    False, {"wall_obs_eps": 0.15, "wall_act_eps": 0.15}),
        ("SRPO(tau=10)",   "srpo",          False, {"fixed_tau": 10.0}),
        ("ASRA-MAPPO",     args.asra_key,   False, asra_base_kw),
    ]

    # ============================================================
    # EXP 1: Main Benchmark & Scalability (N = 4, 6, 8; 5 seeds)
    # ============================================================
    exp1_summary = {"total_steps": args.total_steps, "seeds": args.seeds, "locked_asra_key": args.asra_key, "scales": {}}
    exp1_models_n4 = {}
    exp1_recs_all = {4: {}, 6: {}, 8: {}}
    exp1_cp_cache = {}

    for N in (4, 6, 8):
        print(f"\n==================== EXP 1: N={N} ({SCALE_PRESETS[N]['grid_size']}x{SCALE_PRESETS[N]['grid_size']}) ====================", flush=True)
        exp1_summary["scales"][str(N)] = {}
        for label, akey, is_q, kw in core_algos:
            models, recs = [], []
            for s in args.seeds:
                kname = f"exp1_N{N}_{label.replace('(', '_').replace(')', '').replace('=', '')}_s{s}"
                m, r = load_or_train(args.cache_dir, args.ckpt_dir, kname, akey, is_q, N, s, args.total_steps, device, kw)
                models.append(m)
                recs.append(r)
            cp_path = os.path.join(args.cache_dir, f"cp_exp1_N{N}_{label.replace('(', '_').replace(')', '').replace('=', '')}.json")
            if os.path.exists(cp_path):
                cp = json.load(open(cp_path, "r", encoding="utf-8"))
            else:
                cp = compute_cross_play(models, is_q, N, device, num_eps=50)
                with open(cp_path, "w", encoding="utf-8") as f:
                    json.dump(cp, f, indent=2)
            exp1_recs_all[N][label] = recs
            exp1_summary["scales"][str(N)][label] = agg_group(recs, cp)
            if N == 4:
                exp1_models_n4[label] = (models, is_q)
            print(f"  >> [N={N} {label:15s}] Norm={exp1_summary['scales'][str(N)][label]['normal']['team_return']:.2f} | CP={cp['mean']:.2f} +- {cp['std']:.2f}", flush=True)

    with open(os.path.join(args.out_dir, "exp1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(exp1_summary, f, indent=2)

    # ============================================================
    # EXP 2: Zero-Retrain Sensor Noise Sweep (N=4, sigma in 0..0.30)
    # ============================================================
    print("\n==================== EXP 2: Noise Sweep (N=4, zero retrain) ====================", flush=True)
    sigmas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    noise_sweep = {"sigmas": sigmas, "algos": {}}
    csv_ns = os.path.join(args.out_dir, "exp2_noise_sweep.csv")
    with open(csv_ns, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["algo", "sigma", "return_mean", "return_std", "aoi_cov_mean", "collision_rate_mean"])
        for label, _, _, _ in core_algos:
            models, is_q = exp1_models_n4[label]
            noise_sweep["algos"][label] = {"return_mean": [], "return_std": [], "aoi_cov_mean": []}
            for sg in sigmas:
                rets, covs, colls = [], [], []
                for idx, m in enumerate(models):
                    ev = eval_prod(m, None, is_q, 4, device, 50, 0, sg, 7000 + int(sg * 100) + idx)
                    rets.append(ev["team_return"])
                    covs.append(ev["coverage_rate"])
                    colls.append(ev["collision_rate"])
                rm, rs, cm, km = float(np.mean(rets)), float(np.std(rets)), float(np.mean(covs)), float(np.mean(colls))
                noise_sweep["algos"][label]["return_mean"].append(rm)
                noise_sweep["algos"][label]["return_std"].append(rs)
                noise_sweep["algos"][label]["aoi_cov_mean"].append(cm)
                w.writerow([label, sg, f"{rm:.4f}", f"{rs:.4f}", f"{cm:.4f}", f"{km:.5f}"])
            print(f"  NoiseSweep {label:15s}: " + " ".join(f"{v:5.1f}" for v in noise_sweep["algos"][label]["return_mean"]), flush=True)
    with open(os.path.join(args.out_dir, "exp2_noise_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(noise_sweep, f, indent=2)

    # ============================================================
    # EXP 3: Ablation Chain (N=4, 5 seeds) + kl_start Sensitivity
    # ============================================================
    print("\n==================== EXP 3: Ablation & Sensitivity (N=4) ====================", flush=True)
    reg_ab_label = "ASRA(+NoiseReg)" if args.asra_key == "asra_mappo_noreg" else "ASRA(w/o NoiseReg)"
    reg_ab_key = "asra_mappo_fixedreg" if args.asra_key == "asra_mappo_noreg" else "asra_mappo_noreg"
    ablation_defs = [
        ("GAT-MAPPO",           "gat_mappo",             {}),
        ("SR-GAT(tau=0.5)",     "sr_gat_mappo",          {"fixed_tau": 0.5}),
        ("SR-GAT(tau=10)",      "sr_gat_mappo",          {"fixed_tau": 10.0}),
        ("SR-GAT(tau=50)",      "sr_gat_mappo",          {"fixed_tau": 50.0}),
        ("TimeDecay-GAT",       "timedecay_gat_mappo",   {}),
        ("ASRA(w/o RiskMix)",   "asra_mappo_noriskmix",  dict(asra_base_kw, obs_reg_std=0.0)),
        (reg_ab_label,          reg_ab_key,              asra_base_kw),
    ]
    exp3 = {
        "ablations": {
            "MAPPO": exp1_summary["scales"]["4"]["MAPPO"],
            "ASRA-MAPPO": exp1_summary["scales"]["4"]["ASRA-MAPPO"],
        },
        "sensitivity": {},
    }
    for label, akey, kw in ablation_defs:
        models, recs = [], []
        for s in args.seeds:
            kname = f"exp3_N4_{label.replace('(', '_').replace(')', '').replace('=', '').replace('/', '_').replace(' ', '')}_s{s}"
            m, r = load_or_train(args.cache_dir, args.ckpt_dir, kname, akey, False, 4, s, args.total_steps, device, kw)
            models.append(m)
            recs.append(r)
        cp = compute_cross_play(models, False, 4, device, num_eps=50)
        exp3["ablations"][label] = agg_group(recs, cp)

    for ks in (0.06, 0.12, 0.20):
        kw = dict(asra_base_kw, kl_start=ks)
        if abs(ks - 0.12) < 1e-6:
            # Reuse Exp 1 ASRA-MAPPO directly!
            exp3["sensitivity"][str(ks)] = exp1_summary["scales"]["4"]["ASRA-MAPPO"]
            continue
        models, recs = [], []
        for s in args.sens_seeds:
            kname = f"exp3_sens_kl{ks}_s{s}"
            m, r = load_or_train(args.cache_dir, args.ckpt_dir, kname, args.asra_key, False, 4, s, args.total_steps, device, kw)
            models.append(m)
            recs.append(r)
        cp = compute_cross_play(models, False, 4, device, num_eps=50)
        exp3["sensitivity"][str(ks)] = agg_group(recs, cp)

    with open(os.path.join(args.out_dir, "exp3_ablation_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(exp3, f, indent=2)

    # Save ASRA-MAPPO tau/KL dynamics CSV from Exp 1 N=4
    asra_dyns = [r["dynamics"] for r in exp1_recs_all[4]["ASRA-MAPPO"] if r["dynamics"]]
    if asra_dyns:
        with open(os.path.join(args.out_dir, "exp4_asra_N4_dynamics.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "tau_mean", "tau_std", "actual_kl_mean", "actual_kl_std", "target_kl", "p_adv"])
            for t in range(len(asra_dyns[0])):
                ts = [d[t]["tau_t"] for d in asra_dyns]
                aks = [d[t]["actual_kl"] for d in asra_dyns]
                w.writerow([
                    asra_dyns[0][t]["step"],
                    f"{np.mean(ts):.6f}", f"{np.std(ts):.6f}",
                    f"{np.mean(aks):.6f}", f"{np.std(aks):.6f}",
                    f"{asra_dyns[0][t]['target_kl']:.6f}",
                    f"{asra_dyns[0][t]['p_adv']:.4f}",
                ])

    # ============================================================
    # EXP 4: Statistical Significance + Unified Inference Timing
    # ============================================================
    print("\n==================== EXP 4: Stats, Timing & 300 DPI Figures ====================", flush=True)
    wilcoxon_out = {"N4": {}, "N6": {}, "N8": {}}
    for N in (4, 6, 8):
        asra_data = exp1_summary["scales"][str(N)]["ASRA-MAPPO"]
        for cond in ("normal", "dropout", "obs_noise_0.2", "dropout_noise"):
            xa = np.array(asra_data[cond]["per_seed_return"])
            wilcoxon_out[f"N{N}"][cond] = {}
            for label, _, _, _ in core_algos:
                if label == "ASRA-MAPPO":
                    continue
                xb = np.array(exp1_summary["scales"][str(N)][label][cond]["per_seed_return"])
                try:
                    w_p = float(stats.wilcoxon(xa, xb).pvalue)
                except ValueError:
                    w_p = 1.0
                try:
                    u_p = float(stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
                except ValueError:
                    u_p = 1.0
                wilcoxon_out[f"N{N}"][cond][label] = {
                    "diff_mean": float(xa.mean() - xb.mean()),
                    "wilcoxon_p": w_p,
                    "mannwhitneyu_p": u_p,
                }

    deployed = [(label, exp1_models_n4[label][0][0], exp1_models_n4[label][1]) for label, _, _, _ in core_algos]
    infer_ms = bench_inference(deployed, 4, device, n_warmup=50, n_steps=1000)
    wilcoxon_out["unified_infer_ms_N4"] = infer_ms
    wilcoxon_out["train_time_mean_s_N4"] = {label: exp1_summary["scales"]["4"][label]["train_time_mean_s"] for label, _, _, _ in core_algos}
    with open(os.path.join(args.out_dir, "wilcoxon_stats.json"), "w", encoding="utf-8") as f:
        json.dump(wilcoxon_out, f, indent=2)
    print("  Unified infer ms/step (N=4):", {k: round(v, 4) for k, v in infer_ms.items()}, flush=True)

    # ============================================================
    # 5 Publication-Grade 300 DPI Figures (.png + .pdf)
    # ============================================================
    # Fig 1: 3-panel training curves (N=4, 6, 8)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    for ax, N in zip(axes, (4, 6, 8)):
        for label, _, _, _ in core_algos:
            recs = exp1_recs_all[N][label]
            ml = min(len(r["curve"]) for r in recs)
            xs = np.array([recs[0]["curve"][i]["step"] for i in range(ml)]) / 1000.0
            mat = np.array([[r["curve"][i]["team_return"] for i in range(ml)] for r in recs])
            mu, sd = mat.mean(axis=0), mat.std(axis=0)
            lw = 2.3 if label == "ASRA-MAPPO" else 1.5
            ax.plot(xs, mu, label=label, color=PALETTE[label], linewidth=lw)
            ax.fill_between(xs, mu - sd, mu + sd, color=PALETTE[label], alpha=0.14)
        ax.set_title(f"$N={N}$ ({SCALE_PRESETS[N]['grid_size']}$\\times${SCALE_PRESETS[N]['grid_size']} Dynamic AoI)")
        ax.set_xlabel("Environment Steps (k)")
        if N == 4:
            ax.set_ylabel("Episode Team Return")
        ax.grid(True, alpha=0.25)
    axes[1].legend(loc="lower right", ncol=2, frameon=True, fontsize=7.5)
    plt.tight_layout()
    save_fig(fig, args.out_dir, "fig1_training_curves")

    # Fig 2: Cross-scale multi-condition stress comparison
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), sharey=False)
    for ax, N in zip(axes, (4, 6, 8)):
        dk_lbl = "Drop-1" if N == 4 else "Drop-2"
        cond_keys = [("normal", "Normal"), ("dropout", dk_lbl), ("obs_noise_0.2", "Noise 0.2"), ("dropout_noise", "D+N"), ("cross_play", "Cross-Play")]
        x = np.arange(len(cond_keys))
        w = 0.13
        for i, (label, _, _, _) in enumerate(core_algos):
            d = exp1_summary["scales"][str(N)][label]
            vals = [d["cross_play"]["mean"] if ck == "cross_play" else d[ck]["team_return"] for ck, _ in cond_keys]
            errs = [d["cross_play"]["std"] if ck == "cross_play" else d[ck]["team_return_std"] for ck, _ in cond_keys]
            ax.bar(x + (i - 2.5) * w, vals, width=w, yerr=errs, capsize=2, color=PALETTE[label], label=label, edgecolor="white", linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels([cn for _, cn in cond_keys], fontsize=8.5)
        ax.set_title(f"$N={N}$ Stress-Test Return (5 Seeds)")
        if N == 4:
            ax.set_ylabel("Team Return (Greedy Argmax)")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.2, ncol=2, loc="lower left")
    plt.tight_layout()
    save_fig(fig, args.out_dir, "fig2_stress_and_scalability")

    # Fig 3: Noise sweep curve (N=4)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for label, _, _, _ in core_algos:
        mu = np.array(noise_sweep["algos"][label]["return_mean"])
        sd = np.array(noise_sweep["algos"][label]["return_std"])
        lw = 2.6 if label == "ASRA-MAPPO" else 1.7
        marker = "o" if label == "ASRA-MAPPO" else "s"
        ax.plot(sigmas, mu, marker=marker, markersize=4.5, linewidth=lw, color=PALETTE[label], label=label)
        ax.fill_between(sigmas, mu - sd, mu + sd, color=PALETTE[label], alpha=0.12)
    ax.set_xlabel("Sensor Observation & Ranging Noise Std $\\sigma$")
    ax.set_ylabel("Team Return (5 Seeds, 50 eps/seed)")
    ax.set_title("Zero-Retrain Sensing Noise Robustness Sweep ($N=4$)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    save_fig(fig, args.out_dir, "fig3_noise_sweep")

    # Fig 4: 3-panel Ablation + tau/KL dynamics + kl_start sensitivity
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.6))
    ab_order = ["MAPPO", "GAT-MAPPO", "SR-GAT(tau=0.5)", "SR-GAT(tau=10)", "SR-GAT(tau=50)", "TimeDecay-GAT", "ASRA(w/o RiskMix)", reg_ab_label, "ASRA-MAPPO"]
    ax = axes[0]
    y_pos = np.arange(len(ab_order))
    norm_v = [exp3["ablations"][k]["normal"]["team_return"] for k in ab_order]
    rob_v = [np.mean([exp3["ablations"][k][c]["team_return"] for c in ("dropout", "obs_noise_0.2", "dropout_noise")]) for k in ab_order]
    ax.barh(y_pos - 0.18, norm_v, height=0.35, color="#4a5568", label="Normal")
    ax.barh(y_pos + 0.18, rob_v, height=0.35, color="#2f855a", label="Mean Stress (D1/N0.2/D+N)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ab_order, fontsize=8)
    ax.set_xlabel("Team Return")
    ax.set_title("(a) Ablation Study ($N=4$, 5 Seeds)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    if asra_dyns:
        xs = np.array([d["step"] for d in asra_dyns[0]]) / 1000.0
        ak_m = np.mean([[d[t]["actual_kl"] for t in range(len(xs))] for d in asra_dyns], axis=0)
        tk = np.array([d["target_kl"] for d in asra_dyns[0]])
        ta_m = np.mean([[d[t]["tau_t"] for t in range(len(xs))] for d in asra_dyns], axis=0)
        l1 = ax.plot(xs, tk, "--", color="#e53e3e", linewidth=2.0, label="Target $\\delta_{KL}(t)$")
        l2 = ax.plot(xs, ak_m, "-", color="#2b6cb0", linewidth=2.0, label="Actual KL")
        ax.set_ylabel("KL Divergence")
        ax.set_xlabel("Environment Steps (k)")
        ax2 = ax.twinx()
        l3 = ax2.plot(xs, ta_m, "-", color="#2f855a", linewidth=2.0, label="Adaptive $\\tau_t$")
        ax2.set_yscale("log")
        ax2.set_ylabel("Adaptive $\\tau_t$ (log)")
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper right")
    ax.set_title("(b) Closed-Loop $\\tau_t$ & KL Tracking")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    kls = ["0.06", "0.12", "0.2"]
    kl_labels = ["0.06", "0.12", "0.20"]
    xk = np.arange(len(kls))
    for i, (ck, cn, col) in enumerate([("normal", "Normal", "#2b6cb0"), ("dropout", "Drop-1", "#dd6b20"), ("obs_noise_0.2", "Noise 0.2", "#2f855a")]):
        vals = [exp3["sensitivity"][k][ck]["team_return"] for k in kls]
        errs = [exp3["sensitivity"][k][ck]["team_return_std"] for k in kls]
        ax.bar(xk + (i - 1) * 0.25, vals, width=0.24, yerr=errs, capsize=3, color=col, label=cn)
    ax.set_xticks(xk)
    ax.set_xticklabels([f"$\\delta_{{start}}={k}$" for k in kl_labels])
    ax.set_ylabel("Team Return")
    ax.set_title("(c) Hyperparameter Sensitivity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)
    plt.tight_layout()
    save_fig(fig, args.out_dir, "fig4_ablation_and_tau_dynamics")

    # Fig 5: Same fixed initial layout Dropout-1 trajectory comparison (MAPPO vs DrIGM-QMIX vs ASRA-MAPPO)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    grid = np.zeros((14, 14))
    for r, c in SCALE_PRESETS[4]["obstacles"]:
        grid[r, c] = 1.0
    ag_cols = ["#2b6cb0", "#2f855a", "#dd6b20", "#805ad5"]
    for ax, label in zip(axes, ("MAPPO", "DrIGM-QMIX(TV)", "ASRA-MAPPO")):
        m, is_q = exp1_models_n4[label]
        tr = eval_prod(m[0], None, is_q, 4, device, 1, dropout_k=1, obs_noise_std=0.0, seed=2026, fixed_init=True, fixed_drop_ids=[0], record_traj=True)
        ax.imshow(grid, cmap="Greys", alpha=0.35, origin="upper")
        traj = tr["traj"]
        for i in range(4):
            pts = traj[:, i, :]
            ls = "--" if i == 0 else "-"
            ax.plot(pts[:, 1], pts[:, 0], color=ag_cols[i], linestyle=ls, linewidth=1.8, alpha=0.85, label=(f"S{i} (dropped@t=30)" if i == 0 else f"S{i}"))
            ax.scatter([pts[0, 1]], [pts[0, 0]], marker="o", s=45, color=ag_cols[i], zorder=5)
            ax.scatter([pts[-1, 1]], [pts[-1, 0]], marker="s", s=55, color=ag_cols[i], edgecolor="black", zorder=5)
            if i == 0:
                ax.scatter([pts[30, 1]], [pts[30, 0]], marker="X", s=110, color="#e53e3e", edgecolor="black", zorder=6)
        ax.set_xlim(-0.5, 13.5)
        ax.set_ylim(13.5, -0.5)
        ax.set_title(f"{label}\nRet={tr['team_return']:.1f} | AoI={tr['coverage_rate']:.3f} | Coll={tr['collision_rate']:.4f}")
        ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    save_fig(fig, args.out_dir, "fig5_dropout_trajectories")

    print("\n=== STAGE 4 PART 1 ALL EXPERIMENTS & FIGURES COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
