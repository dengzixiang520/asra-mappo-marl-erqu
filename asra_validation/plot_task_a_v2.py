"""
Generates Task A v2 comparison & mechanism figures (normalized relative KL dual update):
- asra_validation/results/v2_tau_kl_dynamics.png
- asra_validation/results/v2_summary.json
"""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = r"d:\erqu\asra_validation\results"


def read_dyn(path):
    rows = {k: [] for k in ["step", "tau_t_mean", "tau_t_std", "actual_kl_mean", "actual_kl_std", "target_kl", "ep_return_mean"]}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in rows:
                rows[k].append(float(r[k]))
    return {k: np.array(v) for k, v in rows.items()}


def main():
    oc_v2_p = os.path.join(RES_DIR, "v2_overcooked_adaptive_summary.json")
    t_v2_p = os.path.join(RES_DIR, "v2_tag_V2_summary.json")
    oc_v1_p = os.path.join(RES_DIR, "overcooked_adaptive_summary.json")
    ref_tag = json.load(open(r"d:\erqu\tag_srpo\results\summary.json", "r", encoding="utf-8"))["stats"]

    oc_v2 = json.load(open(oc_v2_p, "r", encoding="utf-8")) if os.path.exists(oc_v2_p) else None
    t_v2 = json.load(open(t_v2_p, "r", encoding="utf-8")) if os.path.exists(t_v2_p) else None
    oc_v1 = json.load(open(oc_v1_p, "r", encoding="utf-8")) if os.path.exists(oc_v1_p) else None

    dyn_items = []
    for label, fname in [
        ("Overcooked v2 (rel-KL, 0.15->0.01)", "v2_overcooked_tau_kl_dynamics.csv"),
        ("Tag v2 (rel-KL, 0.10->0.002)", "v2_tag_V2_tau_kl_dynamics.csv"),
    ]:
        p = os.path.join(RES_DIR, fname)
        if os.path.exists(p):
            dyn_items.append((label, read_dyn(p)))

    if dyn_items:
        fig, axes = plt.subplots(2, len(dyn_items), figsize=(6.0 * len(dyn_items), 6.8), squeeze=False)
        for col, (label, d) in enumerate(dyn_items):
            steps_k = d["step"] / 1000.0
            ax = axes[0, col]
            ax.plot(steps_k, d["target_kl"], "--", color="#e53e3e", linewidth=2.2, label="Target KL $\\delta_{KL}(t)$")
            ax.plot(steps_k, d["actual_kl_mean"], "-", color="#2b6cb0", linewidth=2.0, label="Actual KL (rel-err dual)")
            ax.fill_between(
                steps_k,
                np.maximum(0.0, d["actual_kl_mean"] - d["actual_kl_std"]),
                d["actual_kl_mean"] + d["actual_kl_std"],
                color="#2b6cb0", alpha=0.2,
            )
            ax.set_title(label)
            ax.set_ylabel("KL(adv || teammate)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8.5)

            ax2 = axes[1, col]
            ax2.plot(steps_k, d["tau_t_mean"], "-", color="#2f855a", linewidth=2.0, label="Adaptive $\\tau_t$")
            ax2.fill_between(
                steps_k,
                np.maximum(0.002, d["tau_t_mean"] - d["tau_t_std"]),
                d["tau_t_mean"] + d["tau_t_std"],
                color="#2f855a", alpha=0.2,
            )
            ax2.set_yscale("log")
            ax2.set_xlabel("Environment Steps (k)")
            ax2.set_ylabel("Risk Aversion $\\tau_t$ (log)")
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=8.5)
        plt.tight_layout()
        p_dyn = os.path.join(RES_DIR, "v2_tau_kl_dynamics.png")
        plt.savefig(p_dyn, dpi=150)
        plt.close(fig)
        print("Saved", p_dyn)

    summary = {
        "overcooked_v2": oc_v2["asra_stats"] if oc_v2 else None,
        "overcooked_v2_config": oc_v2["config"] if oc_v2 else None,
        "overcooked_v1_ref": oc_v1["asra_stats"] if oc_v1 else None,
        "overcooked_baselines_ref": oc_v2["baselines_ref"] if oc_v2 else None,
        "tag_v2": {k: t_v2[k] for k in ("config", "seen", "unseen", "mean_time_s", "final_tau_mean", "final_kl_mean")} if t_v2 else None,
        "tag_ref": ref_tag,
    }
    out_p = os.path.join(RES_DIR, "v2_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
