"""
Generates the Task A combined comparison figures after Overcooked & Tag finish:
- asra_validation/results/tag_adaptive_comparison.png
- asra_validation/results/tau_kl_dynamics.png
- asra_validation/results/summary.json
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
    oc_path = os.path.join(RES_DIR, "overcooked_adaptive_summary.json")
    t1_path = os.path.join(RES_DIR, "tag_A1_summary.json")
    t2_path = os.path.join(RES_DIR, "tag_A2_summary.json")
    ref_tag = json.load(open(r"d:\erqu\tag_srpo\results\summary.json", "r", encoding="utf-8"))["stats"]

    oc = json.load(open(oc_path, "r", encoding="utf-8")) if os.path.exists(oc_path) else None
    t1 = json.load(open(t1_path, "r", encoding="utf-8")) if os.path.exists(t1_path) else None
    t2 = json.load(open(t2_path, "r", encoding="utf-8")) if os.path.exists(t2_path) else None

    # 1. Tag comparison figure
    if t1 or t2:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        for ax, split, title in [(axes[0], "seen", "Tag: Observed Runner"), (axes[1], "unseen", "Tag: Unseen Runner")]:
            names = ["IPPO\nTP", "IPPO\nCP", "SRPO\nτ=10 TP", "SRPO\nτ=10 CP"]
            vals = [ref_tag[split]["ippo"]["tp_m"], ref_tag[split]["ippo"]["cp_m"],
                    ref_tag[split]["srpo"]["tp_m"], ref_tag[split]["srpo"]["cp_m"]]
            errs = [ref_tag[split]["ippo"]["tp_s"], ref_tag[split]["ippo"]["cp_s"],
                    ref_tag[split]["srpo"]["tp_s"], ref_tag[split]["srpo"]["cp_s"]]
            cols = ["#2b6cb0", "#2b6cb0", "#dd6b20", "#dd6b20"]
            if t1:
                names += ["ASRA-A1\nTP", "ASRA-A1\nCP"]
                vals += [t1[split]["tp_m"], t1[split]["cp_m"]]
                errs += [t1[split]["tp_s"], t1[split]["cp_s"]]
                cols += ["#2f855a", "#2f855a"]
            if t2:
                names += ["ASRA-A2\nTP", "ASRA-A2\nCP"]
                vals += [t2[split]["tp_m"], t2[split]["cp_m"]]
                errs += [t2[split]["tp_s"], t2[split]["cp_s"]]
                cols += ["#38b2ac", "#38b2ac"]
            x = np.arange(len(names))
            ax.bar(x, vals, yerr=errs, color=cols, capsize=3, width=0.68)
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=8)
            ax.set_ylabel("Avg Chaser Reward (scaled 0.1)")
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p_tag = os.path.join(RES_DIR, "tag_adaptive_comparison.png")
        plt.savefig(p_tag, dpi=150)
        plt.close(fig)
        print("Saved", p_tag)

    # 2. tau & KL dynamics figure
    dyn_items = []
    for label, fname in [
        ("Overcooked (kl: 0.15->0.01)", "overcooked_tau_kl_dynamics.csv"),
        ("Tag A1 (kl: 0.15->0.01)", "tag_A1_tau_kl_dynamics.csv"),
        ("Tag A2 (kl: 0.08->0.005)", "tag_A2_tau_kl_dynamics.csv"),
    ]:
        p = os.path.join(RES_DIR, fname)
        if os.path.exists(p):
            dyn_items.append((label, read_dyn(p)))

    if dyn_items:
        fig, axes = plt.subplots(2, len(dyn_items), figsize=(5.2 * len(dyn_items), 6.6), squeeze=False)
        for col, (label, d) in enumerate(dyn_items):
            steps_k = d["step"] / 1000.0
            ax = axes[0, col]
            ax.plot(steps_k, d["target_kl"], "--", color="#e53e3e", linewidth=2, label="Target KL $\\delta_{KL}(t)$")
            ax.plot(steps_k, d["actual_kl_mean"], "-", color="#2b6cb0", linewidth=2, label="Actual KL")
            ax.fill_between(steps_k, np.maximum(0, d["actual_kl_mean"] - d["actual_kl_std"]), d["actual_kl_mean"] + d["actual_kl_std"], color="#2b6cb0", alpha=0.2)
            ax.set_title(label)
            ax.set_ylabel("KL(adv || teammate)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

            ax2 = axes[1, col]
            ax2.plot(steps_k, d["tau_t_mean"], "-", color="#2f855a", linewidth=2, label="Adaptive $\\tau_t$")
            ax2.fill_between(steps_k, np.maximum(0.005, d["tau_t_mean"] - d["tau_t_std"]), d["tau_t_mean"] + d["tau_t_std"], color="#2f855a", alpha=0.2)
            ax2.set_yscale("log")
            ax2.set_xlabel("Environment Steps (k)")
            ax2.set_ylabel("Risk Aversion $\\tau_t$ (log)")
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=8)
        plt.tight_layout()
        p_dyn = os.path.join(RES_DIR, "tau_kl_dynamics.png")
        plt.savefig(p_dyn, dpi=150)
        plt.close(fig)
        print("Saved", p_dyn)

    summary = {"overcooked": oc["asra_stats"] if oc else None, "overcooked_ref": oc["baselines_ref"] if oc else None, "tag_ref": ref_tag, "tag_A1": {k: t1[k] for k in ("config", "seen", "unseen", "mean_time_s", "final_tau_mean", "final_kl_mean")} if t1 else None, "tag_A2": {k: t2[k] for k in ("config", "seen", "unseen", "mean_time_s", "final_tau_mean", "final_kl_mean")} if t2 else None}
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved combined Task A summary.json")


if __name__ == "__main__":
    main()
