"""
Limited-scale reproduction runner for Paper 1 (DrIGM: robust-coMARL).
Runs Non-robust VDN (rho=0.0), Robust VDN rho-contamination (rho=0.008),
and Robust VDN TV-uncertainty (vdn_g, rho=0.5) on SustainGym BuildingEnv (OfficeSmall),
then evaluates across all 6 climate configurations (Env_1 .. Env_6).
"""

import os
import sys
import json
import time
import pickle
import argparse
import subprocess
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robust-coMARL")
OUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "limited_runs")
sys.path.insert(0, REPO_DIR)

NUM_EPISODES = 180
EPSILON_DECAY = 36000
TARGET_UPDATE_FREQ = 7000
EVAL_EPISODES = 30

RUN_SPECS = [
    {"id": "vdn_nonrobust", "alg": "vdn", "rho": 0.0, "label": "VDN (Non-robust, rho=0.0)"},
    {"id": "vdn_contam", "alg": "vdn", "rho": 0.008, "label": "DrIGM VDN (rho-contam, rho=0.008)"},
    {"id": "vdn_tv", "alg": "vdn_g", "rho": 0.5, "label": "DrIGM VDN (TV, rho=0.5)"},
]


def patch_config(run_id: str):
    import configs.config as cfg

    run_dir = os.path.join(OUT_ROOT, run_id)
    log_dir = os.path.join(OUT_ROOT, "logs")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    cfg.NETWORK_PARAMS["epsilon_decay"] = EPSILON_DECAY
    for key in ("vdn", "vdn_g"):
        cfg.TRAINING_PARAMS[key]["num_episodes"] = NUM_EPISODES
        cfg.TRAINING_PARAMS[key]["eval_freq"] = NUM_EPISODES + 999  # evaluate cleanly post-training
        cfg.TRAINING_PARAMS[key]["target_update_freq"] = TARGET_UPDATE_FREQ

    cfg.create_results_dir = lambda algorithm, rho_value: run_dir
    cfg.create_log_file = lambda algorithm: os.path.join(log_dir, f"{run_id}.log")
    return cfg, run_dir


def run_worker(run_id: str, alg: str, rho: float):
    torch.set_num_threads(2)
    cfg, run_dir = patch_config(run_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{run_id}] Starting on {device} | alg={alg}, rho={rho}, episodes={NUM_EPISODES}", flush=True)
    t0 = time.time()

    if alg == "vdn":
        from algorithms.vdn import RobustVDN
        trainer = RobustVDN(rho_value=rho, device=device)
    elif alg == "vdn_g":
        from algorithms.vdn_g import RobustVDNG
        trainer = RobustVDNG(rho_value=rho, device=device)
    else:
        raise ValueError(f"Unsupported alg: {alg}")

    # Ensure algorithms' module-level imports of create_results_dir / create_log_file use patched path
    import algorithms.vdn as vdn_mod
    import algorithms.vdn_g as vdng_mod
    vdn_mod.create_results_dir = cfg.create_results_dir
    vdn_mod.create_log_file = cfg.create_log_file
    vdng_mod.create_results_dir = cfg.create_results_dir
    vdng_mod.create_log_file = cfg.create_log_file

    results = trainer.train()
    elapsed = time.time() - t0
    meta = {
        "run_id": run_id,
        "alg": alg,
        "rho": rho,
        "device": str(device),
        "num_episodes": NUM_EPISODES,
        "elapsed_sec": round(elapsed, 2),
        "final_10ep_mean_reward": float(np.mean(results["train_rewards"][-10:])),
        "run_dir": run_dir,
    }
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{run_id}] Finished in {elapsed:.1f}s | last-10 mean={meta['final_10ep_mean_reward']:.2f}", flush=True)


def evaluate_all():
    from configs.config import EVAL_CONFIGS, get_network_params
    from environments.env_utils import create_environment, process_obs_dict_partial
    from networks.networks import QNetwork
    from utils.evaluation import select_actions

    net_params = get_network_params()
    device = torch.device("cpu")
    eval_rng = np.random.default_rng(123)
    episode_seeds = eval_rng.integers(0, 200, size=EVAL_EPISODES, dtype=int).tolist()

    # Build envs once per climate config for fast in-process evaluation
    envs = {cfg["name"]: create_environment(cfg) for cfg in EVAL_CONFIGS}
    sample_env = envs[EVAL_CONFIGS[0]["name"]]
    n_agents = len(sample_env.agents)
    n_actions = sample_env.action_spaces[sample_env.agents[0]].n
    agent_list = list(sample_env.agents)
    history_len = net_params["history_len"]

    summary = {"eval_episodes": EVAL_EPISODES, "configs": [c["name"] for c in EVAL_CONFIGS], "runs": {}}

    for spec in RUN_SPECS:
        run_id = spec["id"]
        run_dir = os.path.join(OUT_ROOT, run_id)
        with open(os.path.join(run_dir, "results.pkl"), "rb") as f:
            train_res = pickle.load(f)
        with open(os.path.join(run_dir, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)

        q_nets = []
        for i in range(n_agents):
            net = QNetwork(net_params["obs_dim"], n_actions, hidden_dim=net_params["hidden_dim"]).to(device)
            sd = torch.load(os.path.join(run_dir, "network_parameter", f"agent_{i}_q_network.pt"), map_location=device, weights_only=True)
            net.load_state_dict(sd)
            net.eval()
            q_nets.append(net)

        config_metrics = {}
        print(f"\n=== Evaluating {spec['label']} ===", flush=True)
        for cfg in EVAL_CONFIGS:
            cname = cfg["name"]
            env = envs[cname]
            ep_rewards = []
            with torch.no_grad():
                for s in episode_seeds:
                    obs_dict, _ = env.reset(int(s))
                    obs_partial = process_obs_dict_partial(obs_dict, env)
                    obs_hist = {ag: [obs_partial[ag]] for ag in agent_list}
                    act_hist = {ag: [0] for ag in agent_list}
                    done = False
                    total_r = 0.0
                    while not done:
                        acts = select_actions(q_nets, obs_hist, act_hist, agent_list, device, history_len)
                        action_dict = {ag: a for ag, a in zip(agent_list, acts)}
                        next_obs, rewards, dones, _, _ = env.step(action_dict)
                        total_r += sum(rewards.values())
                        done = any(dones.values())
                        if done:
                            break
                        next_partial = process_obs_dict_partial(next_obs, env)
                        for idx, ag in enumerate(agent_list):
                            obs_hist[ag].append(next_partial[ag])
                            act_hist[ag].append(int(acts[idx]))
                            if len(obs_hist[ag]) > history_len:
                                obs_hist[ag].pop(0)
                                act_hist[ag].pop(0)
                    ep_rewards.append(float(total_r))

            raw_arr = np.array(ep_rewards, dtype=np.float64)
            norm_arr = (raw_arr + 9000.0) / 9000.0
            norm_mean = float(norm_arr.mean())
            norm_se = float(norm_arr.std(ddof=1) / np.sqrt(len(norm_arr)))
            raw_mean = float(raw_arr.mean())
            raw_se = float(raw_arr.std(ddof=1) / np.sqrt(len(raw_arr)))
            config_metrics[cname] = {
                "raw_mean": raw_mean,
                "raw_se": raw_se,
                "norm_mean": norm_mean,
                "norm_se": norm_se,
            }
            print(f"  {cname:26s} | Raw={raw_mean:8.1f} +- {raw_se:5.1f} | Norm={norm_mean:.4f} +- {norm_se:.4f}", flush=True)

        summary["runs"][run_id] = {
            "label": spec["label"],
            "meta": meta,
            "train_rewards": train_res["train_rewards"],
            "eval": config_metrics,
        }

    summary_path = os.path.join(OUT_ROOT, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot training curves & cross-climate normalized returns
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Smoothed training curves
    ax = axes[0]
    window = 10
    for spec in RUN_SPECS:
        r = np.array(summary["runs"][spec["id"]]["train_rewards"], dtype=np.float64)
        norm_r = (r + 9000.0) / 9000.0
        kernel = np.ones(window) / window
        smooth = np.convolve(norm_r, kernel, mode="valid")
        ax.plot(np.arange(window - 1, len(norm_r)) + 1, smooth, label=spec["label"], linewidth=2)
    ax.set_title(f"Training Curve on Env_1 Tucson ({NUM_EPISODES} eps, 10-ep MA)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Normalized Return (Return + 9000) / 9000")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Right: Cross-climate evaluation (ordered as Paper Table 3: Env_1..Env_6)
    ax = axes[1]
    paper_order = [
        ("Training_Config", "Env_1\nTucson"),
        ("Hot_Humid_Miami", "Env_2\nTampa"),
        ("Very_Hot_Humid_Honolulu", "Env_3\nHonolulu"),
        ("Warm_Dry_ElPaso", "Env_4\nElPaso"),
        ("Cool_Marine_Seattle", "Env_5\nSeattle"),
        ("Cold_Chicago", "Env_6\nNewYork"),
    ]
    short_labels = [lbl for _, lbl in paper_order]
    x = np.arange(len(paper_order))
    for spec in RUN_SPECS:
        ev = summary["runs"][spec["id"]]["eval"]
        means = [ev[cname]["norm_mean"] for cname, _ in paper_order]
        ses = [ev[cname]["norm_se"] for cname, _ in paper_order]
        ax.errorbar(x, means, yerr=ses, marker="o", capsize=4, linewidth=2, label=spec["label"])
    ax.set_title(f"Cross-Climate Evaluation ({EVAL_EPISODES} eps/env)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylabel("Normalized Team Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(OUT_ROOT, "limited_drigm_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved summary to {summary_path} and plot to {plot_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--alg", type=str, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.alg, args.rho)
        return

    if args.eval_only:
        evaluate_all()
        return

    os.makedirs(OUT_ROOT, exist_ok=True)
    t_all = time.time()
    procs = []
    for spec in RUN_SPECS:
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker", spec["id"],
            "--alg", spec["alg"],
            "--rho", str(spec["rho"]),
        ]
        log_f = open(os.path.join(OUT_ROOT, f"{spec['id']}_stdout.log"), "w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=REPO_DIR)
        procs.append((spec["id"], p, log_f))
        print(f"Launched worker {spec['id']} (pid={p.pid})", flush=True)

    failed = []
    for rid, p, log_f in procs:
        rc = p.wait()
        log_f.close()
        print(f"Worker {rid} exited with code {rc}", flush=True)
        if rc != 0:
            failed.append(rid)

    if failed:
        raise RuntimeError(f"Workers failed: {failed}")

    print(f"All 3 training runs finished in {time.time() - t_all:.1f}s. Starting evaluation...", flush=True)
    evaluate_all()


if __name__ == "__main__":
    main()
