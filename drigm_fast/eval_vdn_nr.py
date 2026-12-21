import sys
import json
import torch
import numpy as np

sys.path.insert(0, r"d:\erqu\drigm_fast")
sys.path.insert(0, r"d:\erqu\robust-coMARL")

from run_drigm_fast import BatchedDRQN, PAPER_ORDER, evaluate_model
from configs.config import EVAL_CONFIGS
from environments.env_utils import create_environment

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sd = torch.load(r"d:\erqu\drigm_fast\results\checkpoints\vdn_nr.pt", map_location=dev, weights_only=True)
n_actions = sd["fc_out.weight"].shape[0]
print("Loaded vdn_nr.pt with n_actions =", n_actions, "on", dev, flush=True)

net = BatchedDRQN(5, 6, n_actions, 64).to(dev)
net.load_state_dict(sd)
net.eval()

envs = {c["name"]: create_environment(c) for c in EVAL_CONFIGS}
s1 = np.random.default_rng(11).integers(0, 200, size=15, dtype=int).tolist()
s2 = np.random.default_rng(22).integers(260, 364, size=15, dtype=int).tolist()
s2_paper = np.random.default_rng(33).integers(400, 600, size=15, dtype=int).tolist()

out = {"n_actions": int(n_actions), "eval_episodes": 15, "exp1": {}, "exp2_d260": None, "exp2_d400": None, "exp3_d260": None, "exp3_d400": None}
print("\n=== Exp 1: Climatic Shifts (Day 0..200, 15 eps/env) ===", flush=True)
for c, lbl in PAPER_ORDER:
    r = evaluate_model(net, envs[c], dev, s1)
    out["exp1"][c] = r
    name = lbl.replace("\n", " ")
    print(f"  {name:16s} | Raw={r['raw_mean']:8.1f} +- {r['raw_se']:5.1f} | Norm={r['norm_mean']:.3f} +- {r['norm_se']:.3f}", flush=True)

out["exp2_d260"] = evaluate_model(net, envs["Training_Config"], dev, s2)
out["exp2_d400"] = evaluate_model(net, envs["Training_Config"], dev, s2_paper)
out["exp3_d260"] = evaluate_model(net, envs["Cold_Chicago"], dev, s2)
out["exp3_d400"] = evaluate_model(net, envs["Cold_Chicago"], dev, s2_paper)

for k, title in [
    ("exp2_d260", "Exp 2 (Seasonal Env_1, d260-364)"),
    ("exp2_d400", "Exp 2 (Seasonal Env_1, d400-600)"),
    ("exp3_d260", "Exp 3 (Clim+Seas Env_6, d260-364)"),
    ("exp3_d400", "Exp 3 (Clim+Seas Env_6, d400-600)"),
]:
    r = out[k]
    print(f"  {title:34s} | Raw={r['raw_mean']:8.1f} +- {r['raw_se']:5.1f} | Norm={r['norm_mean']:.3f} +- {r['norm_se']:.3f}", flush=True)

with open(r"d:\erqu\drigm_fast\results\vdn_nr_eval.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("Saved vdn_nr_eval.json", flush=True)
