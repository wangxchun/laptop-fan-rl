"""Train a PPO fan controller.

Usage: python fan_lab/train_main.py [seed] [v1|v2]
    v1: trained on the design conditions (room 20-30 C, five everyday usage scenes)
    v2: domain-randomised (room 18-36 C, fan cooling efficiency 70-100%, adds a sustained 'render' scene)
Outputs models/ppo_<ver>_seed<seed>.pt and results/train_<ver>_seed<seed>.json
"""
import json
import sys

import torch

from paths import MODELS, RESULTS
from rl_ppo import train
from sim import COND

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ver = sys.argv[2] if len(sys.argv) > 2 else "v1"
cond = COND["train"] if ver == "v1" else COND["train_v2"]
net, hist = train(cond, iters=300, n_env=256, seed=seed, log_every=20)
torch.save(net.state_dict(), MODELS / f"ppo_{ver}_seed{seed}.pt")
json.dump(hist, open(RESULTS / f"train_{ver}_seed{seed}.json", "w"))
