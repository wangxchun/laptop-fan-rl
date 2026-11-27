"""Ablation: how the deployed controller hands over to the factory table under sustained heat."""
import json, sys
import numpy as np
from pathlib import Path
from policies import FactoryCurve, Shield
from rl_ppo import RLPolicy
from run_experiments import TablePolicy, load, evaluate
from sim import COND

from paths import RESULTS


class Handover(Shield):
    """Shield + floor, and a mode switch: sustained heavy use (2-min load > thr or heatsink > ts) -> factory table."""

    def __init__(self, inner, thr=0.6, ts=60.0, **kw):
        super().__init__(inner, floor=True, **kw); self.thr, self.ts = thr, ts

    def __call__(self, o):
        u = super().__call__(o)
        f = self.fac.R[self.fac.level]
        heavy = (o["load120"] > self.thr) | (o["Ts"] > self.ts)
        u = np.where(heavy, np.maximum(u, f), u)
        self.prev = u
        return u


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    table = TablePolicy().fit(RLPolicy(load("v2", seed)), COND["train_v2"])
    pols = {"Factory curve": FactoryCurve(),
            "floor 85": Shield(table, floor=True),
            "floor 80": Shield(table, floor=True, t_floor=80.0),
            "floor 75": Shield(table, floor=True, t_floor=75.0),
            "handover 0.6/60": Handover(table),
            "handover 0.5/55": Handover(table, thr=0.5, ts=55.0)}
    res, _ = evaluate(pols, ["test", "hot_room", "dust", "gaming", "combined"], n_test=600)
    json.dump(res, open(RESULTS / f"handover_seed{seed}.json", "w"), indent=1)
