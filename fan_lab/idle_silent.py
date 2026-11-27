"""Variant for a 'silent at idle' product requirement: fan off when the 2-min load < 10% and the die < 55 C."""
import json
import numpy as np
from pathlib import Path
from policies import FactoryCurve
from rl_ppo import RLPolicy
from run_experiments import TablePolicy, load, evaluate
from handover_test import Handover
from sim import COND

from paths import RESULTS


class IdleSilent(Handover):
    def __call__(self, o):
        u = super().__call__(o)
        u = np.where((o["load120"] < 0.1) & (o["Tj"] < 55), 0.0, u)
        self.prev = u
        return u


if __name__ == "__main__":
    table = TablePolicy().fit(RLPolicy(load("v2", 0)), COND["train_v2"])
    res, _ = evaluate({"Factory curve": FactoryCurve(), "Shipped": Handover(table), "Shipped, silent idle": IdleSilent(table)},
                      ["test"])
    json.dump(res, open(RESULTS / "idle_silent.json", "w"), indent=1)
    for k, v in res["test"].items():
        print(k, {m: round(v[m], 3) for m in ("cool_w", "fan_w", "leak_w", "loud_pct", "dba", "churn_per_min", "lost_pct")})
