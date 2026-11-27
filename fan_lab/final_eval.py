"""Final evaluation: shipped controller (v2 lookup table + safety + handover) vs factory curve, PID, and RL versions.
Outputs results/final.json"""
import json
import numpy as np
from pathlib import Path
from policies import PID, FactoryCurve, Shield
from rl_ppo import RLPolicy
from run_experiments import TablePolicy, load, evaluate, CONDS
from handover_test import Handover
from sim import COND, FanEnv, LEVELS

from paths import RESULTS


def habits(p, cond, n=300, seed=21):
    env = FanEnv(n, cond, seed=seed); o = env.reset(); done = False
    if hasattr(p, "reset"):
        p.reset(n)
    cmds, scen = [], []
    while not done:
        a = p(o); cmds.append(env.rpm.copy())
        scen.append(np.select([o["load120"] < 0.1, (o["load"] > 0.5) & (o["load30"] < 0.35), o["load120"] > 0.6],
                              ["idle", "spike", "sustained"], "other"))
        done, _ = env.step(a); o = env.obs()
    R = np.array(cmds).T; S = np.array(scen).T
    on = R > 300
    starts = (on[:, 1:] & ~on[:, :-1]).sum(1)                      # fan start-ups
    hours = R.shape[1] * 2 / 3600
    out = {"starts_per_hour": float(starts.mean() / hours), "off_pct": float((~on).mean() * 100),
           "mean_rpm": float(R.mean())}
    for k in ["idle", "spike", "sustained"]:
        out[f"rpm_{k}"] = float(R[S == k].mean())
    return out


def main():
    res_all = {}
    for seed in [0, 1, 2]:
        v1, v2 = load("v1", 0), load("v2", seed)
        table = TablePolicy().fit(RLPolicy(v2), COND["train_v2"])
        if seed == 0:
            pols = {"Factory curve": FactoryCurve(), "PID (80 C)": PID(), "v1 RL": RLPolicy(v1),
                    "v1 RL + safety": Shield(RLPolicy(v1)), "v2 RL": RLPolicy(v2),
                    "v2 table + safety + floor": Shield(table, floor=True), "Shipped": Handover(table)}
            res, _ = evaluate(pols, CONDS)
            hab = {k: habits(p, COND["test"]) for k, p in [("Factory curve", FactoryCurve()), ("v2 RL", RLPolicy(v2)),
                                                            ("Shipped", Handover(table))]}
            print("habits", hab)
            res_all["seed0"] = res; res_all["habits"] = hab; res_all["table_visited"] = table.visited
        else:
            pols = {"Factory curve": FactoryCurve(), "v2 RL": RLPolicy(v2), "Shipped": Handover(table)}
            res_all[f"seed{seed}"], _ = evaluate(pols, ["test", "gaming", "combined"], n_test=600)
    json.dump(res_all, open(RESULTS / "final.json", "w"), indent=1)


if __name__ == "__main__":
    main()
