"""Evaluate fan controllers on the test set and on stress conditions never seen in training.

Usage: python fan_lab/run_experiments.py [--seed 0]
Needs models/ppo_v1_seed0.pt and models/ppo_v2_seed<seed>.pt (train_main.py).
Outputs results/results_seed<seed>.json and results/results_seed<seed>.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from policies import PID, FactoryCurve, Shield
from rl_ppo import Net, RLPolicy, featurize
from sim import COND, LEVELS, STEPS, FanEnv, run

from paths import MODELS, RESULTS
N_TEST = 1000


class TablePolicy:
    """RL policy distilled into a lookup table the embedded controller can run:
    die temp (8 bins) x 30-s load average (5 bins) x heatsink temp (6 bins) -> fan level."""
    TJ = np.array([50, 60, 70, 75, 80, 85, 90])
    LD = np.array([0.15, 0.3, 0.5, 0.75])
    TS = np.array([40, 45, 50, 55, 60])

    def idx(self, o):
        return (np.digitize(o["Tj"], self.TJ), np.digitize(o["load30"], self.LD), np.digitize(o["Ts"], self.TS))

    def fit(self, rl, cond, n=512, seed=11):
        votes = np.zeros((len(self.TJ) + 1, len(self.LD) + 1, len(self.TS) + 1, len(LEVELS)))
        env = FanEnv(n, cond, seed=seed); o = env.reset(); done = False
        while not done:
            a = rl(o); k = np.searchsorted(LEVELS, a)
            i, j, m = self.idx(o)
            np.add.at(votes, (i, j, m, k), 1)
            done, _ = env.step(a); o = env.obs()
        # median level per cell; unvisited cells fall back to the factory table's level for that temperature
        cum = votes.cumsum(-1); tot = cum[..., -1:]
        med = (cum >= tot / 2).argmax(-1)
        fac = FactoryCurve()
        tj_mid = np.array([45, 55, 65, 72, 78, 83, 88, 93])
        fb = np.searchsorted(LEVELS, fac.R[np.searchsorted(fac.T, tj_mid, side="right")])
        self.table = np.where(tot[..., 0] > 20, med, fb[:, None, None])
        self.visited = float((tot[..., 0] > 20).mean())
        return self

    def __call__(self, o):
        i, j, m = self.idx(o)
        return LEVELS[self.table[i, j, m]]


def stats(r):
    out = {}
    for k, v in r.items():
        out[k] = float(v.mean())
    out["lost_p99"] = float(np.quantile(r["lost_pct"], 0.99))
    out["episodes_throttled_pct"] = float((r["lost_pct"] > 0.01).mean() * 100)
    out["tmax_p99"] = float(np.quantile(r["tmax"], 0.99))
    return out


def paired_ci(a, b, n=2000, seed=0):
    d = a - b; r = np.random.default_rng(seed)
    m = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def behaviour(policies, cond, n=200, seed=5):
    """Average commanded rpm by situation: short spikes vs sustained load, and pre-emptive moves."""
    out = {}
    for name, p in policies.items():
        env = FanEnv(n, cond, seed=seed); o = env.reset(); done = False
        if hasattr(p, "reset"):
            p.reset(n)
        rec = {"spike": [], "sustained": [], "idle": [], "rise": []}
        while not done:
            a = p(o)
            ld, l30, l120 = o["load"], o["load30"], o["load120"]
            spike = (ld > 0.5) & (l30 < 0.35)
            sus = (l120 > 0.6)
            idle = (l120 < 0.1)
            rise = (ld > 0.8) & (l30 > 0.6) & (o["Tj"] < 75)          # load has arrived, temperature hasn't
            for k, m in (("spike", spike), ("sustained", sus), ("idle", idle), ("rise", rise)):
                if m.any():
                    rec[k].append(a[m])
            done, _ = env.step(a); o = env.obs()
        out[name] = {k: float(np.concatenate(v).mean()) if v else None for k, v in rec.items()}
    return out


def load(ver, seed):
    net = Net(); net.load_state_dict(torch.load(MODELS / f"ppo_{ver}_seed{seed}.pt", weights_only=True))
    return net


def evaluate(pols, conds, n_test=N_TEST):
    res, rows = {}, []
    for cname in conds:
        n = n_test if cname == "test" else 400
        env = FanEnv(n, COND[cname], seed=1000 + sum(map(ord, cname)))
        raw = {name: run(env, p) for name, p in pols.items()}
        base = raw["Factory curve"]
        res[cname] = {}
        for name, r in raw.items():
            s = stats(r)
            if name != "Factory curve":
                s["d_cool_w"] = paired_ci(r["cool_w"], base["cool_w"])
                s["d_cool_pct"] = 100 * s["d_cool_w"][0] / float(base["cool_w"].mean())
            res[cname][name] = s
            rows.append({"cond": cname, "policy": name, **{k: (round(v, 3) if isinstance(v, float) else v)
                                                            for k, v in s.items()}})
        print(cname, {nm: (round(v["cool_w"], 2), round(v["fan_w"], 2), round(v["lost_pct"], 2),
                           round(v["loud_pct"], 1), round(v["churn_per_min"], 2), round(v["tmax_p99"], 1))
                      for nm, v in res[cname].items()}, flush=True)
    return res, rows


CONDS = ["test", "hot_room", "dust", "gaming", "sensor", "worn_fan", "combined"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    v1, v2 = load("v1", 0), load("v2", a.seed)
    table = TablePolicy().fit(RLPolicy(v2), COND["train_v2"])
    pols = {"Factory curve": FactoryCurve(), "PID (80 C)": PID(),
            "v1 RL": RLPolicy(v1), "v1 RL + safety": Shield(RLPolicy(v1)),
            "v1 RL + safety + floor": Shield(RLPolicy(v1), floor=True),
            "v2 RL": RLPolicy(v2), "v2 RL + safety + floor": Shield(RLPolicy(v2), floor=True),
            "v2 table + safety + floor": Shield(table, floor=True)}
    res, rows = evaluate(pols, CONDS)
    beh = behaviour({"Factory curve": FactoryCurve(), "v2 RL": RLPolicy(v2)}, COND["test"])
    beh_hot = behaviour({"Factory curve": FactoryCurve(), "v2 RL": RLPolicy(v2)}, COND["hot_room"])
    print("behaviour", beh, beh_hot)
    json.dump({"results": res, "behaviour": beh, "behaviour_hot": beh_hot, "table_visited": table.visited,
               "table": table.table.tolist()}, open(RESULTS / f"results_seed{a.seed}.json", "w"), indent=1)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("cond", "policy"), k))
    with open(RESULTS / f"results_seed{a.seed}.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
