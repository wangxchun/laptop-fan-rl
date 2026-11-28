"""Independent validation: heavy workloads that played no part in training or in choosing the handover thresholds.

The handover thresholds (2-min load > 60% or heatsink > 60 C) were picked on the stress tests in handover_test.py,
so those results are no longer unseen. This script checks the shipped controller on new heavy workloads and new
random seeds, chosen before running and never used for tuning.

Usage: python fan_lab/holdout_test.py
Outputs results/holdout.json
"""
import json

import numpy as np

from handover_test import Handover
from paths import RESULTS
from policies import FactoryCurve
from rl_ppo import RLPolicy
from run_experiments import TablePolicy, load, paired_ci, stats
from sim import COND, STEPS, Cond, FanEnv, run

N = 400


def export_long(n, rng):
    """Video export: 1-3 min light use, then 12-17 min of ~90% CPU without a break (training scenes last <= 8 min)."""
    L = np.zeros((n, STEPS)); G = np.zeros((n, STEPS))
    for i in range(n):
        a = int(rng.integers(30, 91)); b = min(STEPS, a + int(rng.integers(360, 511)))
        L[i, :a] = 0.15 + 0.05 * rng.random(a)
        L[i, a:b] = 0.9 + 0.04 * rng.standard_normal(b - a)
        L[i, b:] = 0.05 + 0.02 * rng.random(STEPS - b)
    return np.clip(L, 0, 1), G


def hot_call(n, rng):
    """A 20-minute video call with screen sharing: steady ~45% CPU and light GPU use."""
    L = 0.45 + 0.05 * rng.standard_normal((n, STEPS))
    G = np.full((n, STEPS), 0.4)
    return np.clip(L, 0, 1), G


def gpu_mid_cpu(n, rng):
    """GPU-heavy game with moderate CPU: ~50% CPU (below the 60% load trigger) plus full GPU heat."""
    L = 0.5 + 0.08 * rng.standard_normal((n, STEPS))
    G = np.ones((n, STEPS))
    return np.clip(L, 0, 1), G


def compile_marathon(n, rng):
    """Long build: 2-4 min full-load bursts separated by 20-60 s pauses, for the whole episode."""
    L = np.zeros((n, STEPS)); G = np.zeros((n, STEPS))
    for i in range(n):
        t, on = 0, True
        while t < STEPS:
            d = int(rng.integers(60, 121)) if on else int(rng.integers(10, 31))
            L[i, t:t + d] = 0.95 if on else 0.1
            t += d; on = not on
    return L, G


# name -> (physical conditions, custom load generator or None for the simulator's own scenes)
HOLDOUT = {
    "export_long": (Cond(), export_long),
    "hot_call": (Cond(ta_lo=34, ta_hi=38), hot_call),
    "gaming_20w": (Cond(scenes=("gaming", "browsing", "gaming"), gpu_w=20.0), None),
    "gpu_mid_cpu": (Cond(gpu_w=18.0), gpu_mid_cpu),
    "compile_marathon": (Cond(ta_lo=25, ta_hi=32), compile_marathon),
    "gaming_new_seeds": (COND["gaming"], None),
}


def make_env(name, seed):
    cond, gen = HOLDOUT[name]
    env = FanEnv(N, cond, seed=seed)                  # new seeds, never used in training or tuning
    if gen is not None:
        env.L, env.G = gen(N, np.random.default_rng(seed + 1))
    return env


def main():
    out = {}
    for name in HOLDOUT:
        env = make_env(name, seed=90_000 + sum(map(ord, name)))
        raw = {"Factory curve": run(env, FactoryCurve())}
        for s in [0, 1, 2]:
            v2 = load("v2", s)
            table = TablePolicy().fit(RLPolicy(v2), COND["train_v2"])
            raw[f"v2 RL seed{s}"] = run(env, RLPolicy(v2))
            raw[f"Shipped seed{s}"] = run(env, Handover(table))
        base = raw["Factory curve"]
        out[name] = {}
        for k, r in raw.items():
            st = stats(r)
            if k != "Factory curve":
                st["d_lost_pct"] = paired_ci(r["lost_pct"], base["lost_pct"])
                st["d_cool_pct"] = 100 * (st["cool_w"] / float(base["cool_w"].mean()) - 1)
            out[name][k] = st
        print(f"\n{name}")
        print(f"  {'policy':16s} {'lost%':>7s} {'d_lost (95% CI)':>26s} {'ep thr%':>8s} {'Tmax p99':>9s} "
              f"{'cool W':>7s} {'d_cool%':>8s} {'>40dBA%':>8s}")
        for k, st in out[name].items():
            d = st.get("d_lost_pct")
            ds = f"{d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]" if d else ""
            print(f"  {k:16s} {st['lost_pct']:7.3f} {ds:>26s} {st['episodes_throttled_pct']:8.1f} "
                  f"{st['tmax_p99']:9.1f} {st['cool_w']:7.2f} {st.get('d_cool_pct', 0):+8.1f} {st['loud_pct']:8.1f}")
    json.dump(out, open(RESULTS / "holdout.json", "w"), indent=1)


if __name__ == "__main__":
    main()
