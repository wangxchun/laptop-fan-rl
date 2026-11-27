"""Vectorised laptop thermal simulator for fan-control experiments.

Two-node lumped thermal model (die j, heatsink/chassis s), time step 2 s, 4 Euler sub-steps:
    C_j dTj/dt = P_cpu - (Tj - Ts) / R_js
    C_s dTs/dt = (Tj - Ts) / R_js + P_gpu - G_sa(rpm) (Ts - Ta)
    G_sa(rpm)  = G0 + G1 (rpm / RPM_MAX)^0.8            convective conductance grows sub-linearly with airflow
CPU power  = dynamic (40 W x load x f^2) + leakage (4 W x exp(0.03 (Tj - 60)))   leakage rises with temperature
Fan power  = 3 W x (rpm / 5000)^3                                                 fan affinity law
Throttling = above 95 C the clock factor f drops 0.1 per step (min 0.4), recovers 0.05 per step below 92 C
Noise      = 25 + 30 log10(rpm / 1000) dBA when spinning; 22 dBA (room) when off
Fan dynamics: actual rpm moves half-way to the command each step; minimum spinning speed 1500 rpm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DT, SUB = 2.0, 4
STEPS = 600                      # 20 minutes per episode
RPM_MAX = 5000.0
C_J, R_JS, C_S = 10.0, 0.5, 150.0
T_THROTTLE, T_RECOVER = 95.0, 92.0
LEVELS = np.array([0, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000], dtype=float)


@dataclass
class Cond:
    """Physical conditions; the defaults are the training/design conditions."""
    ta_lo: float = 20.0
    ta_hi: float = 30.0
    g0: float = 0.15
    g1: float = 1.05
    rpm_cap: float = RPM_MAX         # worn fan: lower achievable max
    sens_sd: float = 0.5             # die-temperature sensor noise (C)
    sens_delay: int = 0              # extra steps of sensor delay
    scenes: tuple = ("idle", "office", "browsing", "video", "compile")
    gpu_w: float = 0.0               # sustained GPU heat into the shared heatsink during 'gaming'
    g1_jit: tuple = (1.0, 1.0)       # per-laptop multiplier on fan cooling (dust, unit-to-unit spread)


COND = {
    "train": Cond(),
    "test": Cond(),
    "hot_room": Cond(ta_lo=33, ta_hi=37),
    "dust": Cond(g1=1.05 * 0.7),
    "gaming": Cond(scenes=("gaming", "browsing", "gaming"), gpu_w=15.0),
    "sensor": Cond(sens_sd=2.0, sens_delay=2),
    "worn_fan": Cond(rpm_cap=4000),
}
COND["train_v2"] = Cond(ta_lo=18, ta_hi=36, g1_jit=(0.7, 1.0),
                       scenes=("idle", "office", "browsing", "video", "compile", "render"))
COND["combined"] = Cond(ta_lo=31, ta_hi=35, g1=1.05 * 0.8, scenes=("gaming", "compile", "browsing"), gpu_w=15.0,
                        sens_sd=1.0, sens_delay=1)


def make_load(n: int, rng: np.random.Generator, scenes) -> tuple[np.ndarray, np.ndarray]:
    """CPU utilisation traces (n, STEPS) and a GPU-active mask, from a random sequence of usage scenes."""
    L = np.zeros((n, STEPS)); G = np.zeros((n, STEPS))
    for i in range(n):
        t = 0
        while t < STEPS:
            sc = scenes[rng.integers(len(scenes))]
            ln = int(rng.integers(60, 241))
            e = min(STEPS, t + ln); k = e - t
            if sc == "idle":
                x = 0.03 + 0.02 * rng.random(k)
            elif sc in ("office", "browsing"):
                base, p, hi = (0.12, 0.08, (0.5, 0.9)) if sc == "office" else (0.2, 0.12, (0.6, 1.0))
                x = base + 0.05 * rng.random(k)
                j = 0
                while j < k:
                    if rng.random() < p:
                        d = int(rng.integers(1, 6 if sc == "browsing" else 4))
                        x[j:j + d] = rng.uniform(*hi)
                        j += d
                    j += 1
            elif sc == "video":
                x = 0.4 + 0.05 * rng.standard_normal(k)
            elif sc == "compile":
                x = np.empty(k); j = 0; on = rng.random() < 0.5
                while j < k:
                    d = int(rng.integers(15, 61)) if on else int(rng.integers(10, 41))
                    x[j:j + d] = 0.95 if on else 0.15
                    j += d; on = not on
            elif sc == "gaming":
                x = 0.75 + 0.1 * rng.standard_normal(k)
                G[i, t:e] = 1.0
            elif sc == "render":                   # sustained CPU export with light GPU use
                x = 0.9 + 0.05 * rng.standard_normal(k)
                G[i, t:e] = 0.5
            L[i, t:e] = np.clip(x, 0.0, 1.0)
            t = e
    return L, G


class FanEnv:
    def __init__(self, n: int, cond: Cond, seed: int = 0):
        self.n, self.c, self.seed = n, cond, seed
        self.rng = np.random.default_rng(seed)
        self.L, self.G = make_load(n, self.rng, cond.scenes)
        self.Ta = self.rng.uniform(cond.ta_lo, cond.ta_hi, n)
        self.g1 = cond.g1 * self.rng.uniform(*cond.g1_jit, n)
        self.reset()

    def reset(self):
        n = self.n
        self.noise_rng = np.random.default_rng(self.seed + 7)
        self.t = 0
        self.Tj = self.Ta + 8.0
        self.Ts = self.Ta + 6.0
        self.rpm = np.zeros(n); self.cmd = np.zeros(n)
        self.f = np.ones(n)
        self.hist = [self.Tj.copy()] * (self.c.sens_delay + 2)
        self.meas = self._measure()
        self.prev_meas = self.meas.copy()
        self.acc = {k: np.zeros(n) for k in ("fan_e", "leak_e", "work", "lost", "hot", "loud", "churn", "dba",
                                             "throttle")}
        self.tmax = self.Tj.copy()
        return self.obs()

    def _measure(self):
        d = self.c.sens_delay
        return self.hist[-1 - d] + self.c.sens_sd * self.noise_rng.standard_normal(self.n)

    def load_avg(self, w):
        a = max(0, self.t - w)
        return self.L[:, a:self.t].mean(1) if self.t > 0 else self.L[:, 0]

    def obs(self) -> dict:
        t = min(self.t, STEPS - 1)
        return {"t": self.t, "Tj": self.meas, "dTj": self.meas - self.prev_meas, "Ts": self.Ts.copy(),
                "load": self.L[:, t], "load30": self.load_avg(15), "load120": self.load_avg(60),
                "rpm": self.rpm.copy(), "f": self.f.copy()}

    def step(self, cmd: np.ndarray):
        c, t = self.c, self.t
        cmd = np.clip(cmd, 0, c.rpm_cap)
        cmd = np.where((cmd > 0) & (cmd < 1500), 1500, cmd)
        churn = np.abs(cmd - self.cmd)
        self.cmd = cmd
        self.rpm = self.rpm + 0.5 * (cmd - self.rpm)
        load = self.L[:, t]
        gpu = self.G[:, t] * (c.gpu_w if c.gpu_w > 0 else 16.0)
        h = DT / SUB
        leak_sum = np.zeros(self.n)
        g_sa = c.g0 + self.g1 * (self.rpm / RPM_MAX) ** 0.8
        for _ in range(SUB):
            p_leak = 4.0 * np.exp(0.03 * (self.Tj - 60.0))
            p_cpu = 40.0 * load * self.f ** 2 + p_leak
            q_js = (self.Tj - self.Ts) / R_JS
            self.Tj = self.Tj + h * (p_cpu - q_js) / C_J
            self.Ts = self.Ts + h * (q_js + gpu - g_sa * (self.Ts - self.Ta)) / C_S
            self.Tj = np.minimum(self.Tj, 110.0)      # hardware shutdown limit; never reached with throttling
            leak_sum += p_leak * h
        # throttling (PROCHOT-like)
        self.f = np.where(self.Tj > T_THROTTLE, np.maximum(self.f - 0.1, 0.4),
                          np.where(self.Tj < T_RECOVER, np.minimum(self.f + 0.05, 1.0), self.f))
        p_fan = 3.0 * (self.rpm / RPM_MAX) ** 3
        dba = np.where(self.rpm > 300, 25 + 30 * np.log10(np.maximum(self.rpm, 300) / 1000), 22.0)
        a = self.acc
        a["fan_e"] += p_fan * DT; a["leak_e"] += leak_sum
        a["work"] += load * DT; a["lost"] += load * (1 - self.f) * DT
        a["hot"] += (self.Tj > 90) * DT; a["throttle"] += (self.f < 1) * DT
        a["loud"] += (dba > 40) * DT; a["churn"] += churn; a["dba"] += dba * DT
        self.tmax = np.maximum(self.tmax, self.Tj)
        self.hist.append(self.Tj.copy()); self.hist = self.hist[-(self.c.sens_delay + 2):]
        self.prev_meas = self.meas
        self.meas = self._measure()
        self.t += 1
        info = {"p_fan": p_fan, "p_leak": leak_sum / DT, "lost": load * (1 - self.f), "Tj": self.Tj, "dba": dba,
                "churn": churn}
        return self.t >= STEPS, info

    def result(self) -> dict:
        a, T = self.acc, STEPS * DT
        return {
            "fan_w": a["fan_e"] / T, "leak_w": a["leak_e"] / T, "cool_w": (a["fan_e"] + a["leak_e"]) / T,
            "lost_pct": 100 * a["lost"] / np.maximum(a["work"], 1e-9),
            "throttle_pct": 100 * a["throttle"] / T, "hot_pct": 100 * a["hot"] / T, "tmax": self.tmax,
            "loud_pct": 100 * a["loud"] / T, "dba": a["dba"] / T,
            "churn_per_min": a["churn"] / (T / 60) / 1000,   # thousand rpm of command change per minute
        }


def run(env: FanEnv, policy) -> dict:
    env.reset()
    if hasattr(policy, "reset"):
        policy.reset(env.n)
    done = False
    while not done:
        done, _ = env.step(policy(env.obs()))
    return env.result()
