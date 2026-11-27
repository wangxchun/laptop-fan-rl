"""Non-RL fan controllers: the factory fan table and a PID loop."""

from __future__ import annotations

import numpy as np

from sim import RPM_MAX


class FactoryCurve:
    """Typical EC fan table on die temperature, with 3 C hysteresis on the way down."""
    T = np.array([50, 60, 70, 80, 88])
    R = np.array([0, 2000, 2800, 3600, 4400, 5000], dtype=float)

    def reset(self, n):
        self.level = np.zeros(n, int)

    def __call__(self, o):
        up = np.searchsorted(self.T, o["Tj"], side="right")           # level the temperature asks for
        down = np.searchsorted(self.T, o["Tj"] + 3.0, side="right")   # must cool 3 C below a threshold to step down
        self.level = np.where(up > self.level, up, np.where(down < self.level, down, self.level))
        return self.R[self.level]


class PID:
    """Holds the die at a target temperature; fan off below 50 C."""

    def __init__(self, target=80.0, kp=250.0, ki=12.0, kd=300.0):
        self.target, self.kp, self.ki, self.kd = target, kp, ki, kd

    def reset(self, n):
        self.i = np.zeros(n)

    def __call__(self, o):
        e = o["Tj"] - self.target
        self.i = np.clip(self.i + e * 2.0, -200, 400)
        u = 2500 + self.kp * e + self.ki * self.i + self.kd * o["dTj"] / 2.0
        u = np.clip(u, 0, RPM_MAX)
        return np.where(o["Tj"] < 50, 0.0, u)


class Shield:
    """Deployment wrapper: hard over-temperature override and a rate limit on fan commands.
    floor=True adds a second rule: once the die is above t_floor, never run slower than the factory table."""

    def __init__(self, inner, t_hot=90.0, max_step=1500.0, floor=False, t_floor=85.0):
        self.inner, self.t_hot, self.max_step = inner, t_hot, max_step
        self.floor, self.t_floor, self.fac = floor, t_floor, FactoryCurve()

    def reset(self, n):
        if hasattr(self.inner, "reset"):
            self.inner.reset(n)
        self.fac.reset(n)
        self.prev = np.zeros(n)

    def __call__(self, o):
        u = self.inner(o)
        f = self.fac(o)
        u = np.clip(u, self.prev - self.max_step, self.prev + self.max_step)
        if self.floor:
            u = np.where(o["Tj"] >= self.t_floor, np.maximum(u, f), u)
        u = np.where(o["Tj"] > self.t_hot, RPM_MAX, u)
        self.prev = u
        return u
