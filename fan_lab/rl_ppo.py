"""PPO fan controller. Observation = what the embedded controller can read; action = one of 9 fan speed levels.

Reward per 2-s step (agreed objective: least cooling-related power, no throttling, not louder than today):
    r = -( P_fan + P_leak )                       battery power spent on cooling, W
        - 20  * lost work fraction                throttling
        - 0.5 * max(Tj - 90, 0)                   thermal margin
        - 0.15 * max(dBA - 40, 0)                 loud
        - 0.3 * |change in fan command| / 1000    fan 'pumping' (audible speed changes)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from sim import LEVELS, STEPS, FanEnv

OBS = 9


def featurize(o: dict) -> np.ndarray:
    return np.stack([
        (o["Tj"] - 60) / 20, np.clip(o["dTj"] / 3, -3, 3), (o["Ts"] - 50) / 15,
        o["load"], o["load30"], o["load120"], o["rpm"] / 5000, o["f"],
        np.full_like(o["Tj"], o["t"] / STEPS),
    ], 1).astype(np.float32)


def reward(info: dict) -> np.ndarray:
    return -(info["p_fan"] + info["p_leak"] + 20 * info["lost"] + 0.5 * np.maximum(info["Tj"] - 90, 0)
             + 0.15 * np.maximum(info["dba"] - 40, 0) + 0.3 * info["churn"] / 1000)


class Net(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.pi = nn.Linear(h, len(LEVELS)); self.v = nn.Linear(h, 1)

    def forward(self, x):
        z = self.body(x)
        return self.pi(z), self.v(z).squeeze(-1)


def train(cond, iters=150, n_env=256, seed=0, log_every=10):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    hist = []
    for it in range(iters):
        env = FanEnv(n_env, cond, seed=int(rng.integers(1e9)))
        o = env.reset(); done = False
        X, A, LP, V, R = [], [], [], [], []
        while not done:
            x = torch.from_numpy(featurize(o))
            with torch.no_grad():
                lg, v = net(x)
            d = torch.distributions.Categorical(logits=lg); a = d.sample()
            done, info = env.step(LEVELS[a.numpy()])
            X.append(x); A.append(a); LP.append(d.log_prob(a)); V.append(v)
            R.append(torch.tensor(reward(info) / 5, dtype=torch.float32))
            o = env.obs()
        X, A, LP, V, R = map(torch.stack, (X, A, LP, V, R))
        T = X.shape[0]; adv = torch.zeros_like(R); last = torch.zeros(n_env)
        for t in reversed(range(T)):
            nv = V[t + 1] if t + 1 < T else torch.zeros(n_env)
            delta = R[t] + 0.99 * nv - V[t]
            last = delta + 0.99 * 0.95 * last; adv[t] = last
        ret = adv + V
        Xf, Af, LPf, ADVf, RETf = X.reshape(-1, OBS), A.reshape(-1), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        ADVf = (ADVf - ADVf.mean()) / (ADVf.std() + 1e-8)
        n = Xf.shape[0]
        for _ in range(4):
            perm = torch.randperm(n)
            for s in range(0, n, 8192):
                j = perm[s:s + 8192]
                lg, v = net(Xf[j]); d = torch.distributions.Categorical(logits=lg)
                ratio = torch.exp(d.log_prob(Af[j]) - LPf[j])
                loss = (-torch.min(ratio * ADVf[j], torch.clamp(ratio, 0.8, 1.2) * ADVf[j]).mean()
                        + 0.5 * ((v - RETf[j]) ** 2).mean() - 0.01 * d.entropy().mean())
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        r = env.result()
        hist.append({"ret": float(R.sum(0).mean() * 5), "cool_w": float(r["cool_w"].mean()),
                     "lost": float(r["lost_pct"].mean()), "loud": float(r["loud_pct"].mean())})
        if log_every and (it % log_every == 0 or it == iters - 1):
            print(it, {k: round(v, 2) for k, v in hist[-1].items()}, flush=True)
    return net, hist


class RLPolicy:
    def __init__(self, net):
        self.net = net

    def __call__(self, o):
        with torch.no_grad():
            lg, _ = self.net(torch.from_numpy(featurize(o)))
        return LEVELS[lg.argmax(-1).numpy()]
