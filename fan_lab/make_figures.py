"""Regenerate the README figures from results/ and the trained models.

Usage: python fan_lab/make_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from handover_test import Handover
from paths import FIGURES, RESULTS
from policies import FactoryCurve
from rl_ppo import RLPolicy
from run_experiments import TablePolicy, load
from sim import COND, DT, FanEnv

GREY, PINK, RED, NAVY = "#9ca3af", "#f9a8a8", "#b91c1c", "#1f4e79"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
final = json.load(open(RESULTS / "final.json"))
s0 = final["seed0"]


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")


# 1. Stress tests: work lost to throttling
conds = [("hot_room", "hot room\n33-37 °C"), ("dust", "dust\n-30% cooling"), ("gaming", "gaming\n(unseen load)"),
         ("combined", "all\ncombined")]
pols = [("Factory curve", "Factory fan curve", GREY), ("v1 RL", "Pure RL v1", PINK),
        ("v2 RL", "Pure RL v2 (randomised)", RED), ("Shipped", "Shipped: table + safety rules", NAVY)]
fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(len(conds)); w = 0.2
for i, (k, lab, c) in enumerate(pols):
    v = [s0[cn][k]["lost_pct"] for cn, _ in conds]
    bar_labels(ax, ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=c), "{:.2f}" if max(v) < 1 else "{:.1f}")
ax.set_xticks(x, [l for _, l in conds]); ax.set_ylabel("work lost to throttling (%)")
ax.set_title("Stress tests (conditions never seen in training), lower is better"); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIGURES / "stress_throttling.png", facecolor="white"); plt.close(fig)

# 2. Everyday use: shipped vs factory
t = s0["test"]; hab = final["habits"]
metrics = [("Cooling power (W)", t["Factory curve"]["cool_w"], t["Shipped"]["cool_w"], "{:.2f}"),
           ("Time above 40 dBA (%)", t["Factory curve"]["loud_pct"], t["Shipped"]["loud_pct"], "{:.1f}"),
           ("Fan start-ups / hour", hab["Factory curve"]["starts_per_hour"], hab["Shipped"]["starts_per_hour"], "{:.1f}"),
           ("Speed changes (k rpm / min)", t["Factory curve"]["churn_per_min"], t["Shipped"]["churn_per_min"], "{:.2f}")]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.9))
for ax, (name, a, b, fmt) in zip(axs, metrics):
    bar_labels(ax, ax.bar([0, 1], [a, b], color=[GREY, NAVY], width=0.6), fmt)
    ax.set_xticks([0, 1], ["Factory", "Shipped"]); ax.set_title(name, fontsize=9); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
fig.suptitle("Everyday use (test set, 1,000 episodes ≈ 333 h): lower is better", fontsize=10)
fig.tight_layout(); fig.savefig(FIGURES / "everyday_use.png", facecolor="white"); plt.close(fig)

# 3. Training curves (v2, 3 seeds)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for sd, c in zip([0, 1, 2], [NAVY, RED, GREY]):
    h = json.load(open(RESULTS / f"train_v2_seed{sd}.json"))
    for ax, key in zip(axs, ["ret", "lost"]):
        y = np.array([r[key] for r in h]); k = 15
        sm = np.convolve(y, np.ones(k) / k, mode="valid")
        ax.plot(y, color=c, lw=0.6, alpha=0.25); ax.plot(np.arange(k - 1, len(y)), sm, color=c, lw=1.5,
                                                         label=f"seed {sd}" if key == "ret" else None)
axs[0].set_title("Episode return (higher is better)", fontsize=10)
axs[1].set_title("Work lost to throttling, % (lower is better)", fontsize=10)
for ax in axs:
    ax.set_xlabel("PPO iteration (256 episodes each)")
axs[0].legend(frameon=False)
fig.suptitle("PPO training, domain-randomised conditions (v2), 3 seeds; 15-iteration moving average", fontsize=10)
fig.tight_layout(); fig.savefig(FIGURES / "training_curves.png", facecolor="white"); plt.close(fig)

# 4. One episode: what the controllers actually do
v2 = load("v2", 0); table = TablePolicy().fit(RLPolicy(v2), COND["train_v2"])
env = FanEnv(1, COND["test"], seed=3)
trace = {}
for name, p in [("Factory fan curve", FactoryCurve()), ("Shipped", Handover(table))]:
    env.reset(); p.reset(1); done = False; rpm, tj = [], []
    while not done:
        done, _ = env.step(p(env.obs())); rpm.append(env.rpm[0]); tj.append(env.Tj[0])
    trace[name] = (np.array(rpm), np.array(tj))
tm = np.arange(len(rpm)) * DT / 60
fig, axs = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4, 1.4]})
axs[0].plot(tm, env.L[0] * 100, color=GREY, lw=0.8); axs[0].set_ylabel("CPU load (%)")
for name, c in [("Factory fan curve", GREY), ("Shipped", NAVY)]:
    axs[1].plot(tm, trace[name][0], color=c, lw=1.2, label=name); axs[2].plot(tm, trace[name][1], color=c, lw=1.2)
axs[1].set_ylabel("fan speed (rpm)"); axs[1].legend(frameon=False, loc="upper left", ncol=2)
axs[2].set_ylabel("die temp (°C)"); axs[2].set_xlabel("minutes")
axs[0].set_title("One 20-minute test episode: factory curve vs shipped controller")
fig.tight_layout(); fig.savefig(FIGURES / "episode_trace.png", facecolor="white"); plt.close(fig)
print("figures written to", FIGURES)
