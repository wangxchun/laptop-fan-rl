# Laptop Fan Control with Reinforcement Learning

**Trading cooling against power, noise and throttling: a learned policy where there is slack, a safe default where there isn't.**

A laptop's embedded controller picks a fan speed every two seconds. Too slow, and the CPU overheats and throttles (the user feels lag). Too fast, and the fan wastes battery and gets loud. This project trains a PPO agent for that decision, stress-tests it on conditions it never saw, finds where it fails, and turns it into a controller small and predictable enough for embedded firmware.

> All results come from a laptop thermal simulator I built (see [Simulator](#simulator)), not from hardware measurements.

## Results at a glance

The shipped controller is **the RL policy distilled into a 240-cell lookup table plus three safety rules**. Compared with a typical factory fan curve, on 1,000 test episodes (about 333 hours of simulated use):

| | Factory fan curve | Pure RL (v2) | **Shipped: table + safety rules** |
|---|---|---|---|
| Cooling power, fan + leakage (W) ↓ | 4.02 | 3.88 (−3.6%) | **3.87 (−3.7%)** |
| Time above 40 dBA ↓ | 10.9% | 2.6% | **6.7%** |
| Fan start-ups per hour ↓ | 7.8 | 3.0 | **3.0** |
| Work lost to throttling, everyday use ↓ | 0% | 0.004% | **0%** |
| Work lost to throttling, sustained gaming (unseen) ↓ | 0.30% | 6.05% | **0.31%** |

Paired difference vs. the factory curve: −0.148 W, 95% bootstrap CI [−0.159, −0.136].

![Everyday use](figures/everyday_use.png)

**The main finding:** pure RL saves power on the test set but **is not safe to ship**. Under sustained heat it never saw in training, it throttles up to 9% of the work, against 0.3% for the factory curve. The fix was a division of labour, not more training: RL controls light and medium use, and under sustained heavy load the fan never runs slower than the factory curve.

Because that rule was tuned on the stress tests, I then validated it on **six new heavy workloads held out from both training and tuning**. Throttling stayed within 0.02 percentage points of the factory curve on every one, while pure RL lost 1.7–12% of the work on five of them ([details](#independent-validation-on-held-out-workloads)).

![Stress tests](figures/stress_throttling.png)

## The problem

**Key physics: a slower fan does not always save power.** Chip leakage power rises exponentially with temperature (roughly doubling every ~23 °C), while fan power grows with the cube of fan speed. Spending a little on the fan can save more in leakage. So the cost to minimise is **fan + leakage**, not fan power alone.

Objective and constraints, fixed before any training:

| Metric | Target | Why |
|---|---|---|
| Cooling power = fan + leakage (W) | minimise | what the battery actually pays |
| Work lost to throttling (%) | no worse than factory | the lag the user feels |
| Peak die temperature, time above 90 °C | lower | lifetime and safety margin |
| Time above 40 dBA (%) | no worse than factory | noise |
| Fan speed changes (k rpm / min) | lower | "fan pumping" is a common complaint |

**Launch rule:** lower cooling power than the factory curve, with throttling, noise and peak temperature no worse, **including in conditions not covered by training**.

## Simulator

[`fan_lab/sim.py`](fan_lab/sim.py) is a vectorised (NumPy) two-node lumped thermal model. Every controller is evaluated on exactly the same workloads, room temperatures and sensor noise.

| Component | Model |
|---|---|
| Thermal | die (time constant ≈ 5 s) + heatsink/chassis (≈ 2 min), 2 s control step |
| Fan cooling | convective conductance ∝ rpm^0.8; passive cooling only when off |
| CPU power | dynamic 40 W × load × freq² + leakage 4 W × e^{0.03 (T − 60)} |
| Fan power | 3 W × (rpm / 5000)³ (fan affinity law) |
| Throttling | above 95 °C the clock drops 10% per step (min 40%); recovers below 92 °C |
| Noise | 25 + 30 log₁₀(rpm / 1000) dBA; ≈ 46 dBA at 5000 rpm |
| Fan dynamics | moves halfway to the command each step; minimum spin speed 1500 rpm |
| Sensor | 0.5 °C noise on die temperature |
| Workloads | random sequences of idle, office (rare spikes), browsing (frequent spikes), video calls (steady 40%), compile bursts (30–120 s at full load) |

Each episode is 20 minutes (600 steps). The test set uses 1,000 episodes on seeds not used in training; each stress test uses 400 episodes.

## Controllers compared

| | Factory fan curve | PID | RL (PPO) | **Shipped** |
|---|---|---|---|---|
| Decides from | die temperature, stepped table, 3 °C hysteresis | hold die at 80 °C | neural net, 9 features | RL distilled into a 240-cell table |
| Anticipates load | no, waits for heat | no | yes, 30 s / 2 min load averages | yes, 30 s load average |
| Safety | top of table | none | none | 3 hard rules |
| Runs on an embedded controller | yes | yes | needs an inference engine | yes |

**RL formulation** ([`fan_lab/rl_ppo.py`](fan_lab/rl_ppo.py)):

- **State (9):** die temperature, its rate of change, heatsink temperature, current / 30 s / 2 min CPU load, current fan speed, clock factor, time. All are readable by the embedded controller or the OS.
- **Action:** one of 9 fan levels (off, 1500–5000 rpm in 500 rpm steps).
- **Reward** per 2 s step, one term per objective:

  ```
  r = −(P_fan + P_leak) − 20·lost_work − 0.5·max(T_die − 90, 0) − 0.15·max(dBA − 40, 0) − 0.3·|Δrpm| / 1000
  ```

- **Training:** PPO, 256 parallel 20-minute episodes per iteration, 300 iterations, γ = 0.99, GAE λ = 0.95; three seeds to check stability.

![Training curves](figures/training_curves.png)

**Why a lookup table:** fan control runs on the embedded controller (EC), which has no room for a neural network. I ran the trained policy in simulation, recorded its chosen fan level in every cell of (die temperature × 30 s load × heatsink temperature), and took the median. Unvisited cells fall back to the factory curve. The table saves as much as the network (3.87 vs 3.88 W), and the firmware team can read and verify every cell.

## What the agent learned

The agent learned to **keep the fan spinning slowly instead of switching it off**. A steady 2,000 rpm costs about 0.19 W but keeps the chip a few degrees cooler under light load, which cuts more leakage than the fan uses. And because fan power is convex in speed, a steady low speed costs less than on/off cycling with the same average.

![Episode trace](figures/episode_trace.png)

| Fan behaviour (test set) | Mean rpm at idle | Short spikes | Sustained load | Time fan is off | Start-ups / hour |
|---|---|---|---|---|---|
| Factory fan curve | 234 | 1,805 | 3,319 | 25% | 7.8 |
| Pure RL (v2) | 2,110 | 2,190 | 2,863 | 0.2% | 3.0 |
| Shipped | 1,993 | 2,113 | 3,362 | 0.2% | 3.0 |

Ablation: forcing the fan off at idle drops the saving from 3.7% to 1.0%, so about two thirds of the saving comes from this habit, and almost all of it is leakage rather than fan power.

**Why PID is a useful counterexample:** "hold the die at 80 °C" sounds reasonable, but a constantly warm chip leaks about 2 W more, so total cooling power is **49% higher**. With the wrong objective, tuning the controller doesn't help.

## Stress tests and how the failure was fixed

| Condition (never seen in training) | What changed | Factory | Pure RL v1 | Pure RL v2 | **Shipped** |
|---|---|---|---|---|---|
| Test set | — | 0 | 0.02 | 0.004 | **0** |
| Hot room | ambient 33–37 °C (train 20–30) | 0.009 | 0.59 | 0.37 | **0.010** |
| Dust | fan cooling −30% | 0.039 | 0.54 | 0.36 | **0.042** |
| Gaming | steady 75% CPU + 15 W GPU heat | 0.30 | 9.02 | 6.05 | **0.31** |
| Degraded sensor | 2 °C noise, 4 s delay | 0 | 0.02 | 0.003 | **0** |
| Worn fan | max 4000 rpm | 0 | 0.03 | 0.004 | **0** |
| All combined | hot + dust + gaming + sensor | 5.54 | 14.73 | 12.31 | **5.57** |

*Work lost to throttling, %. In the combined case even the factory curve throttles 5.5%: that is a physical limit, not a controller problem.*

**Why pure RL failed:** to stay under 40 dBA it ran slower than the factory curve under sustained load (2,863 vs 3,319 rpm). Heavy load in training lasted at most two minutes, before the heatsink was saturated, so that choice was correct in training. When heat builds for many minutes, the heatsink saturates and the CPU throttles.

**Fixes tried, in order:**

1. **Force full speed above 90 °C:** gaming throttling 9% → 0.44%, still worse than factory. By 90 °C the heatsink has already stored too much heat.
2. **Domain randomisation (v2):** ambient 18–36 °C, cooling efficiency 70–100%, an added sustained "render" scene. 9.0% → 6.0%: it helps, but not enough.
3. **Never slower than factory once the die is above 85 °C:** gaming 0.33%, combined 6.2%. Close, but still slightly worse.
4. **Sustained-load handover:** when the 2-minute load average > 60% or heatsink > 60 °C, never slower than factory. Throttling matches the factory curve everywhere, and the everyday saving is unchanged (−3.7%). **This is the shipped version.**

The key was to react to signals of *sustained* heat (load average, heatsink temperature) instead of *current* heat (die temperature). The heatsink's time constant is two minutes, so waiting for the die to get hot is too late.

## Independent validation on held-out workloads

The handover thresholds (60% load, 60 °C heatsink) were chosen by comparing variants on the stress tests above, so those results are no longer a clean test. To check that the rule wasn't overfitted to them, I defined six new heavy workloads **before running anything**, on new random seeds, and evaluated the shipped controllers from all three training seeds once ([`fan_lab/holdout_test.py`](fan_lab/holdout_test.py), 400 episodes each).

| Held-out workload | What it tests | Factory | Pure RL v2 | **Shipped** |
|---|---|---|---|---|
| Long video export | 12–17 min nonstop at 90% CPU (training scenes last ≤ 8 min) | 0 | 2.03 | **0** |
| Hot video call | 20-min call with screen sharing, room 34–38 °C | 0 | 0.64 | **0** |
| Gaming, 20 W GPU | more GPU heat than the 15 W used when tuning | 1.58 | 9.56 | **1.60** |
| GPU-heavy, mid CPU | 50% CPU + 18 W GPU: CPU stays **below** the 60% load trigger | 0 | 4.09 | **0** |
| Compile marathon | 2–4 min full-load bursts, short pauses, for 20 min | 0.021 | 3.08 | **0.021** |
| Gaming, new seeds | the original gaming condition on unseen episodes | 0.295 | 6.18 | **0.301** |

*Work lost to throttling, %, training seed 0. Seeds 1 and 2 give the same picture.*

- **The handover rule generalises.** Across all three seeds, the shipped controller stays within 0.02 percentage points of the factory curve on every workload, with the same peak temperature and cooling power within ±0.3% (−1.1% on the long export).
- **Both triggers are needed.** In the GPU-heavy case the CPU never reaches the 60% load trigger; the heatsink trigger catches it, and throttling stays at zero.
- **Pure RL's failure is systematic,** not specific to one scenario: it loses 1.7–12% of the work on five of six workloads with every seed, and in the hot-call and GPU-heavy cases it can also use up to 19% *more* cooling power, because a slow fan lets the chip run hot and leak.
- **Caveat:** "within 0.02 points" is not "never worse". On gaming with a 20 W GPU the shipped controller throttles 1.60% against 1.58%, a difference whose 95% CI excludes zero. It is far below anything a user would notice, but it is reported as measured.

## Shipped configuration

1. **Lookup table:** $\color{RoyalBlue}\text{die temperature}$ (8 bins) × $\color{RoyalBlue}\text{30 s load}$ (5 bins) × $\color{RoyalBlue}\text{heatsink temperature}$ (6 bins) = 240 cells, distilled from v2 RL. 39% of cells are visited in training; the rest use factory values.
2. **Rule 1:** die above 90 °C → full speed.
3. **Rule 2:** fan command changes by at most 1,500 rpm per 2 s step, to avoid audible pumping.
4. **Rule 3:** 2-minute load > 60% or heatsink > 60 °C → never slower than the factory curve.

**Product trade-off left to the product team:** the shipped controller keeps the fan at about 2,000 rpm (≈ 34 dBA) at idle. If a product line requires a silent idle, one extra rule does it, at the cost of the saving dropping from 3.7% to 1.0%. Both variants are evaluated in [`fan_lab/idle_silent.py`](fan_lab/idle_silent.py).

## Limitations

- **Not calibrated on hardware.** The thermal model has two nodes and parameters chosen within plausible ranges. The leakage-vs-temperature curve matters most, since two thirds of the saving depends on it. The ranking of controllers is more trustworthy than the absolute watts and degrees.
- **The absolute saving is small.** 0.15 W is about 1–2% more battery life under light use. Halving the loud time and cutting start-ups by 60% may matter more to users.
- **Noise varies across seeds.** Energy savings are consistent across three seeds (−3.7%, −4.8%, −4.2%), but one seed is louder than factory (14.3% vs 10.8% above 40 dBA). Seed selection belongs on a validation set, with the test set used once.
- **The handover thresholds were chosen on the stress tests.** I checked them on six held-out heavy workloads (above), but those are still simulated; hardware validation should use real heavy workloads.
- **Not modelled:** total sensor failure, chassis skin temperature, separate GPU fan control, AC vs. battery power modes, fan tone.

## Repository layout

```
fan_lab/
  sim.py               thermal simulator, workloads, stress-test conditions
  policies.py          factory fan curve, PID, safety wrapper
  rl_ppo.py            PPO agent, features, reward
  train_main.py        train one agent (v1 or v2, any seed)
  run_experiments.py   all controllers x all conditions; lookup-table distillation
  handover_test.py     ablation of the sustained-load handover rule
  holdout_test.py      independent validation on held-out heavy workloads
  idle_silent.py       "silent at idle" product variant
  final_eval.py        final comparison, 3 seeds
  make_figures.py      regenerates figures/
models/                trained PPO weights (v1 seed 0, v2 seeds 0-2)
results/               evaluation outputs (JSON/CSV) and training histories
figures/               charts used in this README
```

## Reproduce

```bash
pip install -r requirements.txt

# optional: retrain on CPU; trained weights are already in models/
python fan_lab/train_main.py 0 v1
python fan_lab/train_main.py 0 v2     # also seeds 1 and 2

python fan_lab/run_experiments.py --seed 0   # full comparison, all stress tests
python fan_lab/handover_test.py 0            # handover ablation
python fan_lab/holdout_test.py               # held-out heavy workloads, 3 seeds
python fan_lab/idle_silent.py                # silent-idle variant
python fan_lab/final_eval.py                 # final table, 3 seeds
python fan_lab/make_figures.py               # charts
```

Evaluation is deterministic given the saved models and seeds.
