# Which inputs would fix the small-movement problem? Cheap screening (18 Dec 2026)

No GPU used. Data: the 300 recordings on this PC, split exactly as in training (seed 42, by task family).
- Training: 240 episodes, 84,917 windows. Validation: 30 episodes, 17,414 windows.
- The 30 test episodes on this PC were not read for any statistic or model.
- **Limitation:** these 300 recordings cover only 6 of the 10 tasks (03, 05, 13, 17, 20, 21), and **not block alignment (35)**.

Scripts: `scripts/screening/` (from the project folder run `prepare_data.py`, then `split.py`, then `dec.py` for the decomposition and `abl2.py` for the ablations). Each model takes about 25 s on a laptop CPU.

## 1. How the target splits up
target = future command − current position = **(future command − previous command)** + **(previous command − current position)**

| Movement size (quartile) | Mean target | Command change | Tracking error | Share of variance: change / error / 2×covariance |
|---|---|---|---|---|
| All | 0.104 rad | 0.087 | 0.025 | 0.86 / 0.04 / 0.10 |
| Smallest 25% | 0.031 | 0.021 | 0.016 | 0.84 / 0.18 / −0.02 |
| 25–50% | 0.061 | 0.047 | 0.022 | 0.84 / 0.11 / 0.06 |
| 50–75% | 0.108 | 0.092 | 0.026 | 0.86 / 0.05 / 0.09 |
| Largest 25% | 0.214 | 0.190 | 0.034 | 0.87 / 0.02 / 0.11 |

Tracking error is **70% of the target in steps 1–5**, 47% in steps 6–10, 32% in 11–20, 22% in 21–35 and 16% in 36–50.
It is largest on the elbow and wrist joints (0.03–0.04 rad) and similar across the 6 tasks (53–63% of steps 1–10).

**Timing and availability:**
- The command leads the measured position by 4–5 frames.
- Stored velocity is in rad/s and matches 30 × the frame-to-frame position change with no delay (correlation 0.995, scale 1.02). The simulator can therefore compute it the same way from joint positions.
- The previous command is strictly causal: inputs use only frame t−1 and earlier. At episode start, use previous command = current position.

## 2. Small-model results (validation, measured in radians)
Every model is the same 3-layer MLP (512 wide), trained 2 epochs, and averaged over 2 seeds (seeds differ by ≤0.005).
8 epochs overfitted, scoring 0.05 lower, so 2 was used for all models. Skill = 1 − error / error of holding still; higher is better.
"Small"/"Large" are the smallest and largest 25% of movements. Reversals: a joint moving >0.2 rad/s starts going the other way.
Stopping: currently fast, little movement ahead. Starting: currently still, a lot of movement ahead.

### Baselines
| Model | Skill vs hold [95% by episode] | vs repeat-command | Small moves | Large moves | Reversals | Stopping | Starting | Cosine | Direction right |
|---|---|---|---|---|---|---|---|---|---|
| baseline: hold | +0.000 [+0.00, +0.00] | -0.188 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0.00 | 0.35 |
| baseline: repeat command | +0.158 [+0.15, +0.17] | +0.000 | +0.32 | +0.11 | +0.14 | +0.27 | +0.04 | 0.45 | 0.00 |
| baseline: const velocity (10 steps) | +0.171 [+0.16, +0.18] | +0.015 | +0.05 | +0.20 | +0.14 | +0.17 | +0.00 | 0.43 | 0.62 |
| baseline: repeat cmd + velocity | +0.234 [+0.22, +0.25] | +0.090 | +0.21 | +0.25 | +0.14 | +0.20 | +0.04 | 0.48 | 0.67 |

### Inputs (targets measured from the current position, shared normalization as now)
| Model | Skill vs hold [95% by episode] | vs repeat-command | Small moves | Large moves | Reversals | Stopping | Starting | Cosine | Direction right |
|---|---|---|---|---|---|---|---|---|---|
| A pos | -0.077 [-0.15, -0.01] | -0.279 | -1.17 | +0.14 | -0.03 | -0.41 | +0.09 | 0.32 | 0.56 |
| B pos+vel | +0.200 [+0.16, +0.24] | +0.049 | -0.47 | +0.36 | +0.18 | -0.00 | +0.16 | 0.55 | 0.71 |
| C pos+track err | +0.211 [+0.17, +0.25] | +0.063 | -0.43 | +0.36 | +0.20 | +0.02 | +0.16 | 0.58 | 0.74 |
| D pos+vel+err | +0.225 [+0.19, +0.26] | +0.079 | -0.38 | +0.37 | +0.20 | +0.05 | +0.17 | 0.58 | 0.74 |
| E pos+history | +0.200 [+0.17, +0.24] | +0.050 | -0.44 | +0.35 | +0.19 | +0.01 | +0.16 | 0.55 | 0.71 |
| F pos+vel+err+torque | +0.222 [+0.19, +0.27] | +0.076 | -0.41 | +0.37 | +0.21 | +0.05 | +0.17 | 0.58 | 0.73 |

### Targets measured from the previous command
| Model | Skill vs hold [95% by episode] | vs repeat-command | Small moves | Large moves | Reversals | Stopping | Starting | Cosine | Direction right |
|---|---|---|---|---|---|---|---|---|---|
| A pos, cmd-relative | +0.045 [-0.01, +0.10] | -0.135 | -0.91 | +0.23 | +0.08 | -0.21 | +0.12 | 0.45 | 0.64 |
| B pos+vel, cmd-relative | +0.229 [+0.20, +0.26] | +0.084 | -0.39 | +0.37 | +0.21 | +0.06 | +0.18 | 0.58 | 0.74 |
| D pos+vel+err, cmd-relative | +0.232 [+0.20, +0.27] | +0.088 | -0.38 | +0.37 | +0.21 | +0.06 | +0.18 | 0.59 | 0.74 |

### Normalization per horizon
| Model | Skill vs hold [95% by episode] | vs repeat-command | Small moves | Large moves | Reversals | Stopping | Starting | Cosine | Direction right |
|---|---|---|---|---|---|---|---|---|---|
| A pos, grouped norm | -0.074 [-0.14, -0.01] | -0.275 | -1.14 | +0.14 | -0.03 | -0.40 | +0.09 | 0.32 | 0.56 |
| A pos, per-step norm | -0.074 [-0.14, -0.01] | -0.276 | -1.15 | +0.15 | -0.03 | -0.40 | +0.09 | 0.32 | 0.56 |
| D pos+vel+err, grouped norm | +0.236 [+0.20, +0.27] | +0.092 | -0.34 | +0.37 | +0.21 | +0.07 | +0.17 | 0.59 | 0.74 |
| D pos+vel+err, per-step norm | +0.236 [+0.20, +0.27] | +0.093 | -0.33 | +0.37 | +0.21 | +0.07 | +0.17 | 0.59 | 0.74 |

### Error by horizon (rad)
| Model | Steps 1–10 | 11–25 | 26–50 |
|---|---|---|---|
| baseline: hold | 0.0435 | 0.0834 | 0.1366 |
| baseline: repeat cmd + velocity | 0.0169 | 0.0576 | 0.1150 |
| A pos | 0.0451 | 0.0908 | 0.1472 |
| B pos+vel | 0.0252 | 0.0618 | 0.1162 |
| D pos+vel+err | 0.0206 | 0.0590 | 0.1146 |
| D pos+vel+err, grouped norm | 0.0178 | 0.0579 | 0.1141 |

### Robustness when the previous command is wrong (skill vs hold)
| Model | Clean | Last command off by 0.01 rad | Off by 0.03 rad | Hidden |
|---|---|---|---|---|
| C pos+track err | +0.211 | +0.139 | -0.230 | – |
| D pos+vel+err | +0.225 | +0.185 | -0.016 | – |
| D + 30% err dropout | +0.227 | +0.212 | +0.123 | +0.194 |
| D pos+vel+err, cmd-relative | +0.232 | +0.210 | +0.084 | – |
| F pos+vel+err+torque | +0.222 | +0.206 | +0.113 | – |

## 3. What this shows
1. **Velocity is the big one.** Position only scores −0.08. Adding velocity brings it to +0.20, which is
   about +0.28, and most of the possible gain. A short history (10 frames) adds nothing beyond velocity (+0.20).
2. **Tracking error / previous command adds a little on top:** +0.025 with velocity (D vs B).
   Alone (C, +0.21) it does about the same as velocity alone. The two mostly carry the same information.
3. **Measuring targets from the previous command** helps a lot when nothing else is added (−0.08 → +0.05).
   With velocity it adds +0.03 (B +0.200 → +0.229), the same as adding the error input,
   **without putting the previous command into the input.**
4. **Per-step or grouped normalization:** no effect with position only, and +0.011 with D. Grouped and per-step are equal.
   Small, cheap and safe. A flow-matching model may gain more than this regression test shows.
5. **Torque adds nothing** here (F ≈ D). Leave it out, as you suggested.
6. **Dropout on the error input (30%) costs nothing** and makes it much more robust.
   Skill at 0.03 rad of error noise goes from −0.016 to +0.123, and the model still scores +0.19 with the input hidden.
   Without dropout, a slightly wrong previous command (as in closed loop) wipes out the gain.
7. **The hard part isn't solved by any input.** On small movements, every model is still much worse than simply repeating
   the last command: best −0.33, against +0.32 for repeat-command.
   Over all windows, the best model (+0.236) only matches the simple rule "repeat the command + continue the velocity" (+0.234).
   The models gain over that rule on large moves (+0.37 vs +0.25), reversals (+0.21 vs +0.14) and starts (+0.17 vs +0.04).
   They lose on pauses, where an averaging model predicts some movement and the operator doesn't move.
   Telling "pause here" from "keep going" needs the cameras and the task, which these small models don't have.

## 4. What this means for π0.5
- **Our π0.5 at 12,000 (skill −0.02 vs hold) loses to the no-camera MLP with velocity (+0.20)
  and to the one-line rule "repeat the command + continue the velocity" (+0.23).**
  Caveat: different validation windows (50 episodes on the VM, 30 here, with 6 of 10 tasks). Also, π0.5's score is from
  one random sample per window, which always scores worse than an average prediction.
  Averaging 8 π0.5 samples is a fair, cheap check.
- Its evaluation should always include the repeat-command and repeat+velocity baselines, not just hold.

## 5. How π0.5 receives the state (checked in our code)
- The state is normalized (1st–99th percentile → −1..1), cut into **256 bins**, and written as numbers in the text prompt.
- **Only the frozen vision-language model reads those numbers.** The trainable action expert sees them only through attention
  to the frozen model's outputs for those tokens. π0.5 has no trainable state projection.
- **Our code refuses a state wider than 32** (`src/preprocessing.py` line 135). This is our own check, not a π0.5 limit.
  - 14 + 12 velocity = 26 fits.
  - 14 + 12 velocity + 12 error = 38 needs that check changed, plus a test that the padding step doesn't cut it.
- Bin size with their own normalization: velocity about 0.005–0.009 rad/s (0.0002 rad per frame), tracking error 0.0003–0.0012 rad.
  Fine enough, if each gets its own normalization range.
- **To verify on the VM before training (5 minutes):**
  - OpenPI pads the state to 32 with zeros, so those zeros are already in the prompt and 12 velocities would replace them with no longer prompt.
  - 38 values is not truncated.
  - The longest prompt (currently 107 of 200 tokens) stays under 200.

## 6. Ranking
| Rank | Change | Gain here (skill) | Small moves | Shortcut risk | Effort | π0.5 test cost |
|---|---|---|---|---|---|---|
| 1 | **Velocity input** | +0.28 vs position only | −1.17 → −0.47 | Low (may just continue motion; watch stops and reversals) | Low: 12 state slots, computed from positions in sim | ≈$1.5 per 1,500 updates |
| 2 | **Targets from previous command** | +0.03 with velocity | −0.47 → −0.39 | Medium: predicting "no change" = repeat command | Medium: refit normalization; server must remember the last command | ≈$1.5 |
| 3 | Tracking error input + 30% dropout | +0.03 with velocity (overlaps with 2) | similar | Medium without dropout, low with it | Low–medium: needs >32 state or dropping something | ≈$1.5 |
| 4 | Grouped horizon normalization | +0.011 | +0.05 | None | Low | add to any run |
| 5 | Short history | 0 beyond velocity | – | – | Medium | skip |
| 6 | Torque | 0 | – | High sim-to-real risk | High | skip |

## 7. Suggested next step (not started)
Same data, seed and 300-window validation set, all from checkpoint 8,000, 1,500 updates each, sequential on the L4.
Evaluation: average of 8 samples plus single sample, against hold, repeat-command and repeat+velocity. Report small/large,
reversals, stops, starts and per task.
- **Control:** unchanged recipe.
- **V:** velocity input + grouped normalization (no change to targets).
- **V+C:** velocity input + grouped normalization + targets from previous command.
About 4.5 GPU hours including evaluation, **≈$5**. Go ahead only if V or V+C beats both the control and the repeat+velocity rule.
