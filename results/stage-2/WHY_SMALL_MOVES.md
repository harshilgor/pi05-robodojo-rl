# Why the model gets small movements wrong (18 Dec 2026)

Data: episodes 0–299 of real-robodojo-teleop-500 (all on this PC), 46,429 windows of 50 steps, 12 arm joints.
Script: `scripts/small_motion_analysis.py` (runs on CPU in about a minute).

## 1. Main cause: the model can't see the gap between command and arm position
Each target is "future command minus current measured joint angle". The real arm never quite reaches the
command: after allowing for the 4–5 step lag, it stays 0.015–0.024 rad short on most joints.
That gap is in every target, yet the model gets only joint angles and pictures, not the last command or the joint torque.

| Windows by movement size | Mean target | Part that is just this gap |
|---|---|---|
| Smallest 25% | 0.031 rad | 0.016 rad (about half) |
| 25–50% | 0.061 | 0.022 |
| 50–75% | 0.108 | 0.026 |
| Largest 25% | 0.214 | 0.034 |

Baselines vs holding still (skill, higher is better), by movement quartile from smallest to largest:
| Rule | All | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| Keep sending the previous command | +0.16 | +0.33 | +0.23 | +0.16 | +0.11 |
| Current command, held | +0.19 | +0.35 | +0.26 | +0.19 | +0.15 |
| Our model (update 12,000, validation) | −0.02 | −0.69 | −0.20 | −0.08 | +0.16 |

The gap is mostly load and gravity on the motors. Joint angles explain almost none of it (R² 0.00–0.18
on held-out episodes), while joint torque explains a lot (R² up to 0.82 on 9 of 12 joints).
So the model is asked to predict something it has no way to observe.

## 2. Contributing causes
- **One normalization range for all 50 steps.** Steps 1–10 use only 20–53% of the range, so the
  near-term movements are small numbers in the loss and get little weight. This matches the near-term
  movement size of 0.77 against 0.89 for the far steps.
- **Coarse joint-angle input.** π0.5 turns the state into 256 bins, about 0.006–0.013 rad per bin, which is
  about the same size as the small movements themselves.
- **No motion history.** The model sees one frame, so it can't tell "about to move" from "holding".
  Using the last 10 steps of measured velocity gives +0.24 skill on its own.

## 3. Fixes, most promising first
1. **Give it the missing input.** Add "last command minus current angle", plus joint torque if the
   simulator torque can be matched, as extra state channels with their own normalization (about 0.0004 rad per bin).
   The robot always knows its last command, so this is available at deployment.
   Risk: models that see their own last command can learn to just copy it. Countered by randomly hiding it during
   training (about 30%) and by checking the improvement on movement, not just on holding.
2. **Or make targets relative to the last command** instead of the measured angle. This removes the
   gap from the targets entirely. Same information is needed at deployment, with less copying risk, but the
   normalization has to be refit.
3. **Normalize each step of the 50 separately** (or weight the loss by step), so near-term movements count fully.
4. **Add short motion history** (velocity for the current frame, or a previous frame).
5. Keep π0.5's VLM frozen. None of these needs it changed.

## 4. Cheap test before any long run
From checkpoint 8,000, train 2 × 1,500 updates (fix 1+3 vs an unchanged control) on the same data, seed and
evaluation set. About 2.5 hours of L4, roughly $3. Continue only if small-movement skill clearly improves.
