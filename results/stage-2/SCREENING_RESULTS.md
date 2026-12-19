# Screening results: velocity (V) and velocity + last-command targets (V+C), 18 Dec 2026

All runs start from update 8,000 and train 2,000 updates (to 10,000) with identical data order, seed and schedule.
**Control** = the stage-2 run at 10,000 (same recipe, no changes). Running-average weights for all three.

Evaluation:
- 300 validation windows (30 per task, all 10 tasks incl. block alignment = task 35) from 50 held-out real recordings.
- 8 samples per window with the same noise for every model. Test split untouched.
- Skill = 1 − error / error of holding still (higher is better). Ranges are 95% by episode, paired against the control.
- "Expected" = average error of the 8 single samples (what one robot run sees on average). "Mean traj" = error of the average of the 8 samples.

## Skill vs holding still ("expected")
| Model | All | Small moves | Large | Holding | Precision | Starts | Stops | Reversals | Gripper switch | Block align (35) |
|---|---|---|---|---|---|---|---|---|---|---|
| Update 8,000 | −0.015 | −0.738 | +0.171 | −1.084 | −0.670 | +0.184 | −0.246 | +0.044 | −0.018 | −0.144 |
| Control (10,000) | −0.016 | −0.740 | +0.172 | −1.012 | −0.687 | +0.177 | −0.246 | +0.014 | −0.040 | −0.137 |
| V (velocity in prompt) | −0.027 | −0.735 | +0.141 | −0.978 | −0.687 | +0.138 | −0.234 | −0.018 | −0.029 | −0.134 |
| **V+C (from last command)** | **+0.086** | **−0.475** | **+0.213** | **−0.660** | **−0.439** | +0.160 | **−0.054** | **+0.087** | **+0.100** | **−0.008** |
| V+C, mean of 8 samples | **+0.253** | −0.081 | +0.332 | −0.137 | −0.070 | +0.300 | +0.194 | +0.263 | +0.271 | +0.186 |
| Rule: repeat command | +0.160 | +0.321 | +0.116 | +0.384 | +0.308 | +0.036 | +0.252 | +0.134 | +0.176 | +0.164 |
| Rule: repeat command + keep speed | +0.225 | +0.166 | +0.247 | +0.345 | +0.131 | +0.038 | +0.127 | +0.129 | +0.238 | +0.230 |
Window counts: 300 all, 75 per movement quartile; holding, precision, starts, stops, reversals and gripper switches are
subsets defined in metrics3.py (counts in metrics.json).

## Paired difference in skill vs the control (95% by episode)
| Model | All | Small | Large | Precision | Holding | Starts | Stops | Reversals | Block align |
|---|---|---|---|---|---|---|---|---|---|
| Update 8,000 | +0.002 (−0.011..+0.016) | +0.002 | −0.001 | +0.017 | −0.072 | +0.007 | −0.001 | +0.030 | −0.008 |
| V | −0.010 (−0.025..+0.005) | +0.005 | −0.031 (−0.048..−0.017) | −0.001 | +0.034 | −0.040 (−0.071..−0.010) | +0.011 | −0.032 | +0.002 |
| **V+C** | **+0.103 (+0.083..+0.124)** | **+0.264 (+0.217..+0.315)** | +0.041 (+0.025..+0.059) | **+0.247 (+0.198..+0.307)** | +0.352 (+0.256..+0.448) | −0.017 (−0.052..+0.017) | **+0.191 (+0.140..+0.263)** | +0.073 (+0.051..+0.096) | **+0.128 (+0.102..+0.161)** |

## Physical errors (all 300 windows)
| Model | Joint error (rad) | Direction right | Hand error at step 50 | Gripper error |
|---|---|---|---|---|
| Hold still | 0.0975 | 0.35 | 90 mm | 0.151 |
| Rule: repeat + keep speed | 0.0756 | 0.67 | 82 mm | 0.085 |
| Control, expected / mean of 8 | 0.0991 / 0.0817 | 0.63 / 0.70 | 85 / 70 mm | 0.081 / 0.074 |
| V, expected / mean of 8 | 0.1001 / 0.0821 | 0.62 / 0.69 | 85 / 70 mm | 0.084 / 0.076 |
| **V+C, single / expected / mean of 8** | 0.0925 / **0.0891** / **0.0729** | 0.66 / 0.68 / **0.76** | 85 / 83 / **68 mm** | 0.079 / 0.085 / 0.076 |

## Does π0.5 use velocity? No.
Change in error when the velocity numbers are altered (4 samples, all windows):
| Model | Velocity zeroed | Shuffled between windows | Noisy | Reversed |
|---|---|---|---|---|
| V | −0.2% | +0.5% | +0.4% | +0.8% |
| V+C | −0.3% | +0.3% | +0.3% | +0.5% |
Both models essentially ignore velocity given as numbers in the prompt (read only by the frozen vision-language model).
**So V+C's gain comes from measuring targets from the previous command, not from velocity.**

## V+C when the previous command is wrong (exact: it only shifts the output)
Off by 0.01 / 0.03 / 0.05 rad: error +2.4% / +12.5% / +25.1%. On the real robot the previous command is what we sent,
so this matters only if commands are lost or altered.

## Train vs validation (expected skill)
| Model | Train (100 windows) | Validation | Gap |
|---|---|---|---|
| Update 8,000 | +0.10 | −0.015 | 0.12 |
| Control | +0.11 | −0.016 | 0.13 |
| V | +0.09 | −0.027 | 0.12 |
| V+C | +0.19 | +0.086 | 0.11 |
V+C improves both by about the same amount, so the gain generalises. It isn't memorisation.

## Decision
1. **Keep "targets from the previous command" (C).** It is the first change that clearly improves held-out real data,
   including the hard cases: small movements +0.26, precision +0.25, stops +0.19, block alignment +0.13, reversals +0.07.
2. **Drop velocity in the prompt (V).** π0.5 ignores it, and V alone is no better than the control (slightly worse on large moves and starts).
3. **Averaging the 8 samples helps a lot** (V+C +0.086 → +0.253, above the best simple rule's +0.225).
   It is worth testing at deployment, but an averaged trajectory can be bad when two different motions are both valid.
4. **Still not solved:** with single samples, V+C stays below the rule "repeat command + keep speed" overall
   (+0.086 vs +0.225) and in every category except starts (+0.160 vs +0.038). Averaged over 8 samples, it beats that rule overall,
   on large moves, starts, stops, reversals and gripper switches. The rules still win on small movements, holding,
   precision and block alignment.
5. **Next candidates:**
   - Fine-tuning: C + the trainable velocity encoder (velocity through a trainable path).
   - A longer C run with early stopping.
   - Closed-loop simulator tests of V+C against update 8,000.

Not re-run today: update 12,000 (scored last night on the same windows: skill about −0.02, similar to the control).
Cost of today's GPU work: about $6.20 (10:00–15:09 plus this read-out).
Checkpoints kept on the VM: checkpoints/pi05_robodojo_lora/screen_velocity_torch/{9000,10000},
screen_velocity_command_torch/{9000,10000} (weights + averaged weights, no optimizer).
