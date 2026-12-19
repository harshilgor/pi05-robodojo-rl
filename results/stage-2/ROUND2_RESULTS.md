# Round 2: is the velocity encoder worth it? (18 Dec 2026)

## Answer

**No. Keep the simpler model C: targets measured from the previous command, and no velocity input at all.**

- **C+E is the same model as C.** The paired difference on all 300 windows is +0.000 [+0.000, +0.001].
- **Velocity doesn't matter here.** Zeroing, shuffling, adding noise to or reversing the velocity changes C+E's error by at most 0.1%. The encoder learned a small, almost constant offset, not motion information.
- **C matches V+C (round 1) with fewer inputs.** V+C minus C is −0.007 [−0.020, +0.005] overall. On large movements and on motion starts, C is significantly better: V+C − C is −0.024 and −0.039 respectively.
- **The whole gain over the original model comes from the target change**, i.e. predicting from the previous command. Velocity in the prompt (V) was neutral to slightly harmful in round 1, and the encoder added nothing.

## Setup
- Every run continues from update 8,000 for 2,000 updates, with the same data, seed, learning-rate schedule and averaged weights.
- **C:** `configs/screen_command.yaml`.
- **C+E:** `configs/screen_command_encoder.yaml`. Same as C, plus a trainable 12→128→256→1024 velocity encoder (297,856 weights). Its last layer starts at zero, and its output is added to every action token.
- **Evaluation:** the same 300 validation windows (all 10 tasks, 30 each), with the same noise and 8 samples per window. Results from earlier runs were reused, not recomputed.
- The test split was not touched.

## Skill vs holding still (higher is better; 0 = hold, 1 = perfect)

Expected error of a single sample:

| Model | All | Small moves | Large moves | Holding | Precision | Starts | Stops | Reversals | Gripper | Block align |
|---|---|---|---|---|---|---|---|---|---|---|
| Control (original targets) | −0.016 | −0.740 | +0.172 | −1.012 | −0.687 | +0.177 | −0.246 | +0.014 | −0.040 | −0.137 |
| V (velocity in prompt) | −0.027 | −0.735 | +0.141 | −0.978 | −0.687 | +0.138 | −0.234 | −0.018 | −0.029 | −0.134 |
| V+C | +0.086 | −0.475 | +0.213 | −0.660 | −0.439 | +0.160 | −0.054 | +0.087 | +0.100 | −0.008 |
| **C** | **+0.094** | −0.484 | +0.237 | ≈ C+E | ≈ C+E | ≈ C+E | ≈ C+E | ≈ C+E | ≈ C+E | ≈ C+E |
| C+E | +0.094 | −0.484 | +0.238 | −0.697 | −0.443 | +0.199 | −0.062 | +0.102 | +0.090 | −0.015 |
| Rule: repeat last command | +0.160 | | | | | | | | | |
| Rule: repeat + velocity | +0.225 | +0.166 | +0.247 | +0.345 | +0.131 | +0.038 | +0.127 | +0.129 | +0.238 | +0.230 |

(C's per-category numbers match C+E's to within 0.001. See the paired test below.)

## Paired differences, 95% intervals by resampling whole episodes

Versus the control:

| Category | C+E − control | (C is the same) |
|---|---|---|
| All | +0.110 [+0.098, +0.124] | |
| Small movements | +0.255 [+0.228, +0.286] | |
| Large movements | +0.066 [+0.055, +0.079] | |
| Precision | +0.243 [+0.216, +0.277] | |
| Holding | +0.315 [+0.251, +0.406] | |
| Starts | +0.021 [+0.012, +0.033] | |
| Stops | +0.183 [+0.161, +0.210] | |
| Reversals | +0.088 [+0.071, +0.108] | |
| Block align | +0.121 [+0.105, +0.142] | |

Versus C:

| Category | C+E − C | V+C − C |
|---|---|---|
| All | +0.000 [+0.000, +0.001] | −0.007 [−0.020, +0.005] |
| Small movements | −0.000 | +0.009 [−0.024, +0.041] |
| Large movements | +0.001 | **−0.024 [−0.037, −0.012]** |
| Precision | −0.000 | +0.003 [−0.033, +0.041] |
| Starts | +0.000 | **−0.039 [−0.072, −0.009]** |
| Block align | −0.000 | +0.007 [−0.008, +0.018] |

## Averaging samples (C)

| | Single | Expected | Mean of 2 | Mean of 4 | Mean of 8 |
|---|---|---|---|---|---|
| Skill, all | +0.064 | +0.094 | +0.159 | +0.219 | +0.255 |
| Skill, small movements | −0.429 | −0.484 | −0.254 | −0.161 | −0.104 |
| Joint error (MAE rad) | 0.0912 | 0.0884 | 0.0820 | 0.0761 | **0.0726** |
| RMSE rad | 0.1831 | 0.1750 | 0.1626 | 0.1525 | **0.1452** |
| Hand error at step 50 | 83 mm | 83 mm | 75 mm | 70 mm | **68 mm** |

- **Best simple rule** (repeat + velocity): MAE 0.0756, RMSE 0.1677, hand error 82 mm. C's mean of 8 now beats it on every one of these.
- **Small movements and holding still:** the rule is still far better. A single sample remains worse than holding still on small movements.
- **Caution on averaging:** averaging always lowers this error measure, by Jensen's inequality. But when two different motions are both valid, the average of them may be neither, so it can be a bad thing to execute. This has to be checked in closed loop.

## Latency on the L4 (one 50-step chunk = 1.67 s of robot motion at 30 Hz)

| Samples | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Seconds per chunk | 0.46 | 0.58 | 0.83 | 1.60 |

Mean of 4 gets most of the benefit of averaging at half the cost of 8.

## Velocity ablations

| Model | Zeroed | Shuffled | Noisy | Reversed |
|---|---|---|---|---|
| C+E (encoder) | 0.0% | 0.0% | −0.0% | +0.1% |
| V+C (prompt) | −0.3% | +0.3% | +0.3% | +0.5% |
| V (prompt) | −0.2% | +0.5% | +0.4% | +0.8% |

Change in error, per cent. All are below 1%, so π0.5 does not use velocity in either form.

## Encoder diagnostics (C+E, forward pass 2,000)

- **Last-layer weights:** grew from 0 to 0.56.
- **Gradient norms:** 3.5e-5 (layer 0), 1.1e-4 (layer 2), 1.4e-3 (last layer).
- **Added vector:** about 0.23% of the action-token size, so it barely touches the tokens.
- **Interpretation:** the gradients mostly reach the last layer, and the learned output hardly depends on the velocity. Velocity carries no information the model can use that isn't already in the previous command.

## Robustness to the previous command (computed analytically)

Error increase when the previous command is off by 0.01 / 0.03 / 0.05 rad:

| Model | 0.01 rad | 0.03 rad | 0.05 rad |
|---|---|---|---|
| C | +2.4% | +12.6% | +25.3% |
| C+E | +2.4% | +12.6% | +25.3% |
| V+C | +2.4% | +12.5% | +25.1% |

This is the main risk of C. At deployment the model builds on its own previous command, not the expert's, so offline gains may overstate real gains. Closed-loop testing is required before claiming anything about the physical robot.

## Train vs validation skill

| Model | Train | Validation |
|---|---|---|
| C | 0.208 | 0.094 |
| C+E | 0.208 | 0.094 |
| V+C | 0.192 | 0.086 |
| Control | 0.11 | −0.016 |

The train–validation gap is similar for all of them, about 0.11–0.13.

## Recommended final configuration
- **Model:** C, i.e. `configs/screen_command.yaml`. Command-relative targets, no velocity in the prompt, no encoder.
- **Training:** full action-expert fine-tuning in FP32, 430M trainable weights; frozen VLM with cached prefix; learning rate 2e-5; batch 16; averaged weights.
- **Starting point:** continue from `screen_command_torch/10000` (already 2,000 updates on these targets).
- **At inference:** mean of 4 samples (0.83 s per chunk), and test mean of 8 as well.

## Proposed longer run (not started; waiting for your approval)
- **Length:** up to 20,000 more updates (reaching about 30,000), which covers about 90% of the training windows once.
- **Checks:** validation every 1,000 updates.
- **Early stopping:** stop if the averaged-weights validation loss fails to improve by more than 0.5% for 3 checks in a row.
- **Checkpoints:** keep only the best 2. Disk is tight, with 8.8 GB free.
- **At the end:** run the same 300-window evaluation on the best checkpoint, and keep the test split for one final number.
- **Duration and cost:** about 2.7 s per update, so 20,000 updates is about 15 h ≈ $16 at the maximum. If early stopping triggers at about 6,000–10,000 updates, it's about 5–8 h ≈ $5–9.

## Cost
- Round 2: about 4.5 h of L4 ≈ $5.
- Today's total: about $11.

## Files on the VM
`~/sim/screen/`: `metrics2.txt`, `metrics2.json`, `metrics2_refC.txt`/`.json` (paired against C), `eval2.log`, `C_10000.npz`, `CE_10000.npz`, and the training logs.
