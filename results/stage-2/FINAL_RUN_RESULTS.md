# Final fine-tuning run: did longer training help? (19 Dec 2026)

## Answer

**Not meaningfully. Supervised fine-tuning has plateaued on this dataset.**

The best checkpoint of the longer run (update 11,000) is statistically the same as model C at 10,000 on overall accuracy:

- **Paired difference, all 300 windows:** +0.004 skill [−0.001, +0.008].
- **Stops and reversals:** small but significant gains, of +0.018 and +0.010 skill.
- **Everything else:** within noise.

## The run
- **Starting point:** model C's averaged weights at update 10,000 (`screen_command_torch/10000`).
- **Settings:** same data order, continuing past the windows already seen. Learning rate 2e-5, with a fresh optimizer after a 200-update warm-up (the start checkpoint had no optimizer state).
- **Validation:** every 1,000 updates. Stopped by request at update 12,270, after validation got worse at 12,000.

| Validation loss | 10,000 (start) | 11,000 | 12,000 |
|---|---|---|---|
| Averaged weights | 0.02395 | **0.02377** (best) | 0.02400 |
| Raw weights | 0.02532 | 0.02436 | 0.02519 |

The 11,000 checkpoint (`final_command_torch/11000`) was evaluated on the same 300 validation windows, with the same noise and 8 samples per window. The test split was not touched.

## Accuracy on the 300 validation windows

Skill relative to holding still (0 = holding still, 1 = perfect):

| | C at 10,000 | Final (11,000) | V+C | Original model | Best rule |
|---|---|---|---|---|---|
| Single sample | +0.064 | +0.071 | +0.051 | −0.049 | — |
| Expected | +0.094 | +0.097 | +0.086 | −0.016 | +0.225 |
| Mean of 4 | +0.219 | +0.219 | +0.212 | +0.121 | — |
| Mean of 8 | +0.255 | +0.257 | +0.253 | +0.162 | — |
| Small moves (expected) | −0.484 | −0.471 | −0.475 | −0.740 | +0.166 |
| Joint MAE, expected (rad) | 0.0884 | 0.0881 | 0.0891 | 0.0991 | 0.0756 |
| Joint MAE, mean of 8 (rad) | 0.0726 | — | 0.0729 | 0.0817 | 0.0756 |
| Hand error after 1.7 s, expected | 83 mm | 82 mm | 83 mm | 85 mm | 82 mm |

"Best rule" is repeating the last command plus velocity.

**Paired differences, final − C at 10,000** (expected error, 95% ranges from resampling whole episodes):

| Category | Difference |
|---|---|
| All | +0.004 [−0.001, +0.008] |
| Small movements | +0.013 [−0.008, +0.035] |
| Large movements | +0.005 [+0.001, +0.010] |
| Precision | +0.013 [−0.009, +0.034] |
| Holding | +0.011 [−0.049, +0.096] |
| Starts | +0.001 [−0.012, +0.016] |
| Stops | **+0.018 [+0.006, +0.032]** |
| Reversals | **+0.010 [+0.001, +0.023]** |
| Block align | −0.003 [−0.017, +0.008] |

**Generalization:**
- Train skill rose from 0.208 to 0.217, while validation rose only from 0.094 to 0.097. The model is starting to fit the training data faster than it improves on new data.
- Sensitivity to an error in the previous command is slightly worse: +2.6% / +12.9% / +25.7% at 0.01 / 0.03 / 0.05 rad, against +2.4% / +12.6% / +25.3% before.

## Conclusions
1. **The supervised phase is finished.** Of everything we tried, only the change of targets to the previous command (model C) made a real difference: +0.110 skill over the original model. Extra training, velocity in the prompt and the velocity encoder all gave nothing measurable.
2. **Final supervised model:** `final_command_torch/11000`, averaged weights. It is equal to C at 10,000 within noise, slightly better on stops and reversals, and has the best validation loss. Both checkpoints are kept.
3. **The weaknesses remaining are the ones supervised copying can't fix.** A single sample is still worse than holding still on small movements, still worse overall than the simple rule, and still dependent on its own previous command. These are closed-loop problems, which is what the RL phase is for.
4. **Recommended inference setting:** mean of 4 samples (0.83 s per 50-step chunk on an L4). Mean of 8 is a little better but takes 1.6 s.

## Cost
- This run: about 2.2 h of L4 time, including the evaluation and reading the results, roughly $2.50.
- Fine-tuning phase total: about $14.

## Files on the VM
- `~/sim/screen/metrics_final.txt` and `.json`
- `eval_final.log`
- `train_final_command.log`
- `C_final.npz`
