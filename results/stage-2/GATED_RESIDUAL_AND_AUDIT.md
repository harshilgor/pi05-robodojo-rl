# Gated residual screening, trainable-weight audit, encoder gradient check (18 Dec 2026, CPU only)

## 1. Gated residual (small models, no cameras)
Same split, inputs (position, velocity, tracking error), budget (2 epochs) and 2 seeds as the earlier screening.
The rule is "repeat the previous command + continue the current velocity for 10 steps".
Final = rule + gate × learned correction, with gate = sigmoid(small network) from the same causal inputs
(nothing from the future). Validation: 30 episodes, 17,414 windows. Skill = 1 − error / error of holding still.

| Model | Skill (95% by episode) | Small | Large | Starts | Stops | Reversals | Cosine | Error steps 1–10 (rad) |
|---|---|---|---|---|---|---|---|---|
| Rule only | +0.234 (+0.22..+0.25) | **+0.21** | +0.25 | +0.04 | **+0.20** | +0.14 | 0.48 | 0.0169 |
| Standard MLP | +0.225 (+0.19..+0.26) | −0.38 | +0.37 | +0.17 | +0.05 | +0.21 | 0.59 | 0.0206 |
| Residual on the rule | +0.237 (+0.20..+0.28) | −0.37 | +0.38 | +0.18 | +0.06 | +0.22 | 0.59 | 0.0180 |
| + one gate | +0.244 (+0.21..+0.28) | −0.34 | +0.38 | +0.19 | +0.06 | +0.22 | 0.59 | 0.0177 |
| + a gate per joint | **+0.246** (+0.21..+0.29) | −0.35 | +0.39 | +0.19 | +0.06 | +0.22 | 0.59 | 0.0175 |
| + a gate per step | +0.243 (+0.21..+0.28) | −0.34 | +0.38 | +0.19 | +0.06 | +0.22 | 0.59 | 0.0173 |
Seeds differ by ≤0.003.

**What the gates learned (mean, 10th–90th percentile):**
- One gate: 0.45–0.49 on small movements against 0.62–0.66 on large ones. It trusts the learned correction more when the arm moves a lot.
- Per step: 0.29–0.30 at step 1, rising to 0.35, 0.48, 0.51 and 0.59–0.60 at steps 5, 10, 25 and 50. It relies on the rule near-term and on the correction later.
- Per joint: flat at about 0.5. It learned nothing joint-specific.
- **No collapse:** under 0.1% of gate values are below 0.05, and none are above 0.95.

**Per task (skill):** the learned models beat the rule on tasks 03, 13 and 17 (by +0.05 to +0.14), tie on 21,
and lose on 05 (−0.04) and 20 (−0.07).

**When the previous command is wrong** (each joint off by ±d, which shifts both the input and the rule):
| d | Residual | One gate | Gate per joint | Gate per step |
|---|---|---|---|---|
| 0.01 rad | +0.200 | +0.208 | +0.210 | +0.209 |
| 0.03 rad | −0.007 | +0.011 | +0.018 | +0.014 |
| 0.05 rad | −0.267 | −0.249 | −0.237 | −0.244 |

**Correction to my earlier note:** the residual-with-dropout robustness I reported (+0.20 at 0.03 rad) shifted only
the model's input, not the rule. Shifting both, which is realistic, makes residual targets about as fragile as
the plain model. Measuring from the previous command means an error in that command goes straight into every action.
On the real robot the previous command is exactly what we sent, so this matters only if the controller doesn't receive it.

**Conclusions:**
1. Gating adds +0.007 to +0.009 over the plain residual. That's consistent across seeds but well inside the error range.
2. Gating does **not** fix small movements or stops: −0.34 vs +0.21 for the rule, and +0.06 vs +0.20.
3. For a deterministic regressor a gate adds no expressive power, because the correction network could scale itself.
   Any gain is from easier optimization. For π0.5, which samples actions, a gate could still damp noisy corrections.
   That's untested here.
4. Not covered: gripper timing (these models predict only the 12 arm joints) and block alignment (the 300 recordings on this PC
   have no task 35). Both need the VM evaluation.

## 2. Which π0.5 weights are trained (read from the checkpoint file)
| Part | Weights | Share | Trained? |
|---|---|---|---|
| Vision encoder (SigLIP) | 412,442,352 | 12.30% | frozen |
| Image projector | 2,361,344 | 0.07% | frozen |
| Language model: embeddings | 526,647,296 | 15.70% | frozen |
| Language model: attention | 169,869,312 | 5.07% | frozen |
| Language model: feed-forward | 1,811,939,328 | 54.03% | frozen |
| Language model: norms | 75,776 | 0.00% | frozen |
| **Action expert: attention (q, k, v, o)** | **84,934,656** | 2.53% | trained |
| **Action expert: feed-forward** | **226,492,416** | 6.75% | trained |
| **Action expert: adaptive norms (time conditioning)** | **116,505,600** | 3.47% | trained |
| **Action input/output projections** | **66,592** | 0.00% | trained |
| **Time MLP** | **2,099,200** | 0.06% | trained |
| LoRA matrices | 0 | – | none in use |
| New velocity encoder (prepared, not trained yet) | 297,856 | 0.01% | trained if used |
| **Total / trained** | **3,353,433,872 / 430,098,464** | **12.83%** | |

**This is full fine-tuning of the action expert, not LoRA.**
- The whole vision-language model (2.92B) is frozen.
- Every action-expert weight is trained in FP32, plus the action and time projections.
- This was decided on 17 Dec, after the LoRA-on-attention setup could not change the arm movements enough.

## 3. Velocity encoder gradients (stand-in model, learning rate 2e-5)
| Update | Layer 1 gradient | Layer 2 gradient | Last-layer gradient | Last-layer weight size |
|---|---|---|---|---|
| 0 | 0 | 0 | 4.0e-2 | 0 |
| 1 | 7.5e-5 | 1.4e-4 | 4.0e-2 | 1.0e-2 |
| 5 | 3.8e-4 | 6.9e-4 | 4.0e-2 | 5.1e-2 |
As expected, only the zero-started last layer learns at first. The earlier layers start receiving gradient after one
update, growing steadily. This used a stand-in head, not real π0.5, so a real run should log these for its first 50 updates.
