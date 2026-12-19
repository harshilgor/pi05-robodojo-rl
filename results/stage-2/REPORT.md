# Stage 2: updates 8,000 → 12,000 (18 Dec 2026)

## Verdict
**Not a meaningful improvement. Do not continue with the next +8,000 updates as they are.**
The running-average weights at 12,000 are about the same as update 8,000 on held-out validation data.
A few small gains are real, but none of them is large enough to change how the robot behaves.

## Validation loss (512 windows, same seed)
| Update | Normal weights | Running average |
|---|---|---|
| 8,000 (start) | 0.024955 | – |
| 9,000 | 0.025780 | 0.024550 |
| 10,000 | 0.026085 | 0.024480 |
| 11,000 | 0.025298 | 0.024663 |
| 12,000 | 0.025774 | **0.024464 (−2.0%)** |

## Action metrics, validation (300 windows, 50 held-out episodes, identical noise)
Change = 12,000 running average minus 8,000, with a 95% range by episode.
| Metric | 8,000 | 12,000 avg | Change [95% range] | Reading |
|---|---|---|---|---|
| Joint error (rad) | 0.0996 | 0.0993 | −0.0002 [−0.002, +0.001] | no change |
| Skill vs holding still | −0.021 | −0.019 | +0.003 [−0.014, +0.017] | no change; still no better than holding still |
| Projection ("39%" score) | 0.441 | 0.440 | −0.001 [−0.021, +0.016] | no change |
| Cosine similarity | 0.381 | 0.393 | +0.012 [+0.003, +0.020] | small real gain |
| Per-joint direction right | 0.686 | 0.689 | +0.003 [−0.003, +0.008] | no change |
| Movement size | 0.865 | 0.868 | +0.004 [−0.010, +0.017] | no change |
| Hand position error (mm) | 84.1 | 83.3 | −0.7 [−1.7, +0.3] | no clear change |
| Gripper error | 0.0816 | 0.0784 | −0.003 [−0.005, −0.001] | small real gain |
| Gripper skill | 0.459 | 0.480 | +0.021 [+0.006, +0.035] | small real gain |
| Gripper open/close timing | 0.664 | 0.669 | +0.005 [−0.028, +0.035] | no change |

The normal (non-averaged) weights at 12,000 were slightly worse: open/close timing fell 0.664 → 0.621.

Per task, the averaged model's skill barely moved, by −0.03 to +0.06 per task. Block alignment (task 35) went from −0.162 to −0.144, which is still worse than holding still. Small movements are still predicted badly (−0.69), while large movements are fine (+0.16).

## Train vs validation
On 100 training windows, joint error fell 0.0938 → 0.0899 and skill rose 0.100 → 0.138. On validation they stayed flat. The extra updates mostly fitted the training recordings better, without carrying over to new ones.

## Input tests (120 windows, error increase when an input is removed)
| Input change | 8,000 | 12,000 |
|---|---|---|
| Wrong instruction | +6.6% | +7.2% |
| No overhead camera | +4.2% | +3.2% |
| No left wrist | +6.6% | +9.0% |
| No right wrist | +9.8% | +10.8% |
| No wrist cameras | +19.8% | +21.8% |
| All pictures shuffled | +30.4% | +32.6% |
| Joint positions shuffled | +24.9% | +26.7% |
The model still uses its cameras, slightly more than before, and the change is within noise.

## Simulator
Not completed. The policy run froze at step 4 of the first layout at 05:27, and the VM's safety timer switched it off at 06:06. So there's no new task-behaviour evidence.

## Decision against the plan's rule
The rule was to continue only if validation prediction, direction or task behaviour improves without losing generalization.
- Prediction: unchanged.
- Direction: projection and sign unchanged; cosine +0.012.
- Task behaviour: not measured.
- Generalization: the train/validation gap widened slightly.
→ **Stop. More updates of the same recipe are unlikely to help.**

## Cost
About $5 for the night run plus about $0.20 this morning. Original checkpoint 8,000 untouched. New checkpoints at 9,000–12,000 are on the VM in `real_robodojo_teleop_expert_stage2_torch`.
