# Diagnostics, 17-18 December 2026

Model tested: whole action part trained (430 million weights), update 8,000. Nothing was trained in this session.
VM time: about 2.2 hours, roughly $2.30.

![Findings](findings.png)

## Verified

### 1. Success rule
- 0 of 50 real block recordings end with both arms at the start (within 15 cm and 20 degrees). Median end offset: 0.25 m, 80 degrees.
- Across all 10 tasks, 3 of 500 recordings end there (all in task 13).
- The official rule needs it, so perfect imitation would score 0.

### 2. Simulator arm: real commands replayed in Isaac Sim
| | Old arm (episodes 400, 430, 250) | Corrected arm (episodes 415, 445, 120) |
|---|---|---|
| Joint error, mean | 0.022 rad | 0.012 rad |
| Hand position error, mean | 12.5 mm | 9.3 mm |
| Hand position error, largest | 59 mm | 33 mm |
| Hand height error | 7 mm too high | 2 mm too high |
| Reaction delay (real arm: 4.7 frames) | 1.0 frames | 4.8 frames |

The two columns use different recordings. The corrected settings were tuned on 400, 430 and 250, so it was checked on
others. Settings: gains 80/5 (joints 1-3) and 10/1.5 (joints 4-6), gravity on with 93% of the arm's weight supported, 50 N grip.

### 3. Action pipeline
Real actions return unchanged after normalization, padding to 32 values and back: largest error 0.0000004 (400 windows).

### 4. Movement size
"73%" was sum|predicted - current| / sum|true - current| over 12 joints and 50 steps, using the average of 4 predictions.
Averaging shrinks movements. A single prediction, which the robot uses, reaches 85%.

| 300 validation windows, single prediction | Old (1.3M) | New (430M) |
|---|---|---|
| Joint error (holding still: 0.0975) | 0.1170 | 0.1024 |
| Movement size | 74% | 85% |
| Movement in the correct direction (100% is perfect) | 17% | 39% |

- By plan step: 77% (1-10), 84% (11-25), 87% (26-50). The start of each plan is weakest.
- By arm: left 86%, right 85%. By joint 1-6: 74, 92, 96, 92, 79, 73%.
- By true movement, smallest to largest quarter: 153, 93, 81, 76%. Small movements are overshot and large ones undershot.
- By task: 71% (block task, lowest) to 97% (mug).
- Direction matters more than size, so scaling the actions up would not fix it.

### 5. Training
- 8,000 updates x 16 = 128,000 examples, about 25% of one pass over 520,767 windows.
- Error on training recordings (0.095, holding still 0.104) is close to unseen ones (0.102, holding still 0.098). It is underfitted, not overfitted.
- Validation loss fell at every check, 0.0299 to 0.0250, while the learning rate went from 5e-5 to 0.
- Only two checkpoints of this run were kept, so movement size during training cannot be plotted.

### 6. What the model uses (150 validation windows, 3 noise draws, same noise for every version)
| Changed input | Error change |
|---|---|
| Pictures from another moment | +25% (+-6) |
| Pictures from another task | +24% (+-7) |
| Joint positions from another moment | +22% (+-7) |
| All cameras off | +19% (+-5) |
| Instruction from another task | +5% (+-3) |

Picture changes (89 windows): brown table +2% (+-5), dark surroundings 0% (+-2), both 0% (+-5), dimmed light +1% (+-2),
brighter 0% (+-1), shifted camera 0% (+-2), overhead camera off 0% (+-3), both wrist cameras off +23% (+-7).

### 7. Control loop
- Physics 240 Hz, actions 30 Hz. The simulator waits during inference, so observations and actions are not stale. A real robot would not wait.
- Plans are 50 steps. The normal setting runs 25, then re-plans.

### 8. Model in the simulator, corrected arm, 1,200 steps, continuing after a lift
| Steps run per plan | Attempts | Solved | Moved a block over 5 cm | Lifted a block over 7 mm | Tool touched a block |
|---|---|---|---|---|---|
| 10 | 3 | 0 | 1 | 1 | 0 |
| 25 | 10 | 0 | 9 | 7 | 3 |
| 50 (stopped early) | 6 | 0 | 6 | 5 | 1 |

No attempt met the official line-up rule or ended with the arms at the start.
At 25 steps, the blocks were within 8 mm of a straight line in 5 of 10 attempts at the end, but also in 4 of 10 at the start.

![Corrected arm](simulator_corrected_arm.jpg)

## Likely, not proven
- The model treats the block task as picking up, because it barely uses the instruction and most other tasks are pick-and-place.
- Frequent re-planning stalls the robot because only the weak start of each plan is used.
- More training should help, because the model is underfitted and was still improving.

## Not tested
- Replaying an expert with the blocks in their real places. The simulator's tool is also a different shape from the real ruler, so a failed replay would not say much.
- The old model on the corrected arm, masking each wrist camera separately, full videos, and other simulator tasks.
- Friction, block weight and collision shapes were not compared with the real objects.

## Recommended next training run
Continue from update 8,000 for about 20,000 updates (about 16 hours, $18), with these changes:
1. Keep the learning rate up instead of letting it fall to zero early.
2. Include the last 1.6 seconds of each recording.
3. Average the weights during training.
4. Every 2,000 updates, measure movement direction and the wrong-instruction and camera tests. Stop if they do not improve.

Keep every checked version's numbers. Report the official score next to the separate stages.
