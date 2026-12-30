# RoboDojo X5 fine-tuning, and GPT-6.3 Astra finishing the charger task

30 December 2026. Tests ran in the RoboDojo simulator on its dual ARX X5 arms, on one NVIDIA L4.

## 1. Fine-tuning

We started from the RoboDojo team's finished X5 π0.5 model and trained the movement part (430M values) for 5,000 updates of 16 samples.

- **Data mix:** updates 1-2,500 used 40% charger, 20% mugs and 40% other tasks. Updates 2,501-5,000 gave each of the 35 tasks an equal share.
- **Best version:** update 3,500, chosen by error on demos kept out of training.
- **Time:** about 3 h 50 min of training.

| Demos kept out of training | Change in error |
|---|---|
| Charger | -45% |
| Mugs | -11% |
| Other 33 tasks | -30% |

The same demos were used to choose the best version, so these numbers may be slightly optimistic.

## 2. Simulator tests

| Task | Before our training | After our training | After our training + Astra |
|---|---|---|---|
| Plug in charger | 0 of 20 | 0 of 5 | **1 of 1** |
| Hang mugs | 0 of 16 | 0 of 5 | - |
| Insert tubes | 0 of 5 | 0 of 5 | - |
| Press by number | 0 of 5 | 0 of 5 | - |
| Cover blocks | 0 of 5 | 0 of 5 | - |
| Classify objects | 0 of 5 | 1 of 5 | - |
| Play stacking toy | not run | 0 of 5 | - |

Lower error on demos has not become finished tasks: 1 of 35 after training, against 0 of 56 before. The model does pick things up (the charger in 4 of 5, a mug in 5 of 5) and fails at the precise last part. Before our training it picked up the charger in 20 of 20.

## 3. Astra finishes the charger task

π0.5 picks up the charger and passes it to the other hand. GPT-6.3 Astra then takes over: it sees the three camera pictures and names hand positions, which are turned into motor positions. It is not shown the simulator's true object positions.

| Charger scene 0 | |
|---|---|
| Result | Plugged in, by RoboDojo's own rule: inserted, upright, both arms home |
| Astra took over | step 124 |
| Steps used | 382 of 400 |
| Astra calls | 28, high reasoning effort |
| Astra thinking time | 2 min 56 s. The simulator waits meanwhile |
| Whole scene | 4 min 13 s |
| OpenAI cost | about $0.88 |

| 1. π0.5 has passed the charger over | 2. Astra lines up the prongs with the free hand's camera | 3. It stays in after the hand lets go |
|---|---|---|
| ![Handover](astra_charger_scene0/1_handover.jpg) | ![Lining up](astra_charger_scene0/2_lining_up.jpg) | ![Plugged in](astra_charger_scene0/3_plugged_in.jpg) |

π0.5 alone failed this same scene.

## What this does not show yet

- **One scene is not a success rate.** More scenes are needed.
- **It may not need our training.** Astra has not been tried with the original model.
- **Time is tight.** It finished 18 steps before the limit, so a scene that needs a retry could run out.
- **It is slow for a real robot,** which would have to wait about 3 minutes for Astra's answers.

## Files

- `tests.json`: scores of the tests without Astra
- `astra_charger_scene0/results.jsonl`: score of the Astra run
- `astra_charger_scene0/turns.jsonl`: every Astra move, with its reason. `gap` is the true distance between charger and socket origins, recorded for us and never shown to Astra
