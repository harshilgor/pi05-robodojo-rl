# π0.5 fine-tuning on the YAM arm (RoboDojo), on the way to RL

Fine-tuning Physical Intelligence's π0.5 vision-language-action model on 500 real YAM teleoperation recordings (10 tasks), with careful held-out evaluation. The next phase is building physics-realistic simulation environments and RL on top of the fine-tuned model.

## Latest: the X5 arm, and GPT-6.3 Astra finishing the charger task (30 December 2026)

We fine-tuned the RoboDojo team's X5 π0.5 model, then let GPT-6.3 Astra take over for the precise last part of plugging in a charger.

| Charger task in the simulator | Plugged in |
|---|---|
| Before our training | 0 of 20 |
| After our training | 0 of 5 |
| **After our training + Astra** | **1 of 1** |

![The charger plugged into the power strip](results/x5/astra_charger_scene0/3_plugged_in.jpg)

- **Fine-tuning alone:** error on held-out demos fell 45% (charger), 11% (mugs) and 30% (other 33 tasks), but only 1 of 35 simulator attempts succeeded.
- **With Astra:** one scene, 28 calls, about $0.88. One scene is not a success rate, and Astra has not been tried with the original model.

Details, pictures and every Astra move: [`results/x5/RESULTS.md`](results/x5/RESULTS.md).

## Results so far

On the same 300 held-out validation windows (all 10 tasks, fixed noise, 8 samples per window). Skill compares against holding still: 0 means holding still, 1 means perfect.

| Model | Skill (single sample) | Skill (mean of 8) | Joint error, mean of 8 | Hand error at 1.7 s, mean of 8 |
|---|---|---|---|---|
| Original targets (fine-tuned control, 10,000 updates) | −0.016 | +0.162 | 0.082 rad | 70 mm |
| **Final: command-relative targets (11,000 updates)** | **+0.097** | **+0.257** | **0.073 rad** | **68 mm** |
| Best simple rule (repeat last command + velocity) | +0.225 | — | 0.076 rad | 82 mm |

What we learned:

- **Why small movements failed.** The real arm lags its commands by about 0.015–0.024 rad. That lag can't be seen from position alone (R² ≤ 0.18 from position, against up to 0.82 from motor torque).
- **The fix: command-relative targets.** Predicting each action relative to the previous command gave +0.110 skill overall (95% range +0.098 to +0.124), and +0.25 or more on small movements, precision and holding still.
- **What didn't help:** velocity in the prompt, a trainable velocity encoder (π0.5 ignores velocity in both forms) and longer training (+0.004 skill, within noise). Supervised fine-tuning has plateaued.
- **What's still open:** a single sample remains worse than holding still on small movements, and the model compounds errors in its own previous command. These are closed-loop problems, which is the motivation for the RL phase.

Full write-ups are in `results/stage-2/`:

- `REPORT.md`, `WHY_SMALL_MOVES.md` (the diagnosis)
- `INPUT_SCREENING.md`, `SCREENING_RESULTS.md`, `GATED_RESIDUAL_AND_AUDIT.md`
- `ROUND2_RESULTS.md` (C vs C plus the velocity encoder)
- `FINAL_RUN_RESULTS.md`

## Simulator and charger skill (December 2026)

`yam_robodojo/` adds the dual-arm YAM to the RoboDojo simulator, with rewards, scripted demos, recovery practice, a fast policy server, training and a live dashboard. The first skill is plugging a charger into a power strip.

| Round | Trained | Plug-ins by the policy alone |
|---|---|---|
| Fine-tuned model (11,000 updates) | - | 0 of 6 unseen scenes |
| 1 | Rank-16 adapters (1.3% of the movement values) | 0 of 6 unseen, 0 of 8 trained scenes |
| 2 | Adapters, with recoveries and practice | 0 of 2 unseen, 0 of 4 trained scenes |
| 3 | All 430M movement values, 3 scenes | **2 of 9 on its trained scenes**, unseen not tested |

- **Round 3 is not a usable generalist.** Its error on real demos rose on all 10 task types, by up to 4.6 times. It is evidence that the skill can be learned, and new work starts again from the 11,000-update model.
- **Faster training:** storing the frozen image and language output once gives about 6,800 updates of 16 examples per hour on an L4, against about 1,500 updates of 8 with adapters (`expert_fit.py`).
- **Joint readings:** pi0.5 cuts off joint readings outside the range of the real demos, which hid a median 71 mm of hand movement in the final step. `wide_state.py` extends that range. Round 3 changed this and the number of trained values together, so their effects are not separated.
- **These test counts are small.** Treat them as early signs, not success rates.

Run scripts and text results are in `results/charger/`. The dashboard needs `yam_robodojo/vm.local.json` (copy `vm.example.json`). Recordings and model weights are not in this repo.

## Final model setup

- **Model:** π0.5 with the vision-language part frozen. The full action expert is trained in FP32: 430M of 3.35B weights (12.8%).
- **Training:** AdamW at learning rate 2e-5, batch 16, with averaged weights (EMA 0.999).
- **Targets:** each joint is predicted relative to the previous command; grippers are absolute.
- **Config:** `configs/final_command.yaml` (`configs/screen_command.yaml` reproduces model C).
- **Inference:** use the mean of 4 samples, at 0.83 s per 50-step chunk on an NVIDIA L4.

Not in this repo: the dataset (`data/`, about 700 MB of video) and model checkpoints (3.3 GB each). See the model card on Hugging Face (link to be added).

## Layout and reference

The workspace also contains the Push-T rollout, demonstration, training, and held-out evaluation workflows.

| Path | Purpose |
| --- | --- |
| `configs/train.yaml` | Default training settings, seed split, and checkpoint paths |
| `src/dataset.py` | Load demonstrations and build action chunks within each episode |
| `src/preprocessing.py` | Normalize states, images, and actions for OpenPI |
| `src/model.py` | Configure native OpenPI LoRA and restore π0.5 weights |
| `src/trainer.py` | Run the JAX optimization loop and save checkpoints |
| `src/evaluate.py` | Score predicted action chunks and run held-out simulator evaluation |
| `src/utils.py` | Configure logging and seeds and manage checkpoint operations |
| `scripts/` | Command-line entry points |
| `checkpoints/`, `results/` | Training artifacts and evaluation reports |

The existing stage modules and `rl_training/` provide the underlying implementations. Existing script names remain available.

## Local workflow

Run these commands from the project root.

```sh
python -m pip install -r requirements.txt
python scripts/inspect_dataset.py data/rollouts
python scripts/train.py --config configs/train.yaml --mode dry_run --max-env-steps 32 --max-episodes 2
python scripts/evaluate.py --arm A --env-backend mock --policy-kind mock --n-episodes 2
```

`inspect_dataset.py` also accepts a LeRobot export directory. Use `--success-only` when inspecting training rollouts intended for supervised fine-tuning. Reserve seeds 0–9 for held-out evaluation.

## Live Pi 0.5 training

### Real RoboDojo demonstrations

```python
from pathlib import Path
from torch.utils.data import DataLoader
from src.dataset import RoboDojoDataset

dataset = RoboDojoDataset.from_hugging_face(
    Path("data/real-robodojo-teleop-500"), split="train"
)
batch = next(iter(DataLoader(dataset, batch_size=4)))
```

The loader pins a dataset revision and splits whole episodes by task family with an 80/10/10 train, validation, and test split. It downloads metadata first and fetches the Parquet and three RGB video shards on demand. Call `download_robodojo(directory, metadata_only=False)` to prefetch the three RGB streams and frame data for offline use, then instantiate the dataset with the local root and episode metadata.

Each sample has `images["top"]`, `images["left_wrist"]`, and `images["right_wrist"]` as float32 RGB tensors in `[0, 1]` with shape `(3, 224, 224)`. Resizing preserves aspect ratio with black padding. The `state` and `actions` tensors preserve the recorded robot units, with shapes `(14,)` and `(50, 14)`. Each action chunk starts at the observation timestep and stays within its episode. `instruction` is the episode's language instruction.

### OpenPI workflow

Measure the original OpenPI `pi05_base` checkpoint before training. Supply its converted PyTorch weights.

```sh
python -m src.baseline --checkpoint /path/to/pi05_base/model.safetensors
```

The baseline report is written to `results/baseline/report.json`. Offline evaluation uses the held-out YAM test windows and normalization fitted on training episodes. It reports joint and gripper errors and warm CUDA-synchronized model latency per action chunk, excluding camera decoding and preprocessing.

For closed-loop results, pass `--env-factory module:callable` for a matching YAM simulator adapter. The callable receives `seed` and returns a simulator with `reset(seed=...)`, `step(action)`, and `close()`. Observations use the dataset camera names, 14-dimensional state, and language instruction. Each step receives a 14-dimensional absolute action, and terminal or capped steps must supply official `info["success"]`. Rewards may be `None`. By default the runner uses seeds 0–9 and replans after each action.

Verify a converted PyTorch checkpoint and action-expert LoRA in the OpenPI PyTorch environment.

```sh
python -m src.model /path/to/pi05_pytorch/model.safetensors
```

The command loads the full checkpoint at its saved action width and verifies its keys and shapes before attaching LoRA. It keeps all 32 pretrained action channels. YAM uses channels 0-13 in dataset order, and preprocessing pads channels 14-31 with zeros. The action input and output projections train alongside LoRA, as in OpenPI's LoRA configurations. It reports total and trainable parameter counts after moving the model to CUDA. Convert a JAX checkpoint with [OpenPI's conversion script](https://github.com/Physical-Intelligence/openpi/blob/main/examples/convert_jax_model_to_pytorch.py) before running this command.

The local PPO and SFT modes use the Gaussian policy. For π0.5 LoRA, use the OpenPI PyTorch environment on a CUDA host. Set `pi05.torch.pretrained_checkpoint` in `configs/train.yaml` to the converted checkpoint. The PyTorch run uses 16 samples per AdamW update. The first run trained 8,000 updates. The current settings continue from its checkpoint to update 12,000.

`pi05.torch.continue_from` starts a new run from an earlier checkpoint's weights, optimizer and normalization. The earlier checkpoint is not changed. The learning rate warms up over 200 updates to 2e-5, then falls slowly towards 5e-6 instead of zero. `ema_decay` also keeps a running average of the weights, saved as `averaged.pt` and scored separately. `terminal_windows` trains on the last 49 starting points of each recording and leaves their missing actions out of the loss. Remove `continue_from` to train from the original weights.

`pi05.torch.trainable` chooses what is trained. `action_expert`, the current setting, trains all 430 million weights of the part that produces movements and keeps the vision-language part frozen. It used about 18.5 GB of GPU memory. `lora` trains 1.3 million weights, which was too few to fit even 32 fixed samples well. Results are in `results/overnight/results.json`.

```sh
python scripts/train.py --mode pi05
python scripts/train.py --mode pi05 --resume
python scripts/evaluate.py --mode pi05
```

The default LoRA workflow uses the real RoboDojo dataset. It fits separate state and action 1st/99th percentiles on training episodes and stores both under `assets/robodojo/norm_stats.json`. With `pi05.relative_joint_actions: true`, the model predicts each joint as a change from the position at the start of the action chunk, and preprocessing adds that position back. Grippers stay absolute. These statistics are stored as `relative_actions` instead of `actions`, so each checkpoint records which representation it uses and older checkpoints still load. Train the two representations as separate runs. PyTorch checkpoints contain the trained weights, optimizer, scheduler, and random state. Keep the same pretrained checkpoint, data split, and optimization settings when resuming. Evaluation loads the base model, LoRA weights, and training statistics for either the validation or test episodes.

PyTorch validation runs every 1,000 optimizer updates over up to 512 fixed validation windows, with the flow-matching random seed reset each time. The run saves every new best checkpoint and stops after three consecutive validations without improvement. The logs report the best checkpoint at early stopping.

PyTorch evaluation selects the best checkpoint recorded by validation and defaults to the test split. It compares the original pretrained policy (no LoRA, original action projections), the fine-tuned policy, and a baseline that repeats the observed position for the whole action chunk. The two policies receive identical initial inference noise per test window. The report in `results/stage8/prediction_metrics.json` gives separate MAE and RMSE for the 12 joints in radians and the two grippers in opening fraction. Pass `--checkpoint` to evaluate a different run or `--max-chunks` to limit a smoke run.

Training and evaluation log to the W&B project `pi05-robodojo`. Training logs loss, learning rate, gradient norm, peak allocated GPU memory, and samples per second at each optimizer update. Throughput includes loading, preprocessing, and optimization. Validation logs loss separately, and evaluation logs joint and gripper MAE and RMSE for each policy. The default `pi05.wandb.mode: offline` saves local run files under the checkpoint or results directory. Set the mode to `online` for live logging with an authenticated W&B account, or use `WANDB_MODE=disabled` to turn tracking off. Online training resumes use the run ID saved in the checkpoint.

Set `pi05.backend: jax` to use the existing JAX workflow with `pi05.openpi_root` and `pi05.pretrained_params`.

For the older local export workflow, set `pi05.dataset_source: local_export`, point `pi05.dataset` at the JSONL export, and set the camera mapping to the export's camera names. For PyTorch validation, set `pi05.validation_seeds` to episode seeds in that export outside the test seed set. That workflow repeats the final action in short windows. Evaluation skips the repeated targets when calculating MAE and RMSE. Isaac Sim/Lab is required to collect live RoboDojo rollouts and run simulator evaluation.
