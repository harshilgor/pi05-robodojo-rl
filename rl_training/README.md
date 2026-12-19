# RL training stack (offline-complete, GPU-ready)

Build and verify on CPU. Run collection / RLinf / OpenPI only when the RunPod GPU is back.

## Pipeline

```text
collect_rollouts → trajectory HDF5/JSON → filter → LeRobot export → SFT / RLinf
                         ↘ failure analysis (stage06)
```

| Module | Role |
|--------|------|
| `rollout_logger.py` | Atomic HDF5 + JSON episodes |
| `async_writer.py` | Bounded background disk writer |
| `robodojo_adapter.py` | EvalEnv façade (+ mock backend) |
| `push_t_rewards.py` | Dense training reward |
| `push_t_env.py` | Gymnasium `reset` / `step` |
| `policy_adapter.py` | π0.5 ↔ RoboDojo actions (+ mock policy) |
| `scenario_generator.py` | Train seeds (held-out blocked) |
| `rollout_manager.py` | Multi-env collection |
| `trajectory_filter.py` | Success / length / seed curation |
| `lerobot_export.py` | LeRobot-ready dataset + q01/q99 stats |
| `demonstration_dataset.py` | In-memory SFT batches |
| `rlinf_env.py` | Vector env for RLinf-style loops |
| `train_manager.py` | Dry-run / SFT-ready / RLinf notes |

Stage02–04 and stage08 thin-wrap these modules so older paths keep working.

## Offline commands (no GPU)

```bash
pip install h5py pillow numpy pyyaml

# Full plumbing check
python scripts/run_offline_pipeline.py --episodes 12

# Or step by step
python scripts/collect_rollouts.py --backend mock --episodes 20 --out data/rollouts
python scripts/export_lerobot.py --traj-root data/rollouts --out data/lerobot_push_t --include-failures
python scripts/train_dry_run.py --mode dry_run --max-env-steps 64 --max-episodes 4
python scripts/train_dry_run.py --mode sft_export_ready --demo-dataset data/lerobot_push_t

python -m unittest rl_training.tests.test_push_t rl_training.tests.test_offline_pipeline -v
```

## When the GPU returns (RTX 6000 Ada 48GB)

1. Keep Isaac Sim alive between episodes; save to a **persistent** volume (`/workspace/rl_trajectories`).
2. Replace mock backend: `RoboDojoAdapter(eval_env)`.
3. Replace `MockPi05Policy` with the XPolicyLab π0.5 client (same `act()` contract).
4. Collect → export **success-only** (drop `--include-failures`).
5. SFT via OpenPI/LeRobot on `data/lerobot_push_t`, or online RL via RLinf pointed at `RLinfPushTEnv`.
6. Score arms A–E only through `stage08_evaluation.eval_manager` + official EvalEnv.

Held-out seeds `0–9` stay out of training. Dense rewards never enter Stage 8 scores.
