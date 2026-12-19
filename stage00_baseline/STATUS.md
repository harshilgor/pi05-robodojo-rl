# Baseline status (2026-11-05)

## Ready

- RunPod GPU: RTX 6000 Ada
- Conda env `RoboDojo` + Isaac Sim / Isaac Lab imports OK
- Pi_05 OpenPI uv venv present
- Checkpoint present:
  `/workspace/checkpoints_download/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999`
  (`params` + `norm_stats` OK; `train_state` ~31G not needed for eval)
- Local scaffolding:
  - `stage00_baseline/` — freeze config, results table, pod runner
  - `stage06_failure_aware/` — Push-T `failure_detector` + unit tests (9/9 pass)

## Smoke status

**Not green yet.** Two smoke attempts ran; both failed before scoring episodes.

| Attempt | Outcome | Root cause |
|---------|---------|------------|
| 1 | 3/3 FAIL (~30s) | Omniverse EULA not accepted (`OMNI_KIT_ACCEPT_EULA` unset) |
| 2 | 3/3 FAIL | Layout load: `load_object_metadata` → `None` because `Assets/Object/RoboDojo/Rigid/` was empty (T-block / bowls / tubes live there). Exit 137 on some tasks after retries. |

Fixed so far: Material downloaded (~25G), EULA exported, assets on `/workspace`.

**In progress now:** download `Assets/Object/RoboDojo/Rigid/**`, then re-run smoke.

Scientific comparison locked in `BASELINE_CONFIG.yaml`:

`RoboDojo-adapted π0.5  →  RoboDojo-adapted π0.5 + RL`
