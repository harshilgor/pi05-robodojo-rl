# Stage 6 — Failure-Aware RL Curriculum Engine

Diagnose where RoboDojo-adapted π0.5 fails, then spend RL compute on the
**weakest learnable** skills — not uniform task sampling.

## First milestone (now)

1. Run pilot baseline (`stage00_baseline/run_pilot_on_pod.sh pilot`).
2. Log Push-T ground-truth poses each step (`rollout_logger.py`).
3. Label failures with `failure_detector.classify_push_t_failure`.
4. Inspect frequencies + a few videos; recommend one targeted training variation.

```bash
python -m unittest stage06_failure_aware.tests.test_failure_detector -v
python -m unittest stage06_failure_aware.tests.test_weakness_tracker -v
```

Aggregate many episodes with `WeaknessTracker` → milestone table
(attempts / failures / conditional rate), then slice by yaw, target, or seed.

## Later

Layers B (VLM explanations) and C (learned failure predictor) only after
Layer A agrees with manual video review on a held-out sample.
