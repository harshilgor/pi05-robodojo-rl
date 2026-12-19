#!/usr/bin/env python3
"""Collect Push T rollouts (mock offline; robodojo backend on the GPU pod).

Examples
--------
  # Offline (no Isaac / no GPU):
  python scripts/collect_rollouts.py --backend mock --episodes 20 --out data/rollouts

  # On RunPod once EvalEnv is injectable:
  python scripts/collect_rollouts.py --backend robodojo --episodes 50 \\
      --out /workspace/rl_trajectories --checkpoint /workspace/checkpoints_download/...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without install
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_training.policy_adapter import MockPi05Policy, PolicyRolloutAdapter
from rl_training.push_t_env import PushTEnv
from rl_training.rollout_logger import RolloutLogger
from rl_training.rollout_manager import RolloutManager
from rl_training.rollout_metrics import RolloutMetrics
from rl_training.robodojo_adapter import MockRoboDojoBackend, RoboDojoAdapter
from rl_training.scenario_generator import ScenarioGenerator


def build_env(backend_name: str, out_dir: Path, checkpoint: str) -> PushTEnv:
    if backend_name == "mock":
        backend = MockRoboDojoBackend(step_lim=50)
    elif backend_name == "robodojo":
        raise SystemExit(
            "Wire a live EvalEnv instance before using --backend robodojo.\n"
            "  adapter = RoboDojoAdapter(eval_env)\n"
            "See rl_training/README.md."
        )
    else:
        raise SystemExit(f"Unknown backend: {backend_name}")
    adapter = RoboDojoAdapter(backend)
    logger = RolloutLogger(out_dir)
    return PushTEnv(adapter, logger=logger, checkpoint=checkpoint)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mock", "robodojo"], default="mock")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("data/rollouts"))
    p.add_argument("--checkpoint", type=str, default="mock")
    p.add_argument("--base-seed", type=int, default=10_000)
    p.add_argument("--held-out-seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--metrics-out", type=Path, default=None)
    args = p.parse_args()

    held = [int(x) for x in args.held_out_seeds.split(",") if x.strip()]
    env = build_env(args.backend, args.out, args.checkpoint)
    policy = PolicyRolloutAdapter(MockPi05Policy(seed=args.base_seed))
    metrics = RolloutMetrics()
    scenarios = ScenarioGenerator(base_seed=args.base_seed, held_out_seeds=held)
    mgr = RolloutManager([env], scenario_generator=scenarios, metrics=metrics)

    def policy_fn(obs, info):
        if hasattr(policy.backend, "set_context"):
            policy.backend.set_context(info)
        action, _meta = policy.act(obs, deterministic=True)
        return action

    result = mgr.collect(args.episodes, policy_fn)
    env.close()

    summary = {
        "episodes_requested": result.episodes_requested,
        "episodes_saved": result.episodes_saved,
        "elapsed_s": result.elapsed_s,
        "metrics": result.metrics,
        "out": str(args.out),
    }
    print(json.dumps(summary, indent=2))
    metrics_path = args.metrics_out or (args.out / "collection_metrics.json")
    metrics.dump(metrics_path)


if __name__ == "__main__":
    main()
