#!/usr/bin/env python3
"""Dry-run RL / SFT readiness without a GPU.

  python scripts/train_dry_run.py --config stage04_rl_finetuning/training_config.yaml
  python scripts/train_dry_run.py --mode sft_export_ready --demo-dataset data/lerobot_push_t
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_training.train_manager import TrainConfig, TrainManager


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "stage04_rl_finetuning" / "training_config.yaml",
    )
    p.add_argument("--mode", type=str, default=None, help="Override config mode")
    p.add_argument("--demo-dataset", type=Path, default=None)
    p.add_argument("--max-env-steps", type=int, default=None)
    p.add_argument("--max-episodes", type=int, default=None)
    args = p.parse_args()

    if args.config.exists():
        cfg = TrainConfig.from_yaml(args.config)
    else:
        cfg = TrainConfig()

    if args.mode:
        cfg.mode = args.mode
    if args.demo_dataset:
        cfg.demo_dataset_path = str(args.demo_dataset)
    if args.max_env_steps is not None:
        cfg.max_env_steps = args.max_env_steps
    if args.max_episodes is not None:
        cfg.max_episodes = args.max_episodes

    mgr = TrainManager(cfg)
    result = mgr.train()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
