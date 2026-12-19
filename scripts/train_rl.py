#!/usr/bin/env python3
"""Run the configured training workflow."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_training.train_manager import TrainConfig, TrainManager

from src.utils import PROJECT_ROOT, print_json


def main(
    default_config: Path = PROJECT_ROOT / "configs" / "train.yaml",
    *,
    default_mode: str | None = None,
    extra_modes: tuple[str, ...] = (),
) -> None:
    p = argparse.ArgumentParser(description="Run a Pi 0.5 project training workflow.")
    p.add_argument(
        "--config",
        type=Path,
        default=default_config,
    )
    p.add_argument(
        "--mode",
        type=str,
        default=default_mode,
        choices=["dry_run", "ppo", "grpo", "sft", "sft_export_ready", "rlinf", *extra_modes],
    )
    p.add_argument("--demo-dataset", type=Path, default=None)
    p.add_argument("--max-env-steps", type=int, default=None)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--env-backend", type=str, default=None, choices=["mock", "robodojo", "isaac"])
    args = p.parse_args()

    if args.config.exists():
        cfg = TrainConfig.from_yaml(args.config)
    else:
        cfg = TrainConfig()

    if args.mode is not None:
        cfg.mode = args.mode
    if args.demo_dataset:
        cfg.demo_dataset_path = str(args.demo_dataset)
    if args.max_env_steps is not None:
        cfg.max_env_steps = args.max_env_steps
    if args.max_episodes is not None:
        cfg.max_episodes = args.max_episodes
    if args.num_workers is not None:
        cfg.num_env_workers = args.num_workers
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = str(args.checkpoint_dir)
    if args.resume is not None:
        cfg.resume_checkpoint = str(args.resume)
    if args.env_backend is not None:
        cfg.env_backend = args.env_backend

    result = TrainManager(cfg).train()
    print_json(result)


if __name__ == "__main__":
    main(ROOT / "stage04_rl_finetuning" / "training_config.yaml", default_mode="ppo")
