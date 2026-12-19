#!/usr/bin/env python3
"""Run the configured training workflow."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_rl import main as run_local
from src.dataset import RoboDojoDataset, load_pi05_dataset
from src.model import configure_pi05, load_pi05_for_lora
from src.preprocessing import Pi05Preprocessor, extend_normalization, fit_pi05_normalization
from src.trainer import torch_run_dir, train_pi05, train_pi05_torch
from src.utils import init_run, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument("--mode")
    args, _ = parser.parse_known_args()
    if args.mode is None and args.config.is_file() and "--help" not in sys.argv and "-h" not in sys.argv:
        args.mode = read_config(args.config).get("mode")
    if args.mode != "pi05":
        run_local(args.config, extra_modes=("pi05",))
        return

    live_parser = argparse.ArgumentParser(parents=[parser])
    live_parser.add_argument("--resume", action="store_true")
    args = live_parser.parse_args()
    try:
        config = read_config(args.config)
        settings = config["pi05"]
        init_run(settings["seed"])
        backend = settings.get("backend", "jax")
        if backend == "torch":
            import torch
            from openpi.shared.normalize import load

            torch.manual_seed(settings["seed"])
            root = torch_run_dir(settings)
            checkpoints = sorted(
                (path for path in root.glob("*") if path.name.isdecimal() and (path / "training.pt").is_file()),
                key=lambda path: int(path.name),
            )
            if bool(checkpoints) != args.resume:
                live_parser.error("Use --resume with an existing PyTorch run, or choose a new run name")
            resume = checkpoints[-1] if args.resume else None
            earlier = settings["torch"].get("continue_from")
            earlier = ROOT / earlier if earlier else None
            if earlier is not None and not (earlier / "training.pt").is_file():
                live_parser.error(f"pi05.torch.continue_from has no checkpoint: {earlier}")
            model = load_pi05_for_lora(
                settings["torch"]["pretrained_checkpoint"], device=settings["torch"]["device"],
                action_horizon=settings["model"]["action_horizon"],
                trainable=settings["torch"].get("trainable", "lora"),
                velocity_encoder=settings.get("velocity_input") == "encoder",
            )
            model_config = model.config
        elif backend == "jax":
            openpi_root = Path(settings["openpi_root"])
            if not (openpi_root / "scripts" / "train.py").is_file():
                live_parser.error("Set pi05.openpi_root to the OpenPI checkout and use its Python environment")
            model_config = configure_pi05(settings["model"])
            resume = earlier = None
        else:
            live_parser.error(f"Unknown Pi 0.5 backend: {backend}")
        dataset = load_pi05_dataset(config, split="train")
        validation_dataset = None
        try:
            stats = (
                load((resume or earlier) / "assets" / "robodojo") if resume or earlier
                else fit_pi05_normalization(settings, dataset.vectors())
            )
            if earlier is not None and not resume and (
                settings.get("velocity_input", False) or settings.get("action_reference", "state") != "state"
            ):
                # The earlier run's state statistics stay; new inputs or targets get statistics from training data.
                stats = extend_normalization(settings, stats, dataset.vectors())
            preprocess = Pi05Preprocessor(
                model_config, stats, settings.get("cameras"), require_all_cameras=isinstance(dataset, RoboDojoDataset)
            )
            if backend == "torch":
                validation_dataset = load_pi05_dataset(config, split="validation")
                checkpoint_dir = train_pi05_torch(
                    settings, model, dataset, preprocess, stats,
                    validation_dataset=validation_dataset, resume_checkpoint=resume, run_config=config,
                    continue_checkpoint=earlier,
                )
            else:
                checkpoint_dir = train_pi05(
                    settings, model_config, dataset, preprocess, stats, openpi_root, resume=args.resume
                )
        finally:
            if isinstance(dataset, RoboDojoDataset):
                dataset.close()
            if isinstance(validation_dataset, RoboDojoDataset):
                validation_dataset.close()
    except (ImportError, KeyError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        live_parser.error(str(error))
    print(checkpoint_dir)


if __name__ == "__main__":
    main()
