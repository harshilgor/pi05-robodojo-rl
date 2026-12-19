"""Evaluate policy predictions and run held-out simulator evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from stage08_evaluation.eval_manager import EvalManager, EvalProtocol

from .dataset import RoboDojoDataset, load_pi05_dataset
from .model import configure_pi05, load_pi05, load_pi05_for_lora, pretrained_policy
from .preprocessing import Pi05Preprocessor
from .trainer import torch_policy_batch, torch_run_dir
from .utils import PROJECT_ROOT, load_torch_checkpoint, print_json, read_config, wandb_run


def spread_indices(size, count):
    """Pick evenly spaced windows, so a limited evaluation covers every recording and not only the first ones."""
    return [index * size // count for index in range(count)]


def prediction_metrics(dataset, predict, *, limit=None):
    """Score action chunks in robot units, ignoring repeated tail padding."""
    count = len(dataset) if limit is None else min(len(dataset), limit)
    if count < 1:
        raise ValueError("Evaluation requires at least one example")
    absolute_error = squared_error = total = 0
    for index in spread_indices(len(dataset), count):
        sample = dataset[index]
        expected = np.asarray(sample["actions"])
        predicted = np.asarray(predict(sample, index))
        if predicted.shape != expected.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Invalid policy prediction at sample {index}")
        error = (predicted - expected)[: sample.get("valid_steps", len(expected))]
        absolute_error += np.abs(error).sum(dtype=np.float64)
        squared_error += np.square(error).sum(dtype=np.float64)
        total += error.size
    return {"chunks": count, "mae": float(absolute_error / total), "rmse": float(np.sqrt(squared_error / total))}


def best_torch_checkpoint(path: Path) -> Path:
    import torch

    root = path.parent if (path / "training.pt").is_file() else path
    steps = [step for step in root.iterdir() if step.name.isdecimal() and (step / "training.pt").is_file()]
    if not steps:
        raise FileNotFoundError(f"No PyTorch checkpoints found in {root}")
    latest = max(steps, key=lambda step: int(step.name))
    state = torch.load(latest / "training.pt", map_location="cpu", weights_only=True)
    validation = state.get("validation") or {}
    if validation.get("best_step") is None:
        raise ValueError(f"No best validation checkpoint recorded in {latest}")
    best = root / str(validation["best_step"])
    if not (best / "training.pt").is_file():
        raise FileNotFoundError(f"Recorded best validation checkpoint is missing: {best}")
    return best


def compare_action_chunks(dataset, predict, *, limit=None, pretrained_only=False):
    """Pool errors across valid timesteps and report the YAM joints and grippers separately."""
    count = len(dataset) if limit is None else min(len(dataset), limit)
    if count < 1:
        raise ValueError("Evaluation requires at least one action window")
    channels = {"joints": [*range(6), *range(7, 13)], "grippers": [6, 13]}
    totals = {
        name: {group: [0.0, 0.0, 0] for group in channels}
        for name in (("pretrained",) if pretrained_only else ("pretrained", "fine_tuned", "hold_current_position"))
    }
    for index in spread_indices(len(dataset), count):
        sample = dataset[index]
        target, pretrained, *others = predict(sample, index)
        target = np.asarray(target, dtype=np.float64)
        position = np.asarray(sample["state"], dtype=np.float64)
        if target.ndim != 2 or target.shape[-1] != 14 or position.shape != (14,):
            raise ValueError("YAM evaluation requires 14-dimensional actions and robot states")
        valid = sample.get("valid_steps", len(target))
        if not 0 < valid <= len(target) or not np.isfinite(target[:valid]).all():
            raise ValueError(f"Invalid targets at evaluation window {index}")
        predictions = {"pretrained": pretrained}
        if not pretrained_only:
            predictions["fine_tuned"] = others[0]
            predictions["hold_current_position"] = np.broadcast_to(position, target.shape)
        for name, prediction in predictions.items():
            prediction = np.asarray(prediction, dtype=np.float64)
            if prediction.shape != target.shape or not np.isfinite(prediction[:valid]).all():
                raise ValueError(f"Invalid {name} prediction at evaluation window {index}")
            error = prediction[:valid] - target[:valid]
            for group, indices in channels.items():
                values = error[:, indices]
                total = totals[name][group]
                total[0] += float(np.abs(values).sum())
                total[1] += float(np.square(values).sum())
                total[2] += values.size
    return {
        "chunks": count,
        "units": {"joints": "radians", "grippers": "opening fraction"},
        "policies": {
            name: {
                group: {"mae": absolute / size, "rmse": float(np.sqrt(squared / size))}
                for group, (absolute, squared, size) in groups.items()
            }
            for name, groups in totals.items()
        },
    }


def evaluate_pi05(config_path, checkpoint=None, dataset_path=None, *, limit=None, split="test"):
    from openpi.shared.normalize import load

    config = read_config(config_path)
    settings = config["pi05"]
    if checkpoint is None:
        if settings.get("backend") != "torch":
            raise ValueError("Specify --checkpoint for JAX evaluation")
        checkpoint = torch_run_dir(settings)
    is_torch = (checkpoint / "training.pt").is_file() or (
        settings.get("backend") == "torch" and not (checkpoint / "params").is_dir()
    )
    if is_torch:
        checkpoint = best_torch_checkpoint(checkpoint)
    stats = load(checkpoint / "assets" / "robodojo")
    dataset = load_pi05_dataset(config, split=split, dataset_path=dataset_path)
    try:
        if is_torch:
            result = _evaluate_torch(settings, checkpoint, dataset, stats, limit)
            return {
                **result, "split": split, "best_checkpoint": str(checkpoint),
                "pretrained_checkpoint": settings["torch"]["pretrained_checkpoint"],
                "inference_seed": settings["seed"],
            }
        return _evaluate_jax(settings, checkpoint, dataset, stats, limit)
    finally:
        if isinstance(dataset, RoboDojoDataset):
            dataset.close()


def _evaluate_torch(settings, checkpoint, dataset, stats, limit):
    import torch

    device = settings["torch"]["device"]
    model = load_pi05_for_lora(
        settings["torch"]["pretrained_checkpoint"], device=device,
        action_horizon=settings["model"]["action_horizon"], trainable=settings["torch"].get("trainable", "lora"),
    )
    load_torch_checkpoint(checkpoint, model)
    model.eval()
    preprocess = Pi05Preprocessor(
        model.config, stats, settings.get("cameras"), require_all_cameras=isinstance(dataset, RoboDojoDataset)
    )
    generator = torch.Generator(device=device)

    @torch.no_grad()
    def predict(sample, index):
        observation, targets = torch_policy_batch([sample], preprocess, device)
        generator.manual_seed(settings["seed"] + index)
        noise = torch.randn(targets.shape, device=device, generator=generator)
        with pretrained_policy(model):
            pretrained = model.sample_actions(device, observation, noise=noise.clone())
        fine_tuned = model.sample_actions(device, observation, noise=noise)
        return tuple(
            preprocess.restore_actions(actions[0].float().cpu().numpy(), sample["state"], sample.get("previous_action"))
            for actions in (targets, pretrained, fine_tuned)
        )

    return compare_action_chunks(dataset, predict, limit=limit)


def _evaluate_jax(settings, checkpoint, dataset, stats, limit):
    import jax
    from openpi.models.model import Observation
    from openpi.shared.nnx_utils import module_jit

    model_config = configure_pi05(settings["model"])
    preprocess = Pi05Preprocessor(
        model_config, stats, settings.get("cameras"), require_all_cameras=isinstance(dataset, RoboDojoDataset)
    )
    model = load_pi05(model_config, checkpoint)
    sample_actions = module_jit(model.sample_actions)
    rng = jax.random.key(settings["seed"])

    def predict(sample, index):
        batch = jax.tree.map(lambda value: np.asarray(value)[None], preprocess(sample))
        actions = sample_actions(jax.random.fold_in(rng, index), Observation.from_dict(batch))
        return preprocess.restore_actions(np.asarray(actions[0]), sample["state"], sample.get("previous_action"))

    return prediction_metrics(dataset, predict, limit=limit)


def log_evaluation(result, config, directory):
    if "policies" not in result:
        return
    split = result["split"]
    metrics = {f"evaluation/{split}/chunks": result["chunks"]}
    for policy, groups in result["policies"].items():
        for group, values in groups.items():
            for metric, value in values.items():
                metrics[f"evaluation/{split}/{policy}/{group}_{metric}"] = value
    with wandb_run(
        config["pi05"], config={**config, "evaluation_checkpoint": result["best_checkpoint"]},
        directory=directory, job_type="evaluation",
    ) as run:
        if run is not None:
            run.log(metrics)


def main() -> None:
    p = argparse.ArgumentParser(description="Run held-out RoboDojo evaluation.")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "stage8")
    p.add_argument("--arm", type=str, default=None, help="A–E")
    p.add_argument("--checkpoint", type=str, default="", help="Checkpoint step or PyTorch run directory")
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--env-backend", type=str, default="mock", choices=["mock", "robodojo"])
    p.add_argument("--policy-kind", type=str, default="auto", choices=["auto", "mock", "gaussian", "openpi"])
    p.add_argument("--compare-only", action="store_true")
    p.add_argument("--placeholder", action="store_true", help="Mark blocked_no_gpu without running")
    p.add_argument("--mode", choices=["stage8", "pi05"], default="stage8")
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train.yaml")
    p.add_argument("--dataset", type=Path, help="Held-out demonstration export for Pi 0.5 evaluation")
    p.add_argument("--max-chunks", type=int, help="Windows to score, spread evenly across the split")
    p.add_argument("--split", choices=["validation", "test"], default="test")
    args = p.parse_args()

    if args.mode == "pi05":
        try:
            result = evaluate_pi05(
                args.config, Path(args.checkpoint) if args.checkpoint else None,
                args.dataset, limit=args.max_chunks, split=args.split,
            )
        except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
            p.error(str(error))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "prediction_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print_json(result)
        log_evaluation(result, read_config(args.config), args.out)
        return

    protocol = EvalProtocol(
        held_out_seeds=list(range(0, args.n_episodes)),
        env_backend=args.env_backend,
    )
    ev = EvalManager(args.out, protocol)

    if args.arm and not args.compare_only:
        if args.placeholder:
            result = ev.evaluate_checkpoint_placeholder(
                args.arm, args.checkpoint, n_episodes=args.n_episodes
            )
        else:
            result = ev.evaluate_checkpoint(
                args.arm,
                args.checkpoint,
                n_episodes=args.n_episodes,
                policy_kind=args.policy_kind,
            )
        print_json(asdict(result))

    table = ev.compare_experiments()
    print_json(table)
