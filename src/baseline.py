"""Measure the original π0.5 policy before RoboDojo fine-tuning."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .dataset import RoboDojoDataset, load_pi05_dataset
from .evaluate import compare_action_chunks
from .model import load_pi05_pytorch
from .preprocessing import Pi05Preprocessor, fit_pi05_normalization
from .trainer import torch_policy_batch
from .utils import PROJECT_ROOT, print_json, read_config

BASE_CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_base"


def evaluate_rollouts(make_env, predict, seeds, *, max_steps, actions_per_chunk):
    """Evaluate a simulator adapter exposing YAM observations and Gymnasium-style steps."""
    if not seeds or len(set(seeds)) != len(seeds) or min(max_steps, actions_per_chunk) < 1:
        raise ValueError("Provide unique rollout seeds and positive step limits")
    episodes = []
    for seed in seeds:
        env = make_env(seed=seed)
        try:
            observation, info = env.reset(seed=seed)
            rewards = []
            steps = 0
            calls = 0
            success = bool(info.get("success", False))
            done = success
            while steps < max_steps and not done:
                chunk = np.asarray(predict(observation, seed, calls))
                if chunk.ndim != 2 or chunk.shape[1] != 14 or not len(chunk) or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid policy action chunk for environment seed {seed}")
                calls += 1
                for action in chunk[:min(actions_per_chunk, max_steps - steps)]:
                    observation, reward, terminated, truncated, info = env.step(action)
                    rewards.append(reward)
                    steps += 1
                    if "success" not in info and (terminated or truncated or steps == max_steps):
                        raise ValueError("The simulator must report official success in terminal step info")
                    success = bool(info.get("success", False))
                    done = success or terminated or truncated
                    if done:
                        break
            episodes.append({
                "seed": seed, "task": info.get("task"), "success": success, "length": steps,
                "return": float(sum(rewards)) if rewards and all(value is not None for value in rewards) else None,
            })
        finally:
            env.close()
    successes = sum(episode["success"] for episode in episodes)
    returns = [episode["return"] for episode in episodes if episode["return"] is not None]
    return {
        "episodes": len(episodes), "task_success_rate": successes / len(episodes),
        "failure_rate": (len(episodes) - successes) / len(episodes),
        "average_episode_length_steps": float(np.mean([episode["length"] for episode in episodes])),
        "average_episode_return": float(np.mean(returns)) if returns else None,
        "episodes_with_returns": len(returns), "per_seed": episodes,
    }


def measure_baseline(config, weights, *, limit=None, make_env=None, seeds=(), max_steps=200, actions_per_chunk=1):
    import torch

    settings = config["pi05"]
    device = torch.device(settings["torch"]["device"])
    horizon = settings["model"]["action_horizon"]
    model = load_pi05_pytorch(weights, device=str(device), action_horizon=horizon)
    training = load_pi05_dataset(config, split="train")
    try:
        stats = fit_pi05_normalization(settings, training.vectors())
    finally:
        if isinstance(training, RoboDojoDataset):
            training.close()
    dataset = load_pi05_dataset(config, split="test")
    try:
        preprocess = Pi05Preprocessor(
            model.config, stats, settings.get("cameras"), require_all_cameras=isinstance(dataset, RoboDojoDataset)
        )
        generator = torch.Generator(device=device)
        latencies = []

        @torch.no_grad()
        def predict(sample, seed, *, warmup=False):
            observation, targets = torch_policy_batch([sample], preprocess, device)
            generator.manual_seed(seed)
            noise = torch.randn(targets.shape, device=device, generator=generator)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            prediction = model.sample_actions(device, observation, noise=noise)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if not warmup:
                latencies.append((perf_counter() - started) * 1000)
            return tuple(
                preprocess.restore_actions(tensor[0].float().cpu().numpy(), sample["state"], sample.get("previous_action"))
                for tensor in (targets, prediction)
            )

        if not len(dataset):
            raise ValueError("No held-out RoboDojo action windows")
        predict(dataset[0], settings["seed"], warmup=True)
        offline = compare_action_chunks(
            dataset, lambda sample, index: predict(sample, settings["seed"] + index),
            limit=limit, pretrained_only=True,
        )
        offline["inference_latency_ms"] = {
            "mean": float(np.mean(latencies)), "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)), "samples": len(latencies),
        }

        def rollout_predict(observation, seed, call):
            # The processor expects an action tensor for its shape. These values are unused by inference.
            sample = {**observation, "actions": np.zeros((horizon, 14), dtype=np.float32)}
            return predict(sample, settings["seed"] + seed * 1_000_003 + call, warmup=True)[1]

        rollout = {"status": "blocked", "reason": "No matching YAM simulator adapter supplied"}
        if make_env:
            try:
                rollout = evaluate_rollouts(
                    make_env, rollout_predict, seeds, max_steps=max_steps, actions_per_chunk=actions_per_chunk
                )
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                rollout = {"status": "blocked", "reason": str(error)}
        return {
            "status": "measured" if "episodes" in rollout else "offline_only",
            "reference_checkpoint": BASE_CHECKPOINT, "weights": str(weights), "split": "test",
            "inference_seed": settings["seed"], "offline": offline, "rollouts": rollout,
        }
    finally:
        if isinstance(dataset, RoboDojoDataset):
            dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Converted, original OpenPI pi05_base weights")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "baseline" / "report.json")
    parser.add_argument("--max-chunks", type=int, help="Limit offline inference to a smoke run")
    parser.add_argument("--env-factory", help="YAM simulator adapter as module:callable")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--actions-per-chunk", type=int, default=1)
    args = parser.parse_args()
    config = read_config(args.config)
    weights = args.checkpoint or Path(config["pi05"]["torch"]["pretrained_checkpoint"])
    make_env = None
    try:
        if args.env_factory:
            module, separator, name = args.env_factory.partition(":")
            if not separator or not name:
                raise ValueError("--env-factory must be module:callable")
            make_env = getattr(importlib.import_module(module), name)
        result = measure_baseline(
            config, weights, limit=args.max_chunks, make_env=make_env, seeds=args.seeds,
            max_steps=args.max_episode_steps, actions_per_chunk=args.actions_per_chunk,
        )
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as error:
        result = {"status": "blocked", "reference_checkpoint": BASE_CHECKPOINT, "weights": str(weights),
                  "reason": str(error), "offline": None, "rollouts": {
                      "status": "blocked", "reason": "Baseline policy unavailable" if args.env_factory else
                      "Baseline policy unavailable and no matching YAM simulator adapter supplied",
                  }}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print_json(result)
    return 1 if result["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
