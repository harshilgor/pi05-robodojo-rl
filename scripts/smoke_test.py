#!/usr/bin/env python3
"""Check that the real π0.5 checkpoint trains on this GPU, and measure memory and speed.

Runs a few optimizer updates per microbatch size on real training windows. It never writes to the
training run directory and does not produce a usable policy.
"""

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.dataset import RoboDojoDataset, load_pi05_dataset
from src.model import count_parameters, load_pi05_for_lora
from src.preprocessing import Pi05Preprocessor, fit_pi05_normalization
from src.trainer import torch_policy_batch
from src.utils import init_run, load_torch_checkpoint, print_json, read_config, save_torch_checkpoint


def measure_batch(model, optimizer, samples, preprocess, device, *, batch_size, updates, max_norm):
    """Time updates at one microbatch size, without gradient accumulation. Update 0 is a warmup."""
    import torch

    cuda = device.type == "cuda"
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    losses, norms, seconds = [], [], []
    for update in range(updates + 1):
        start = update * batch_size
        batch = [samples[(start + offset) % len(samples)] for offset in range(batch_size)]
        observation, actions = torch_policy_batch(batch, preprocess, device)
        if actions.shape[1:] != (model.config.action_horizon, model.config.action_dim):
            raise ValueError(f"Unexpected action batch shape {tuple(actions.shape)}")
        if cuda:
            torch.cuda.synchronize(device)
        started = perf_counter()
        loss = model(observation, actions).float().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize(device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at batch size {batch_size}")
        if update:
            seconds.append(perf_counter() - started)
        losses.append(loss.item())
        norms.append(norm.item())
    result = {
        "batch_size": batch_size, "status": "ok", "losses": losses, "gradient_norms": norms,
        "seconds_per_microbatch": float(np.mean(seconds)),
        "samples_per_second": batch_size / float(np.mean(seconds)),
    }
    if cuda:
        result["peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        result["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1e9
    return result


def check_save_and_reload(model, optimizer, stats):
    import torch

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    trained = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}
    with tempfile.TemporaryDirectory() as directory:
        save_torch_checkpoint(Path(directory), 1, model, optimizer, scheduler, stats)
        size = (Path(directory) / "1" / "training.pt").stat().st_size
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.zero_()
        load_torch_checkpoint(Path(directory) / "1", model)
    restored = all(
        torch.equal(trained[name], value.detach().cpu())
        for name, value in model.named_parameters() if value.requires_grad
    )
    return {"restored": restored, "size_mb": size / 1e6}


def run_smoke_test(config, *, weights, device, batch_sizes, updates, report):
    """Fill report in place, so an unexpected error still leaves the finished measurements."""
    import torch

    settings = config["pi05"]
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA device")
    init_run(settings["seed"])
    torch.manual_seed(settings["seed"])

    dataset = load_pi05_dataset(config, split="train")
    try:
        stats = fit_pi05_normalization(settings, dataset.vectors())
        picks = np.random.default_rng(settings["seed"]).choice(
            len(dataset), size=2 * max(batch_sizes), replace=False
        )
        started = perf_counter()
        samples = [dataset[int(index)] for index in picks]
        report["data_seconds_per_sample"] = (perf_counter() - started) / len(samples)
        real_robot_data = isinstance(dataset, RoboDojoDataset)
    finally:
        if isinstance(dataset, RoboDojoDataset):
            dataset.close()

    started = perf_counter()
    model = load_pi05_for_lora(
        weights, device=str(device), action_horizon=settings["model"]["action_horizon"],
        trainable=settings["torch"].get("trainable", "lora"),
    )
    counts = count_parameters(model)
    report["model"] = {
        "load_seconds": perf_counter() - started, "action_dim": model.config.action_dim,
        "total_parameters": counts.total, "trainable_parameters": counts.trainable,
        "trainable_dtypes": sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}),
    }
    if device.type == "cuda":
        report["model"]["allocated_gb"] = torch.cuda.memory_allocated(device) / 1e9
        report["gpu"] = {
            "name": torch.cuda.get_device_name(device),
            "total_gb": torch.cuda.get_device_properties(device).total_memory / 1e9,
        }

    preprocess = Pi05Preprocessor(
        model.config, stats, settings.get("cameras"), require_all_cameras=real_robot_data
    )
    before = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=settings["torch"]["learning_rate"], weight_decay=settings["torch"]["weight_decay"],
    )
    model.train()
    for batch_size in batch_sizes:
        try:
            result = measure_batch(
                model, optimizer, samples, preprocess, device, batch_size=batch_size, updates=updates,
                max_norm=settings["torch"]["max_grad_norm"],
            )
        except torch.OutOfMemoryError:
            result = {"batch_size": batch_size, "status": "out_of_memory"}
        report["batches"].append(result)
        print_json(result)
        if result["status"] != "ok":
            # Larger microbatches need more memory still.
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            break

    passed = [item for item in report["batches"] if item["status"] == "ok"]
    if not passed:
        report["status"] = "failed"
        report["reason"] = "Out of GPU memory at the smallest microbatch size"
        return report
    changed = [
        name for name, value in model.named_parameters()
        if value.requires_grad and not torch.equal(before[name], value.detach().cpu())
    ]
    report["checks"] = {
        "trainable_tensors_changed": f"{len(changed)}/{len(before)}",
        "frozen_tensors_without_gradients": all(
            value.grad is None for value in model.parameters() if not value.requires_grad
        ),
        "checkpoint": check_save_and_reload(model, optimizer, stats),
    }
    model.eval()
    observation, actions = torch_policy_batch(samples[:1], preprocess, device)
    predicted = preprocess.restore_actions(
        model.sample_actions(device, observation, noise=torch.randn_like(actions))[0].float().cpu().numpy(),
        samples[0]["state"],
    )
    report["checks"]["sampled_action_shape"] = list(predicted.shape)
    healthy = (
        len(changed) == len(before) and report["checks"]["frozen_tensors_without_gradients"]
        and report["checks"]["checkpoint"]["restored"] and bool(np.isfinite(predicted).all())
    )
    report["status"] = "passed" if healthy else "failed"
    if not healthy:
        report["reason"] = "A training check failed"

    effective = settings["batch_size"] * settings["torch"]["accumulation_steps"]
    fastest = max(passed, key=lambda item: item["samples_per_second"])
    report["training_estimate"] = {
        "microbatch_size": fastest["batch_size"], "effective_batch_size": effective,
        "optimizer_updates": settings["torch"]["num_train_steps"],
        "gpu_hours": settings["torch"]["num_train_steps"] * effective / fastest["samples_per_second"] / 3600,
        "single_process_data_hours": settings["torch"]["num_train_steps"] * effective
        * report["data_seconds_per_sample"] / 3600,
        "excludes": "validation and checkpoint writes",
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    parser.add_argument("--checkpoint", type=Path, help="Converted pi05_base model.safetensors")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--updates", type=int, default=3, help="Timed updates per microbatch size")
    parser.add_argument("--device", help="Defaults to pi05.torch.device")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "smoke_test" / "report.json")
    args = parser.parse_args()
    if min(args.batch_sizes) < 1 or args.updates < 1:
        parser.error("Batch sizes and updates must be positive")
    config = read_config(args.config)
    weights = args.checkpoint or Path(config["pi05"]["torch"]["pretrained_checkpoint"])
    report = {"status": "error", "weights": str(weights), "batches": []}
    try:
        run_smoke_test(
            config, weights=weights, device=args.device or config["pi05"]["torch"]["device"],
            batch_sizes=sorted(set(args.batch_sizes)), updates=args.updates, report=report,
        )
    except Exception as error:
        report["reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_json(report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
