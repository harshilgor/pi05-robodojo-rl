"""Shared paths and JSON output for the command-line tools."""

import json
import logging
import os
import random
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def read_config(path: Path) -> dict:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    return settings


def init_run(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@contextmanager
def wandb_run(settings, *, config, directory, job_type, run_id=None):
    options = settings.get("wandb", {})
    mode = os.environ.get("WANDB_MODE", options.get("mode", "disabled"))
    if mode == "disabled":
        yield None
        return

    import wandb

    experiment = settings["run"]["exp_name"]
    directory.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=options.get("project", "pi05-robodojo"),
        entity=options.get("entity"),
        name=options.get("name", f"{experiment}-{job_type}"),
        tags=options.get("tags"),
        group=experiment,
        job_type=job_type,
        config=config,
        dir=str(directory.resolve()),
        mode=mode,
        id=run_id,
        resume="allow" if run_id and mode == "online" else None,
    ) as run:
        yield run


def open_checkpoints(config):
    from openpi.training.checkpoints import initialize_checkpoint_dir

    return initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period, overwrite=False, resume=config.resume
    )


def save_checkpoint(manager, state, data_loader, step):
    from openpi.training.checkpoints import save_state

    save_state(manager, state, data_loader, step)


def restore_checkpoint(manager, state, data_loader):
    from openpi.training.checkpoints import restore_state

    return restore_state(manager, state, data_loader)


def save_torch_checkpoint(
    root, step, model, optimizer, scheduler, stats, *, validation=None, wandb_run_id=None, averaged=None,
    save_optimizer=True,
):
    import torch
    from openpi.shared.normalize import save

    destination = root / str(step)
    with TemporaryDirectory(dir=root) as staging:
        checkpoint = Path(staging) / "checkpoint"
        checkpoint.mkdir()
        torch.save({
            "step": step,
            "validation": validation,
            "wandb_run_id": wandb_run_id,
            "adapters": {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad},
            # Screening runs can leave these out to save about 3.4 GB per checkpoint. They cannot be resumed then.
            "optimizer": optimizer.state_dict() if save_optimizer else None,
            "scheduler": scheduler.state_dict() if save_optimizer else None,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(next(model.parameters()).device)
            if next(model.parameters()).is_cuda else None,
        }, checkpoint / "training.pt")
        if averaged is not None:
            torch.save({name: value.cpu() for name, value in averaged.items()}, checkpoint / "averaged.pt")
        save(checkpoint / "assets" / "robodojo", stats)
        checkpoint.rename(destination)


# Trainable modules that may be newer than a checkpoint. They keep their starting values when it lacks them.
OPTIONAL_MODULES = ("velocity_encoder.",)


def load_torch_checkpoint(checkpoint, model, *, reset_missing=False):
    """Copy a checkpoint's trainable weights into model.

    Weights of OPTIONAL_MODULES that the checkpoint lacks keep their starting values, or with reset_missing=True
    are set to zero, which switches such a module off (used when evaluating several checkpoints in one model).
    """
    import torch

    state = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    missing = {name for name in trainable.keys() - state["adapters"].keys() if name.startswith(OPTIONAL_MODULES)}
    if (
        trainable.keys() - missing != state["adapters"].keys()
        or any(value.shape != state["adapters"][name].shape for name, value in trainable.items() if name not in missing)
    ):
        raise ValueError(f"Incompatible LoRA parameters in {checkpoint}")
    with torch.no_grad():
        for name, parameter in trainable.items():
            if name in missing:
                if reset_missing:
                    parameter.zero_()
            else:
                parameter.copy_(state["adapters"][name])
    state["missing"] = sorted(missing)
    return state

