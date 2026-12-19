"""Optimize a π0.5 LoRA policy on RoboDojo demonstration chunks."""

import functools
import logging
import math
import runpy
import shutil
from time import perf_counter
from pathlib import Path

import numpy as np

from .model import pretrained_weights
from .utils import (
    OPTIONAL_MODULES, load_torch_checkpoint, open_checkpoints, restore_checkpoint, save_checkpoint, save_torch_checkpoint,
    wandb_run,
)


def allow_many_open_files():
    """Background data loading passes every tensor through an open file. The usual limit of 1,024 is too low."""
    try:
        import resource
    except ImportError:
        # Windows has no such limit.
        return
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))


class ResumableShuffle:
    """Shuffle the windows of one epoch, starting after those already used, so resuming does not decode them again."""

    def __init__(self, size, seed):
        self.size, self.seed, self.epoch, self.start = size, seed, 0, 0

    def __len__(self):
        return self.size

    def __iter__(self):
        import torch

        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch))
        return iter(order[self.start:].tolist())


class ContinuedShuffle(ResumableShuffle):
    """The windows an earlier run had not reached yet, mixed with the new terminal windows, then new epochs."""

    def __init__(self, dataset, seed, *, used):
        super().__init__(len(dataset), seed)
        self.full, self.used = dataset.full_windows, used

    def __iter__(self):
        import torch

        generator = torch.Generator().manual_seed(self.seed + self.epoch + 1000)
        if self.epoch:
            return iter(torch.randperm(self.size, generator=generator)[self.start:].tolist())
        earlier = torch.randperm(self.full, generator=torch.Generator().manual_seed(self.seed))
        remaining = torch.cat([earlier[self.used:], torch.arange(self.full, self.size)])
        return iter(remaining[torch.randperm(len(remaining), generator=generator)][self.start:].tolist())


def continuation_rate(step, *, warmup, steps, floor):
    """Learning-rate factor: a short warmup, then a cosine from 1 down to floor, never to zero."""
    if step < warmup:
        return 0.1 + 0.9 * step / warmup
    progress = min((step - warmup) / max(steps - warmup, 1), 1.0)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def masked_loss(loss, action_steps):
    """Average the per-action loss over real actions only. Filler at the end of a recording is ignored."""
    import torch

    mask = torch.arange(loss.shape[1], device=loss.device)[None] < action_steps.to(loss.device)[:, None]
    return (loss.float().mean(-1) * mask).sum() / mask.sum()


def torch_policy_batch(samples, preprocess, device):
    from openpi.models.model import Observation
    from torch.utils.data import default_collate

    batch = default_collate([preprocess(sample) for sample in samples])
    for key in ("image", "image_mask"):
        batch[key] = {name: tensor.to(device) for name, tensor in batch[key].items()}
    for key in ("state", "actions", "tokenized_prompt", "tokenized_prompt_mask"):
        batch[key] = batch[key].to(device)
    return Observation.from_dict(batch), batch["actions"]


def optimize_torch(model, batches, optimizer, scheduler, *, start_step, steps, accumulation, max_norm, on_step, after_update=None):
    import torch

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable LoRA parameters")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step + 1, steps + 1):
        mean_loss = 0.0
        for _ in range(accumulation):
            observation, actions, action_steps = next(batches)
            loss = masked_loss(model(observation, actions), action_steps)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite flow-matching loss at optimizer step {step}")
            (loss / accumulation).backward()
            mean_loss += loss.detach() / accumulation
        norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if after_update is not None:
            after_update()
        if on_step(step, mean_loss.item(), norm.item(), scheduler.get_last_lr()[0]):
            return


def validate(model, validation_loader, preprocess, device, *, seed):
    import torch

    device = torch.device(device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_samples = 0
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            for index in cuda_devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            for samples in validation_loader:
                observation, actions = torch_policy_batch(samples, preprocess, device)
                loss = model(observation, actions).float().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite validation flow-matching loss")
                total_loss += loss.item() * len(samples)
                total_samples += len(samples)
    finally:
        model.train(was_training)
    if not total_samples:
        raise ValueError("Validation requires at least one complete action window")
    return total_loss / total_samples


def train_pi05_torch(
    settings, model, dataset, preprocess, stats, *, validation_dataset, resume_checkpoint=None, run_config=None,
    continue_checkpoint=None,
):
    import torch
    from torch.utils.data import DataLoader, Subset
    from transformers import get_cosine_schedule_with_warmup

    config = settings["torch"]
    batch_size = settings["batch_size"]
    steps = config["num_train_steps"]
    accumulation = config["accumulation_steps"]
    validation_interval = config.get("validation_interval", 100)
    patience = config.get("early_stopping_patience", 3)
    max_windows = config.get("validation_max_windows", 512)
    validation_seed = config.get("validation_seed", settings["seed"])
    if min(batch_size, steps, accumulation, config["log_interval"], config["save_interval"]) < 1:
        raise ValueError("Batch size, step counts, and intervals must be positive")
    if len(dataset) < batch_size:
        raise ValueError("Training dataset is smaller than one full microbatch")
    if min(validation_interval, patience, max_windows, len(validation_dataset)) < 1:
        raise ValueError("Validation needs positive intervals, patience, and a nonempty window set")
    if not 0 <= config["warmup_steps"] < steps or config["max_grad_norm"] <= 0:
        raise ValueError("Invalid warmup or gradient clipping settings")
    device = next(model.parameters()).device
    root = torch_run_dir(settings)
    root.mkdir(parents=True, exist_ok=True)
    # Optional modules (such as the velocity encoder) get their own group, so a run can continue from a
    # checkpoint saved before they existed: the other weights keep their optimizer history.
    named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    main = [value for name, value in named if not name.startswith(OPTIONAL_MODULES)]
    extra = [value for name, value in named if name.startswith(OPTIONAL_MODULES)]
    optimizer = torch.optim.AdamW(
        [{"params": main}] + ([{"params": extra}] if extra else []),
        lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    first_step = int(continue_checkpoint.name) if continue_checkpoint is not None else 0

    def make_scheduler():
        if continue_checkpoint is None:
            return get_cosine_schedule_with_warmup(optimizer, config["warmup_steps"], steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] = config["learning_rate"]
        return torch.optim.lr_scheduler.LambdaLR(optimizer, functools.partial(
            continuation_rate, warmup=config["warmup_steps"], steps=config["schedule_steps"],
            floor=config["final_learning_rate"] / config["learning_rate"],
        ))

    scheduler = make_scheduler()
    start_step = 0
    run_id = None
    validation = {"best_loss": float("inf"), "best_step": None, "counter": 0}
    if resume_checkpoint is not None:
        state = load_torch_checkpoint(resume_checkpoint, model)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        start_step = state["step"]
        run_id = state.get("wandb_run_id")
        validation.update(state.get("validation") or {})
    elif continue_checkpoint is not None:
        # A new run that starts from an earlier run's weights and optimizer, with its own schedule and record.
        state = load_torch_checkpoint(continue_checkpoint, model)
        if config.get("continue_weights") == "averaged":
            # Start from the checkpoint's running average of the weights, the version that was evaluated.
            smooth = torch.load(continue_checkpoint / "averaged.pt", map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, value in model.named_parameters():
                    if value.requires_grad and name in smooth:
                        value.copy_(smooth[name])
            logging.info("Continuing from the averaged weights in %s", continue_checkpoint)
        if state["optimizer"] is None:
            # Screening checkpoints are saved without optimizer history: Adam starts fresh after the warmup.
            logging.info("%s has no optimizer history. The optimizer starts fresh", continue_checkpoint)
        elif len(state["optimizer"]["param_groups"]) < len(optimizer.param_groups):
            # The checkpoint predates the optional modules: load its history for the other weights only.
            earlier = torch.optim.AdamW(main, lr=config["learning_rate"], weight_decay=config["weight_decay"])
            earlier.load_state_dict(state["optimizer"])
            for value in main:
                if value in earlier.state:
                    optimizer.state[value] = earlier.state[value]
            logging.info("New trainable weights without optimizer history: %s", ", ".join(state["missing"]))
        else:
            optimizer.load_state_dict(state["optimizer"])
        scheduler = make_scheduler()
        start_step = first_step
    averaged = None
    if config.get("ema_decay"):
        averaged = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
        if resume_checkpoint is not None:
            averaged = {
                name: value.to(device)
                for name, value in torch.load(resume_checkpoint / "averaged.pt", map_location="cpu", weights_only=True).items()
            }
    current = [value for value in model.parameters() if value.requires_grad]

    def update_average():
        with torch.no_grad():
            torch._foreach_lerp_(list(averaged.values()), current, 1 - config["ema_decay"])

    def swap_average():
        with torch.no_grad():
            for smooth, value in zip(averaged.values(), current):
                kept = value.detach().clone()
                value.copy_(smooth)
                smooth.copy_(kept)

    if validation["counter"] >= patience:
        logging.info("Run already stopped at step %d. Best checkpoint is %s", start_step, root / str(validation["best_step"]))
        return root

    if continue_checkpoint is None:
        order = ResumableShuffle(len(dataset), settings["seed"])
        epoch_batches = len(dataset) // batch_size
    else:
        used = first_step * batch_size * accumulation
        order = ContinuedShuffle(dataset, settings["seed"], used=used)
        epoch_batches = (len(dataset) - used) // batch_size
    # Decode video in the background, so the GPU does not wait for data between updates.
    workers = config.get("loader_workers", 0)
    background = {
        "num_workers": workers, "persistent_workers": True, "prefetch_factor": 4, "multiprocessing_context": "spawn",
    } if workers else {}
    if workers:
        allow_many_open_files()
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=order, drop_last=True, collate_fn=list, **background,
    )
    window_count = min(max_windows, len(validation_dataset))
    fixed_windows = np.linspace(0, len(validation_dataset) - 1, num=window_count, dtype=np.int64).tolist()
    validation_loader = DataLoader(
        Subset(validation_dataset, fixed_windows), batch_size=batch_size, shuffle=False, collate_fn=list,
        generator=torch.Generator().manual_seed(validation_seed), **background,
    )

    def batches():
        order.epoch, used = divmod((start_step - first_step) * accumulation, epoch_batches)
        order.start = used * batch_size
        while True:
            for samples in loader:
                observation, actions = torch_policy_batch(samples, preprocess, device)
                steps_present = [sample.get("action_steps", actions.shape[1]) for sample in samples]
                yield observation, actions, torch.tensor(steps_present)
            order.epoch, order.start = order.epoch + 1, 0

    def on_step(step, loss, norm, lr):
        nonlocal step_started
        elapsed = perf_counter() - step_started
        metrics = {
            "optimizer_step": step,
            "train/loss": loss,
            "train/gradient_norm": norm,
            "train/learning_rate": lr,
            "train/samples_per_second": batch_size * accumulation / elapsed,
        }
        if device.type == "cuda":
            metrics["system/gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        if step == 1 or step % config["log_interval"] == 0 or step == steps:
            logging.info("Step %d | loss %.5f | gradient norm %.4f | next LR %.3g", step, loss, norm, lr)
        improved = False
        if step % validation_interval == 0:
            val_loss = validate(model, validation_loader, preprocess, device, seed=validation_seed)
            if averaged is not None:
                swap_average()
                smooth_loss = validate(model, validation_loader, preprocess, device, seed=validation_seed)
                swap_average()
                logging.info("Step %d | validation loss with averaged weights %.6f", step, smooth_loss)
                metrics["validation/averaged_loss"] = smooth_loss
            improved = val_loss < validation["best_loss"]
            if improved:
                validation.update(best_loss=val_loss, best_step=step, counter=0)
            else:
                validation["counter"] += 1
            logging.info("Step %d | validation loss %.6f | patience %d/%d", step, val_loss, validation["counter"], patience)
            metrics.update({
                "validation/loss": val_loss,
                "validation/best_loss": validation["best_loss"],
                "validation/patience_counter": validation["counter"],
            })
        stopped = validation["counter"] >= patience
        if improved or stopped or step % config["save_interval"] == 0 or step == steps:
            save_torch_checkpoint(
                root, step, model, optimizer, scheduler, stats, validation=validation,
                wandb_run_id=run.id if run is not None else run_id, averaged=averaged,
                save_optimizer=config.get("save_optimizer", True),
            )
            if config.get("keep_only_best_and_last", False):
                for old in root.iterdir():
                    if old.name.isdecimal() and int(old.name) not in (step, validation["best_step"]):
                        shutil.rmtree(old)
        if improved:
            logging.info("Best validation checkpoint saved to %s", root / str(step))
        if stopped:
            logging.info("Early stopping triggered at step %d. Best checkpoint is %s", step, root / str(validation["best_step"]))
        if run is not None:
            run.log(metrics)
        step_started = perf_counter()
        return stopped

    with wandb_run(settings, config=run_config or settings, directory=root, job_type="train", run_id=run_id) as run:
        if run is not None:
            run.define_metric("optimizer_step")
            for namespace in ("train", "validation", "system"):
                run.define_metric(f"{namespace}/*", step_metric="optimizer_step")
        step_started = perf_counter()
        optimize_torch(
            model, batches(), optimizer, scheduler, start_step=start_step, steps=steps,
            accumulation=accumulation, max_norm=config["max_grad_norm"], on_step=on_step,
            after_update=update_average if averaged is not None else None,
        )
    return root


def torch_run_dir(settings):
    run = settings["run"]
    return Path(run["checkpoint_base_dir"]) / run["name"] / f"{run['exp_name']}_torch"


def train_pi05(settings, model_config, dataset, preprocess, stats, openpi_root, *, resume=False):
    import jax
    from openpi.models.model import Observation
    from openpi.training import config, optimizer, sharding

    if jax.process_count() != 1 or not all(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("Pi 0.5 training requires a single JAX process with CUDA devices")
    if settings["batch_size"] < 1 or settings["batch_size"] % jax.device_count():
        raise ValueError("batch_size must be positive and divisible by the JAX device count")
    if settings["batch_size"] > len(dataset):
        raise ValueError("batch_size exceeds the number of training frames")
    if any(settings[key] < 1 for key in ("num_train_steps", "log_interval", "save_interval")):
        raise ValueError("Training steps and logging/checkpoint intervals must be positive")

    upstream = runpy.run_path(str(openpi_root / "scripts" / "train.py"))
    job = config.TrainConfig(
        **settings["run"],
        model=model_config,
        freeze_filter=model_config.get_freeze_filter(),
        weight_loader=pretrained_weights(settings["pretrained_params"]),
        lr_schedule=optimizer.CosineDecaySchedule(**settings["schedule"]),
        optimizer=optimizer.AdamW(**settings["optimizer"]),
        batch_size=settings["batch_size"],
        num_train_steps=settings["num_train_steps"],
        log_interval=settings["log_interval"],
        save_interval=settings["save_interval"],
        seed=settings["seed"],
        fsdp_devices=settings["fsdp_devices"],
        keep_period=settings["keep_period"],
        ema_decay=None,
        wandb_enabled=False,
        resume=resume,
    )

    mesh = sharding.make_mesh(job.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_rng, init_rng = jax.random.split(jax.random.key(job.seed))

    class BatchLoader:
        def data_config(self):
            return config.DataConfig(asset_id="robodojo", norm_stats=stats, use_quantile_norm=True)

        def batch(self, step):
            rng = np.random.default_rng([job.seed, step])
            indices = rng.choice(len(dataset), size=job.batch_size, replace=False)
            samples = [preprocess(dataset[index]) for index in indices]
            batch = jax.tree.map(
                lambda *items: jax.make_array_from_process_local_data(data_sharding, np.stack(items)),
                *samples,
            )
            return Observation.from_dict(batch), batch["actions"]

    loader = BatchLoader()
    manager, resuming = open_checkpoints(job)
    try:
        state, state_sharding = upstream["init_train_state"](job, init_rng, mesh, resume=resuming)
        if resuming:
            state = restore_checkpoint(manager, state, loader)
        update = jax.jit(
            functools.partial(upstream["train_step"], job),
            in_shardings=(replicated, state_sharding, data_sharding),
            out_shardings=(state_sharding, replicated),
            donate_argnums=(1,),
        )
        for step in range(int(jax.device_get(state.step)), job.num_train_steps):
            batch = loader.batch(step)
            with sharding.set_mesh(mesh):
                state, metrics = update(train_rng, state, batch)
            completed = step + 1
            if completed % job.log_interval == 0 or completed == job.num_train_steps:
                logging.info("step %d  %s", completed, jax.device_get(metrics))
            if completed % job.save_interval == 0 or completed == job.num_train_steps:
                save_checkpoint(manager, state, loader, completed)
        manager.wait_until_finished()
    finally:
        manager.close()
    return job.checkpoint_dir
