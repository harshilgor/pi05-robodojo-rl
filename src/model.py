"""Policy implementations for local training and the OpenPI server."""

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from rl_training.gaussian_policy import GaussianActorCritic
from rl_training.pi05_client import (
    GaussianPolicyBackend,
    MockPi05Backend,
    OpenPIClientBackend,
    PolicyAction,
    PolicyBackend,
    make_policy_backend,
)

__all__ = [
    "GaussianActorCritic",
    "GaussianPolicyBackend",
    "MockPi05Backend",
    "OpenPIClientBackend",
    "PolicyAction",
    "PolicyBackend",
    "make_policy_backend",
    "configure_pi05",
    "load_pi05",
    "pretrained_weights",
    "load_pi05_for_lora",
    "configure_lora",
    "pretrained_policy",
    "count_parameters",
]

_ROBODOJO_ACTION_DIM = 14
_LORA_TARGETS = ("q_proj", "v_proj")
_ACTION_PROJECTIONS = ("action_in_proj", "action_out_proj")


@dataclass(frozen=True)
class ParameterCounts:
    total: int
    trainable: int

    @property
    def percentage(self) -> float:
        return 100.0 * self.trainable / self.total if self.total else 0.0


def count_parameters(model) -> ParameterCounts:
    parameters = list(model.parameters())
    return ParameterCounts(
        total=sum(parameter.numel() for parameter in parameters),
        trainable=sum(parameter.numel() for parameter in parameters if parameter.requires_grad),
    )


def configure_lora(model):
    """Train LoRA on the action expert's query and value projections, plus the action projections.

    The action projections keep all pretrained channels. They stay trainable, as in OpenPI's own LoRA
    configurations, so they can learn the YAM meaning of each channel.
    """
    from peft import LoraConfig, inject_adapter_in_model

    expert = model.paligemma_with_expert.gemma_expert
    targets = {
        name for name, _ in expert.named_modules() if name.rsplit(".", 1)[-1] in _LORA_TARGETS
    }
    if {name.rsplit(".", 1)[-1] for name in targets} != set(_LORA_TARGETS):
        raise ValueError("The OpenPI action expert must expose both q_proj and v_proj")
    model.requires_grad_(False)
    inject_adapter_in_model(
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=list(_LORA_TARGETS)),
        expert,
    )
    # PEFT copies the base layers' BF16 dtype, which rounds away small optimizer updates.
    for name, parameter in expert.named_parameters():
        if ".lora_" in name:
            parameter.data = parameter.data.float()
    # Keep the original values so evaluation can still run the untouched pretrained policy.
    model.pretrained_action_projections = {
        name: parameter.detach().cpu().clone() for name, parameter in _action_projection_parameters(model).items()
    }
    for parameter in _action_projection_parameters(model).values():
        parameter.requires_grad_(True)

    expert_prefix = "paligemma_with_expert.gemma_expert."
    adapted = set()
    projections = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name in model.pretrained_action_projections:
            projections.add(name)
            continue
        path, _, suffix = name.removeprefix(expert_prefix).partition(".lora_")
        if not name.startswith(expert_prefix) or path not in targets or not suffix.startswith(("A.", "B.")):
            raise RuntimeError(f"Unexpected trainable parameter after LoRA injection: {name}")
        adapted.add((path, suffix[0]))
    if adapted != {(name, factor) for name in targets for factor in ("A", "B")}:
        raise RuntimeError("The action expert is missing trainable LoRA weights")
    if projections != set(model.pretrained_action_projections):
        raise RuntimeError("The action projections are not trainable")
    return model


def configure_action_expert(model):
    """Train every weight outside the vision-language model: the action expert and the action and time projections."""
    for name, parameter in model.named_parameters():
        trainable = not name.startswith("paligemma_with_expert.paligemma.")
        if trainable:
            # BF16 would round away small optimizer updates.
            parameter.data = parameter.data.float()
        parameter.requires_grad_(trainable)
    model.pretrained_action_projections = {
        name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    return model


def _action_projection_parameters(model) -> dict:
    return {
        f"{module}.{name}": parameter
        for module in _ACTION_PROJECTIONS
        for name, parameter in getattr(model, module).named_parameters()
    }


@contextmanager
def pretrained_policy(model):
    """Temporarily run the original pretrained weights, without LoRA or other trained weights."""
    import torch
    from peft.tuners.tuners_utils import BaseTunerLayer

    adapters = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
    originals = getattr(model, "pretrained_action_projections", None)
    if not originals:
        raise RuntimeError("No pretrained weights available for pretrained/fine-tuned comparison")
    parameters = {name: parameter for name, parameter in model.named_parameters() if name in originals}
    trained = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    # Toggling PEFT adapters also toggles their requires_grad flags.
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}

    def restore(values):
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(values[name])

    try:
        for adapter in adapters:
            adapter.enable_adapters(False)
        restore(originals)
        yield model
    finally:
        restore(trained)
        for adapter in adapters:
            adapter.enable_adapters(True)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in trainable)


# Where the preprocessor puts normalized joint velocities in the state tensor when velocity_input is "encoder".
VELOCITY_SLOTS = slice(14, 26)


def attach_velocity_encoder(model):
    """Add a small trainable network that turns the 12 joint velocities into one vector added to every action token.

    Its last layer starts at zero, so the policy starts out exactly as before and the new path is only used
    as training finds it helpful. It feeds the action expert directly instead of through the frozen prompt.
    """
    import torch

    width = model.action_in_proj.out_features
    encoder = torch.nn.Sequential(
        torch.nn.Linear(12, 128), torch.nn.SiLU(), torch.nn.Linear(128, 256), torch.nn.SiLU(), torch.nn.Linear(256, width),
    )
    torch.nn.init.zeros_(encoder[-1].weight)
    torch.nn.init.zeros_(encoder[-1].bias)
    model.velocity_encoder = encoder.to(device=next(model.parameters()).device, dtype=torch.float32)
    # Diagnostics: gradient size of each layer from the latest backward pass, logged by embed_suffix.
    encoder.gradient_norms = {}
    for index in (0, 2, 4):
        encoder[index].weight.register_hook(
            lambda grad, index=index: encoder.gradient_norms.__setitem__(index, float(grad.norm()))
        )
    encoder.calls = 0
    return model


def add_velocity_conditioning(model, embs, state):
    """Add the velocity encoder's vector to every action token (no change when the model has no encoder)."""
    import torch

    encoder = getattr(model, "velocity_encoder", None)
    if encoder is None:
        return embs
    velocity = state[:, VELOCITY_SLOTS].to(torch.float32)
    added = encoder(velocity)
    if model.training:
        encoder.calls += 1
        if encoder.calls <= 50 or encoder.calls % 250 == 0:
            with torch.no_grad():
                ratio = float(added.norm(dim=-1).mean() / embs.float().norm(dim=-1).mean().clamp_min(1e-12))
            logging.info(
                "Velocity encoder | forward %d | gradient norms by layer %s | last-layer weight norm %.3e"
                " | added vector / action token size %.3e",
                encoder.calls, {k: f"{v:.2e}" for k, v in sorted(encoder.gradient_norms.items())},
                float(encoder[4].weight.norm()), ratio,
            )
    return embs + added[:, None, :].to(embs.dtype)


def load_pi05_for_lora(
    checkpoint: str | Path, *, device: str = "cuda", action_horizon: int = 50, trainable: str = "lora",
    velocity_encoder: bool = False,
):
    """Load Pi 0.5 for training. trainable is "lora" or "action_expert" (pi05.torch.trainable)."""
    if trainable not in ("lora", "action_expert"):
        raise ValueError(f"pi05.torch.trainable must be lora or action_expert, not {trainable}")
    return load_pi05_pytorch(
        checkpoint, device=device, action_horizon=action_horizon, lora=trainable, velocity_encoder=velocity_encoder
    )


def load_pi05_pytorch(
    checkpoint: str | Path, *, device: str = "cuda", action_horizon: int = 50, lora=False, velocity_encoder: bool = False
):
    """Strictly restore native PyTorch weights at the checkpoint's full action width.

    YAM uses the first 14 channels. Pi05Preprocessor pads the remaining channels with zeros.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_model

    weights = Path(checkpoint).expanduser()
    if weights.is_dir():
        weights = weights / "model.safetensors"
    if not weights.is_file() or weights.suffix != ".safetensors":
        raise FileNotFoundError(f"Expected OpenPI PyTorch model.safetensors at {weights}")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA device")
    if action_horizon < 1:
        raise ValueError("action_horizon must be positive")

    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks

    with safe_open(str(weights), framework="pt", device="cpu") as checkpoint_file:
        keys = set(checkpoint_file.keys())
        required = {"action_in_proj.weight", "action_out_proj.weight", "time_mlp_in.weight"}
        if not required <= keys:
            raise ValueError(f"Checkpoint is missing Pi 0.5 weights: {sorted(required - keys)}")
        native_dim = checkpoint_file.get_slice("action_in_proj.weight").get_shape()[1]
        output_dim = checkpoint_file.get_slice("action_out_proj.weight").get_shape()[0]
    if native_dim != output_dim or native_dim < _ROBODOJO_ACTION_DIM:
        raise ValueError(f"Incompatible Pi 0.5 checkpoint action widths: {native_dim} and {output_dim}")

    config = Pi0Config(
        pi05=True, action_dim=native_dim, action_horizon=action_horizon, pytorch_compile_mode=None
    )
    class TrainablePi05(PI0Pytorch):
        def _preprocess_observation(self, observation, *, train=True):
            # OpenPI's loss forward requests augmentation even when the module is in eval mode.
            return super()._preprocess_observation(observation, train=train and self.training)

        def embed_suffix(self, state, noisy_actions, timestep):
            embs, pad_masks, att_masks, adarms_cond = super().embed_suffix(state, noisy_actions, timestep)
            embs = add_velocity_conditioning(self, embs, state)
            return embs, pad_masks, att_masks, adarms_cond

        def forward(self, observation, actions, noise=None, time=None):
            """Compute OpenPI's flow-matching loss, running the frozen vision-language model once without gradients.

            OpenPI's own training pass recomputes that model during backpropagation. Its outputs cannot depend on
            the actions, so caching them, as sample_actions does, leaves the loss and gradients unchanged.
            """
            vision_language = self.paligemma_with_expert.paligemma
            if any(parameter.requires_grad for parameter in vision_language.parameters()):
                return super().forward(observation, actions, noise=noise, time=time)
            images, image_masks, tokens, token_masks, state = self._preprocess_observation(observation, train=True)
            noise = self.sample_noise(actions.shape, actions.device) if noise is None else noise
            time = self.sample_time(actions.shape[0], actions.device) if time is None else time
            noisy_actions = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
            with torch.no_grad():
                embeddings, padding, attention = self.embed_prefix(images, image_masks, tokens, token_masks)
                vision_language.language_model.config._attn_implementation = "eager"
                _, cache = self.paligemma_with_expert.forward(
                    attention_mask=self._prepare_attention_masks_4d(make_att_2d_masks(padding, attention)),
                    position_ids=torch.cumsum(padding, dim=1) - 1,
                    inputs_embeds=[embeddings, None],
                    use_cache=True,
                )
            velocity = self.denoise_step(state, padding, cache, noisy_actions, time)
            return torch.nn.functional.mse_loss(noise - actions, velocity, reduction="none")

    model = TrainablePi05(config)
    if not any(key.startswith("paligemma_with_expert.gemma_expert.lm_head.") for key in keys):
        # scripts/convert_base.py omits the expert's vocabulary head. The policy never uses it.
        model.paligemma_with_expert.gemma_expert.lm_head = None
    load_model(model, str(weights), strict=True, device="cpu")
    logging.info("Strictly loaded pretrained Pi 0.5 weights from %s", weights)
    if lora == "action_expert":
        configure_action_expert(model)
        if velocity_encoder:
            attach_velocity_encoder(model)
    elif lora:
        configure_lora(model)
    else:
        model.requires_grad_(False)
    counts = count_parameters(model)
    if lora and not counts.trainable:
        raise RuntimeError("Pi 0.5 has no trainable LoRA parameters")
    model.to(target)
    model.train(bool(lora))
    logging.info(
        "Pi 0.5 on %s | total parameters %s | trainable %s (%.4f%%)",
        next(model.parameters()).device, f"{counts.total:,}", f"{counts.trainable:,}", counts.percentage,
    )
    return model


def configure_pi05(settings):
    """Use OpenPI's native LoRA variants and matching freeze filter."""
    from openpi.models.pi0_config import Pi0Config

    config = Pi0Config(pi05=True, **settings)
    if not all("lora" in variant for variant in (config.paligemma_variant, config.action_expert_variant)):
        raise ValueError("Select LoRA variants for both Pi 0.5 model components")
    return config


def pretrained_weights(path):
    from openpi.training.weight_loaders import CheckpointWeightLoader

    return CheckpointWeightLoader(path)


def load_pi05(config, checkpoint):
    """Restore an inference model from a completed training checkpoint."""
    from openpi.models.model import restore_params

    model = config.load(restore_params(checkpoint / "params"))
    model.eval()
    return model


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify a PyTorch Pi 0.5 checkpoint and action expert LoRA.")
    parser.add_argument("checkpoint", type=Path, help="OpenPI model.safetensors file or its directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--action-horizon", type=int, default=50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_pi05_for_lora(args.checkpoint, device=args.device, action_horizon=args.action_horizon)


if __name__ == "__main__":
    main()
