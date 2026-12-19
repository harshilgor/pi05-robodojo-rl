"""Normalize demonstration inputs and prepare them for OpenPI."""

import numpy as np
from PIL import Image, ImageOps

from rl_training.lerobot_export import ExportConfig, ExportStats, export_to_lerobot
from rl_training.trajectory_filter import FilterRules, TrajectoryFilter

__all__ = [
    "ExportConfig",
    "ExportStats",
    "FilterRules",
    "TrajectoryFilter",
    "export_to_lerobot",
    "Pi05Preprocessor",
    "Normalizer",
    "fit_normalization",
    "fit_pi05_normalization",
    "extend_normalization",
]

PI05_CAMERAS = {
    "base_0_rgb": "topdown_left",
    "left_wrist_0_rgb": "wrist_left_left",
    "right_wrist_0_rgb": "wrist_right_left",
}
# YAM joints in the 14-D vectors. Channels 6 and 13 are the grippers.
YAM_JOINTS = [*range(6), *range(7, 13)]
_LOADER_CAMERA_NAMES = {
    "topdown_left": "top",
    "wrist_left_left": "left_wrist",
    "wrist_right_left": "right_wrist",
}


def rgb_tensor(image: Image.Image):
    """Resize decoded RGB without distortion and return CHW float32 in [0, 1]."""
    from torch import from_numpy

    image = ImageOps.pad(image.convert("RGB"), (224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return from_numpy(np.ascontiguousarray(pixels))


class Normalizer:
    """Per-coordinate percentile normalization with a stable inverse."""

    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)
        self.scale = np.maximum(self.high - self.low, 1e-6)

    @classmethod
    def fit(cls, training_data):
        values = np.asarray(training_data, dtype=np.float32)
        if values.ndim != 2 or not values.size or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty matrix of finite training vectors")
        low, high = np.quantile(values, (0.01, 0.99), axis=0)
        return cls(low, high)

    def normalize(self, values):
        return 2 * (np.asarray(values, dtype=np.float32) - self.low) / self.scale - 1

    def denormalize(self, values):
        return (np.asarray(values, dtype=np.float32) + 1) * self.scale / 2 + self.low


def relative_action_vectors(vectors, action_horizon, reference="state"):
    """Yield each action channel over all training chunks, with joints measured from the chunk's first state.

    With reference="previous_actions", joints are measured from the command sent just before the chunk instead.
    """
    state, actions, episodes = vectors[reference], vectors["actions"], vectors["episode_index"]
    if actions.shape[1] != 14 or state.shape != actions.shape:
        raise ValueError("Relative joint actions need 14-D YAM states and actions")
    for channel in range(actions.shape[1]):
        if channel not in YAM_JOINTS:
            yield actions[:, channel]
            continue
        steps = []
        for offset in range(min(action_horizon, len(actions))):
            start = len(actions) - offset
            same_episode = episodes[offset:] == episodes[:start]
            steps.append((actions[offset:, channel] - state[:start, channel])[same_episode])
        yield np.concatenate(steps)


def fit_pi05_normalization(settings, vectors):
    """Fit statistics for the action representation chosen by pi05.relative_joint_actions."""
    horizon = settings["model"]["action_horizon"] if settings.get("relative_joint_actions", False) else None
    return fit_normalization(
        vectors, relative_horizon=horizon, velocity=_velocity_key(settings),
        reference=settings.get("action_reference", "state"),
    )


def extend_normalization(settings, stats, vectors):
    """Adapt an earlier run's statistics to this run's inputs and targets, keeping the state statistics it used."""
    stats = dict(stats)
    velocity_key = _velocity_key(settings)
    if velocity_key and velocity_key not in stats:
        stats[velocity_key] = _velocity_stats(vectors)
    if settings.get("action_reference", "state") == "previous_command" and "command_relative_actions" not in stats:
        if not settings.get("relative_joint_actions", False):
            raise ValueError("action_reference: previous_command needs relative_joint_actions")
        stats.pop("relative_actions", None)
        stats["command_relative_actions"] = _relative_stats(
            vectors, settings["model"]["action_horizon"], "previous_actions"
        )
    return stats


def _velocity_key(settings):
    """velocity_input: true or "prompt" puts velocities in the prompt; "encoder" feeds the trainable encoder."""
    mode = settings.get("velocity_input", False)
    if mode in (False, None):
        return None
    if mode not in (True, "prompt", "encoder"):
        raise ValueError(f"Unknown velocity_input: {mode}")
    return "velocity_encoder" if mode == "encoder" else "velocity"


def _velocity_stats(vectors):
    from openpi.shared.normalize import NormStats

    values = vectors["velocity"][:, YAM_JOINTS]
    normalizer = Normalizer.fit(values)
    return NormStats(mean=values.mean(axis=0), std=values.std(axis=0), q01=normalizer.low, q99=normalizer.high)


def _relative_stats(vectors, horizon, reference):
    from openpi.shared.normalize import NormStats

    columns = []
    for values in relative_action_vectors(vectors, horizon, reference):
        normalizer = Normalizer.fit(values[:, None])
        columns.append((
            values.mean(dtype=np.float64), values.std(dtype=np.float64), normalizer.low[0], normalizer.high[0],
        ))
    mean, std, low, high = np.asarray(columns, dtype=np.float32).T
    return NormStats(mean=mean, std=std, q01=low, q99=high)


def fit_normalization(vectors, *, relative_horizon=None, velocity=False, reference="state"):
    """Fit OpenPI quantile statistics from the training split.

    With relative_horizon, joint actions are changes from the current position. They are stored as
    "relative_actions" instead of "actions", so every checkpoint records which representation it uses.
    """
    from openpi.shared.normalize import NormStats

    stats = {}
    for key in ("state",) if relative_horizon else ("state", "actions"):
        values = vectors[key]
        normalizer = Normalizer.fit(values)
        stats[key] = NormStats(
            mean=values.mean(axis=0),
            std=values.std(axis=0),
            q01=normalizer.low,
            q99=normalizer.high,
        )
    if relative_horizon:
        if reference == "previous_command":
            stats["command_relative_actions"] = _relative_stats(vectors, relative_horizon, "previous_actions")
        else:
            stats["relative_actions"] = _relative_stats(vectors, relative_horizon, "state")
    if velocity:
        stats["velocity" if velocity is True else velocity] = _velocity_stats(vectors)
    return stats


class Pi05Preprocessor:
    def __init__(self, model_config, stats, cameras=None, *, require_all_cameras=False):
        from openpi import transforms
        from openpi.training.config import ModelTransformFactory

        if not model_config.discrete_state_input:
            raise ValueError("Pi 0.5 preprocessing requires discrete_state_input")
        self.cameras = PI05_CAMERAS if cameras is None else cameras
        self.require_all_cameras = require_all_cameras
        self.transform = transforms.compose(ModelTransformFactory()(model_config).inputs)
        self.state_normalizer = Normalizer(stats["state"].q01, stats["state"].q99)
        # Joint velocities, when present, follow the 14 state values as 12 more numbers in the prompt.
        # The statistics' name records where velocities go: "velocity" (prompt) or "velocity_encoder" (encoder).
        velocity_key = next((key for key in ("velocity", "velocity_encoder") if key in stats), None)
        velocity_mode = "encoder" if velocity_key == "velocity_encoder" else "prompt"
        self.velocity_normalizer = (
            Normalizer(stats[velocity_key].q01, stats[velocity_key].q99) if velocity_key else None
        )
        # "prompt": velocities are written into the prompt as 12 more numbers. "encoder": they go only into the
        # state tensor (slots 14-25), where the trainable velocity encoder reads them. The prompt is unchanged.
        self.velocity_mode = velocity_mode
        # Joint targets are changes from the measured state ("relative_actions"), from the previous command
        # ("command_relative_actions"), or absolute ("actions").
        self.reference = (
            "previous_action" if "command_relative_actions" in stats
            else "state" if "relative_actions" in stats else None
        )
        self.relative = self.reference is not None
        action_stats = stats[{"previous_action": "command_relative_actions", "state": "relative_actions", None: "actions"}[self.reference]]
        self.action_normalizer = Normalizer(action_stats.q01, action_stats.q99)
        self.action_width = self.action_normalizer.low.size
        self.state_width = self.state_normalizer.low.size + (len(YAM_JOINTS) if self.velocity_normalizer else 0)
        if velocity_mode not in ("prompt", "encoder"):
            raise ValueError(f"Unknown velocity_input mode: {velocity_mode}")
        if max(self.action_width, self.state_width) > model_config.action_dim:
            raise ValueError("The dataset's vector width exceeds the Pi 0.5 model dimension")

    def _joint_offset(self, state):
        """The current joint positions, with zeros for the grippers, which always stay absolute."""
        offset = np.zeros(self.action_width, dtype=np.float32)
        offset[YAM_JOINTS] = np.asarray(state, dtype=np.float32)[YAM_JOINTS]
        return offset

    def __call__(self, sample):
        from openpi.models.model import IMAGE_KEYS, IMAGE_RESOLUTION

        image = {}
        image_mask = {}
        for slot in IMAGE_KEYS:
            camera = self.cameras.get(slot)
            frame = sample["images"].get(camera)
            if frame is None and camera in _LOADER_CAMERA_NAMES:
                frame = sample["images"].get(_LOADER_CAMERA_NAMES[camera])
            image_mask[slot] = np.bool_(frame is not None)
            if frame is None:
                if slot == "base_0_rgb" or self.require_all_cameras:
                    raise ValueError(f"Missing RGB image for {slot}. Check pi05.cameras in train.yaml.")
                image[slot] = np.zeros((*IMAGE_RESOLUTION, 3), dtype=np.uint8)
            else:
                pixels = np.asarray(frame)
                if pixels.ndim == 3 and pixels.shape[0] == 3 and pixels.dtype != np.uint8:
                    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
                        raise ValueError(f"Expected float RGB pixels in [0, 1] for {slot}")
                    # OpenPI accepts HWC uint8 and scales it to [-1, 1] when constructing Observation.
                    pixels = np.rint(pixels.transpose(1, 2, 0) * 255).astype(np.uint8)
                if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
                    raise ValueError(f"Expected an RGB image for {slot}")
                image[slot] = pixels
        actions = np.asarray(sample["actions"], dtype=np.float32)
        if self.relative:
            actions = actions - self._joint_offset(sample[self.reference])
        state = self.state_normalizer.normalize(sample["state"])
        velocity = None
        if self.velocity_normalizer is not None:
            velocity = np.asarray(sample["velocity"], dtype=np.float32)[YAM_JOINTS]
            # Clipped so the rare velocities beyond the 1st-99th percentile land in the end bins, not outside them.
            velocity = np.clip(self.velocity_normalizer.normalize(velocity), -1.0, 1.0)
            if self.velocity_mode == "prompt":
                state = np.concatenate([state, velocity])
        out = self.transform({
            "state": state,
            "actions": self.action_normalizer.normalize(actions),
            "prompt": sample["instruction"] if "instruction" in sample else sample["prompt"],
            "image": image,
            "image_mask": image_mask,
        })
        if velocity is not None and self.velocity_mode == "encoder":
            padded = np.array(out["state"], dtype=np.float32)
            padded[14:26] = velocity
            out["state"] = padded
        return out

    def restore_actions(self, predictions, state=None, previous_action=None):
        """Return absolute robot commands.

        Relative policies need the state the prediction was made from, or the previous command for policies
        trained with action_reference: previous_command.
        """
        actions = self.action_normalizer.denormalize(predictions[..., : self.action_width])
        if not self.relative:
            return actions
        reference = previous_action if self.reference == "previous_action" else state
        if reference is None:
            raise ValueError(f"This policy predicts joint changes, so restore_actions needs the {self.reference}")
        return actions + self._joint_offset(reference)
