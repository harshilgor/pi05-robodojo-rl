"""Stage 1 — Environment generation: configuration schema.

Defines the typed training-scene schema for Push T (and later tasks).
This module does not sample scenarios or talk to Isaac Sim.

How knobs work
--------------
1. ``DifficultySpec`` holds *ranges* (what is allowed at easy/medium/hard).
2. ``EnvironmentGenerator`` samples one concrete value per knob into
   ``EnvironmentConfig`` (seeded, reproducible).
3. Stage 2 (RoboDojo adapter) must *apply* those values in Isaac. Until
   that wiring exists, pose + instruction still matter for logging/SFT;
   physics/lighting/camera fields are stored for the apply path.

Training configs here are separate from official RoboDojo task YAML used
by Stage 8 evaluation — those stay untouched.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2
NUM_ARM_JOINTS = 7


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def _require_range(name: str, pair: tuple[float, float]) -> None:
    if len(pair) != 2:
        raise ValueError(f"{name} must be a (low, high) pair")
    low, high = float(pair[0]), float(pair[1])
    _require_finite(f"{name}[0]", low)
    _require_finite(f"{name}[1]", high)
    if low > high:
        raise ValueError(f"{name} low must be <= high, got {pair!r}")


def _require_non_negative(name: str, value: float) -> None:
    _require_finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass(frozen=True)
class DifficultySpec:
    """Allowed sampling ranges at one difficulty level.

    Positions / lengths are meters; yaw is radians; joint jitter is radians
    (or the robot's joint units); mass is kg; friction is unitless PhysX-style;
    light_intensity is a relative scale (1.0 = nominal); camera_noise_std is
    relative image noise strength (0 = clean).
    """

    # --- pose (already used) ---
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    yaw_range: tuple[float, float]
    target_x_range: tuple[float, float]
    target_y_range: tuple[float, float]
    target_yaw_range: tuple[float, float]

    # --- new knobs (Stage 2 applies these in sim) ---
    robot_joint_jitter_range: tuple[float, float] = (0.0, 0.0)
    block_friction_range: tuple[float, float] = (0.5, 0.5)
    block_mass_range: tuple[float, float] = (0.1, 0.1)
    light_intensity_range: tuple[float, float] = (1.0, 1.0)
    camera_noise_std_range: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in (
            "x_range",
            "y_range",
            "yaw_range",
            "target_x_range",
            "target_y_range",
            "target_yaw_range",
            "robot_joint_jitter_range",
            "block_friction_range",
            "block_mass_range",
            "light_intensity_range",
            "camera_noise_std_range",
        ):
            _require_range(name, getattr(self, name))
        # Physical / sensor knobs should not go negative.
        for name in (
            "robot_joint_jitter_range",
            "block_friction_range",
            "block_mass_range",
            "light_intensity_range",
            "camera_noise_std_range",
        ):
            low, high = getattr(self, name)
            if low < 0 or high < 0:
                raise ValueError(f"{name} values must be >= 0, got {(low, high)!r}")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            data[f.name] = list(val) if isinstance(val, tuple) else val
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DifficultySpec:
        payload: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            raw = data[f.name]
            payload[f.name] = tuple(raw) if isinstance(raw, list) else raw
        return cls(**payload)


DEFAULT_INSTRUCTION = (
    "Push the T-shaped block to align it precisely with the gray T-shaped pad."
)

# Paraphrases for language robustness. Easy can stay on the default only.
INSTRUCTION_VARIANTS: tuple[str, ...] = (
    DEFAULT_INSTRUCTION,
    "Align the T-shaped block with the gray T-shaped pad.",
    "Push the T block so it matches the target T pose.",
    "Move the T object onto the gray target outline.",
    "Slide the T-block until it is flush with the target pad.",
)


@dataclass(frozen=True)
class EnvironmentConfig:
    """One concrete training-scene instance (not a range of possibilities)."""

    seed: int
    difficulty: DifficultyLevel
    object_xy: tuple[float, float]
    object_yaw: float
    target_xy: tuple[float, float]
    target_yaw: float
    # Additive deltas from the robot's nominal home joints (length NUM_ARM_JOINTS).
    robot_joint_delta: tuple[float, ...] = (0.0,) * NUM_ARM_JOINTS
    block_friction: float = 0.5
    block_mass: float = 0.1
    light_intensity: float = 1.0
    camera_noise_std: float = 0.0
    schema_version: int = SCHEMA_VERSION
    task: str = "push_T"
    split: str = "train"
    instruction: str = DEFAULT_INSTRUCTION

    def __post_init__(self) -> None:
        if self.schema_version < 1:
            raise ValueError("schema_version must be >= 1")
        if self.task != "push_T":
            raise ValueError(f"unsupported task: {self.task!r}")
        if self.split != "train":
            raise ValueError(
                f"Stage 1 only supports split='train', got {self.split!r}"
            )
        if not isinstance(self.difficulty, DifficultyLevel):
            raise TypeError("difficulty must be a DifficultyLevel")

        _require_finite("object_yaw", float(self.object_yaw))
        _require_finite("target_yaw", float(self.target_yaw))
        for name, xy in (("object_xy", self.object_xy), ("target_xy", self.target_xy)):
            if len(xy) != 2:
                raise ValueError(f"{name} must have length 2")
            _require_finite(f"{name}[0]", float(xy[0]))
            _require_finite(f"{name}[1]", float(xy[1]))

        if len(self.robot_joint_delta) != NUM_ARM_JOINTS:
            raise ValueError(
                f"robot_joint_delta must have length {NUM_ARM_JOINTS}, "
                f"got {len(self.robot_joint_delta)}"
            )
        for i, v in enumerate(self.robot_joint_delta):
            _require_finite(f"robot_joint_delta[{i}]", float(v))

        _require_non_negative("block_friction", float(self.block_friction))
        _require_non_negative("block_mass", float(self.block_mass))
        _require_non_negative("light_intensity", float(self.light_intensity))
        _require_non_negative("camera_noise_std", float(self.camera_noise_std))

        if not str(self.instruction).strip():
            raise ValueError("instruction must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["difficulty"] = self.difficulty.value
        data["robot_joint_delta"] = list(self.robot_joint_delta)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvironmentConfig:
        """Load a config; fills defaults for older schema_version == 1 payloads."""
        payload = dict(data)
        payload["difficulty"] = DifficultyLevel(payload["difficulty"])
        payload["object_xy"] = tuple(payload["object_xy"])
        payload["target_xy"] = tuple(payload["target_xy"])

        defaults = {
            "robot_joint_delta": (0.0,) * NUM_ARM_JOINTS,
            "block_friction": 0.5,
            "block_mass": 0.1,
            "light_intensity": 1.0,
            "camera_noise_std": 0.0,
            "schema_version": SCHEMA_VERSION,
        }
        for key, default in defaults.items():
            if key not in payload:
                payload[key] = default

        payload["robot_joint_delta"] = tuple(payload["robot_joint_delta"])
        # Drop unknown keys so older/newer extras don't break construction.
        allowed = {f.name for f in fields(cls)}
        payload = {k: v for k, v in payload.items() if k in allowed}
        return cls(**payload)


def save_config(cfg: EnvironmentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_config(path: str | Path) -> EnvironmentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return EnvironmentConfig.from_dict(raw)
