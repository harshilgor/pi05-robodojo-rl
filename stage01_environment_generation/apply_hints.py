"""Stage 2 apply contract for Stage 1 configs (documentation as data).

Stage 1 only *samples* these fields. Stage 2 / RoboDojoSceneBackend must apply
them in Isaac. This map is the checklist for that wiring — not executable sim code.
"""

from __future__ import annotations

from typing import Any

# Each entry: EnvironmentConfig field → where it should land in RoboDojo / Isaac.
STAGE2_APPLY_HINTS: dict[str, dict[str, Any]] = {
    "object_xy": {
        "robodojo_label": "t",
        "channel": "pose",
        "notes": "Set T-block world XY on the table plane.",
    },
    "object_yaw": {
        "robodojo_label": "t",
        "channel": "pose",
        "notes": "Set T-block yaw (radians).",
    },
    "target_xy": {
        "robodojo_label": "target_t",
        "channel": "pose",
        "notes": "Set target pad XY.",
    },
    "target_yaw": {
        "robodojo_label": "target_t",
        "channel": "pose",
        "notes": "Set target pad yaw (radians).",
    },
    "robot_joint_delta": {
        "robodojo_label": "robot",
        "channel": "joints",
        "notes": "Add to nominal 7-DoF home joints before episode start.",
    },
    "block_friction": {
        "robodojo_label": "t",
        "channel": "physics",
        "notes": "PhysX-style friction scalar on the T block.",
    },
    "block_mass": {
        "robodojo_label": "t",
        "channel": "physics",
        "notes": "Block mass in kg.",
    },
    "light_intensity": {
        "robodojo_label": "lights",
        "channel": "rendering",
        "notes": "Relative light intensity (1.0 = nominal).",
    },
    "camera_noise_std": {
        "robodojo_label": "cameras",
        "channel": "sensors",
        "notes": "Relative RGB noise strength (0 = clean).",
    },
    "instruction": {
        "robodojo_label": "language",
        "channel": "prompt",
        "notes": "Language goal string for π0.5 / logging.",
    },
}


def apply_checklist() -> list[str]:
    """Ordered field names Stage 2 must implement."""
    return list(STAGE2_APPLY_HINTS.keys())
