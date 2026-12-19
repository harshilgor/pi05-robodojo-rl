"""Stage 2 — Apply Stage 1 ``EnvironmentConfig`` into a simulator backend.

Offline: ``MockSceneBackend`` records / applies poses on ``MockRoboDojoBackend``.
On the VM: ``RoboDojoSceneBackend`` duck-types common RoboDojo / Isaac hooks
(``layout_manager``, ``robot_manager``, materials, lights, camera noise).

Training only — never used for official Stage 8 eval layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from stage01_environment_generation.apply_hints import STAGE2_APPLY_HINTS
from stage01_environment_generation.environment_config import EnvironmentConfig
from stage01_environment_generation.environment_validator import validate_scenario


@dataclass
class ApplyReport:
    """What was requested vs what the backend acknowledged."""

    ok: bool
    config_seed: int
    applied: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "config_seed": self.config_seed,
            "applied": list(self.applied),
            "skipped": list(self.skipped),
            "notes": list(self.notes),
        }


class SoftSkip(Exception):
    """Optional apply channel is unavailable on this backend."""


class SceneApplyBackend(Protocol):
    """Minimal surface Stage 2 needs from Isaac / RoboDojo / mock."""

    def set_object_pose(
        self,
        label: str,
        xy: tuple[float, float],
        yaw: float,
        *,
        env_idx: int = 0,
    ) -> None: ...

    def apply_robot_joint_delta(
        self, delta: tuple[float, ...], *, env_idx: int = 0
    ) -> None: ...

    def set_instruction(self, text: str, *, env_idx: int = 0) -> None: ...

    def set_block_friction(self, value: float, *, env_idx: int = 0) -> None: ...

    def set_block_mass(self, value: float, *, env_idx: int = 0) -> None: ...

    def set_light_intensity(self, value: float, *, env_idx: int = 0) -> None: ...

    def set_camera_noise_std(self, value: float, *, env_idx: int = 0) -> None: ...


class MockSceneBackend:
    """Applies configs onto ``MockRoboDojoBackend`` (or stands alone for tests)."""

    def __init__(self, sim: Any = None) -> None:
        self.sim = sim
        self.log: list[tuple[str, Any]] = []
        self.instruction: str = ""
        self.block_friction: float = 0.5
        self.block_mass: float = 0.1
        self.light_intensity: float = 1.0
        self.camera_noise_std: float = 0.0
        self.poses: dict[str, tuple[tuple[float, float], float]] = {}

    def set_object_pose(
        self,
        label: str,
        xy: tuple[float, float],
        yaw: float,
        *,
        env_idx: int = 0,
    ) -> None:
        del env_idx
        xy_t = (float(xy[0]), float(xy[1]))
        yaw_f = float(yaw)
        self.poses[label] = (xy_t, yaw_f)
        self.log.append(("set_object_pose", label, xy_t, yaw_f))
        if self.sim is not None:
            if label in ("t", "object", "block"):
                self.sim._block_xy = np.asarray(xy_t, dtype=np.float32)
                self.sim._block_yaw = yaw_f
            elif label in ("target_t", "target"):
                self.sim._target_xy = np.asarray(xy_t, dtype=np.float32)
                self.sim._target_yaw = yaw_f

    def apply_robot_joint_delta(
        self, delta: tuple[float, ...], *, env_idx: int = 0
    ) -> None:
        del env_idx
        d = tuple(float(x) for x in delta)
        self.log.append(("apply_robot_joint_delta", d))
        if self.sim is not None:
            base = np.asarray(self.sim._joints, dtype=np.float32)
            pad = np.zeros_like(base)
            n = min(len(d), pad.size)
            pad[:n] = np.asarray(d[:n], dtype=np.float32)
            self.sim._joints = base + pad

    def set_instruction(self, text: str, *, env_idx: int = 0) -> None:
        del env_idx
        self.instruction = str(text)
        self.log.append(("set_instruction", self.instruction))
        if self.sim is not None:
            self.sim._instruction = self.instruction

    def set_block_friction(self, value: float, *, env_idx: int = 0) -> None:
        del env_idx
        self.block_friction = float(value)
        self.log.append(("set_block_friction", self.block_friction))
        if self.sim is not None:
            self.sim._block_friction = self.block_friction

    def set_block_mass(self, value: float, *, env_idx: int = 0) -> None:
        del env_idx
        self.block_mass = float(value)
        self.log.append(("set_block_mass", self.block_mass))
        if self.sim is not None:
            self.sim._block_mass = self.block_mass

    def set_light_intensity(self, value: float, *, env_idx: int = 0) -> None:
        del env_idx
        self.light_intensity = float(value)
        self.log.append(("set_light_intensity", self.light_intensity))
        if self.sim is not None:
            self.sim._light_intensity = self.light_intensity

    def set_camera_noise_std(self, value: float, *, env_idx: int = 0) -> None:
        del env_idx
        self.camera_noise_std = float(value)
        self.log.append(("set_camera_noise_std", self.camera_noise_std))
        if self.sim is not None:
            self.sim._camera_noise_std = self.camera_noise_std


def _first_attr(root: Any, path: Sequence[str]) -> Any:
    cur = root
    for name in path:
        if cur is None or not hasattr(cur, name):
            return None
        cur = getattr(cur, name)
    return cur


def _call_first(candidates: Sequence[tuple[Any, str]], *args: Any, **kwargs: Any) -> Any:
    errors: list[str] = []
    for obj, method in candidates:
        if obj is None:
            continue
        fn = getattr(obj, method, None)
        if not callable(fn):
            continue
        try:
            return fn(*args, **kwargs)
        except TypeError:
            # Signature mismatch — try without kwargs.
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001 — collect then SoftSkip
                errors.append(f"{type(obj).__name__}.{method}: {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(obj).__name__}.{method}: {exc}")
    detail = "; ".join(errors) if errors else "no matching hook"
    raise SoftSkip(detail)


class RoboDojoSceneBackend:
    """Live Isaac / RoboDojo apply path (duck-typed).

    Required for a full apply: ``layout_manager`` pose setters and (ideally)
    ``robot_manager`` joint read/write. Physics / lights / camera are optional
    unless ``strict=True``.

    Expected hooks (tried in order; confirm names against your RoboDojo checkout):
      - ``eval_env.scene_manager.layout_manager.set_object_pose(label, pose, env_idx=)``
      - ``layout_manager.set_pose`` / ``set_object_xy_yaw``
      - ``robot_manager.get_joint_position`` / ``set_joint_position``
      - material / rigid-body friction & mass setters
      - light intensity / camera noise setters or env attributes
    """

    # Channels that may SoftSkip when strict=False.
    OPTIONAL_CHANNELS = frozenset(
        {"block_friction", "block_mass", "light_intensity", "camera_noise_std"}
    )

    def __init__(
        self,
        eval_env: Any,
        *,
        env_idx: int = 0,
        strict: bool = False,
        default_z: float = 0.0,
    ) -> None:
        self.eval_env = eval_env
        self.env_idx = int(env_idx)
        self.strict = bool(strict)
        self.default_z = float(default_z)
        self.log: list[tuple[str, Any]] = []
        self.instruction: str = ""

    @property
    def layout_manager(self) -> Any:
        return _first_attr(self.eval_env, ("scene_manager", "layout_manager")) or _first_attr(
            self.eval_env, ("layout_manager",)
        )

    @property
    def robot_manager(self) -> Any:
        return _first_attr(self.eval_env, ("robot_manager",)) or _first_attr(
            self.eval_env, ("scene_manager", "robot_manager")
        )

    def _idx(self, env_idx: int) -> int:
        return int(env_idx if env_idx else self.env_idx)

    def set_object_pose(
        self,
        label: str,
        xy: tuple[float, float],
        yaw: float,
        *,
        env_idx: int = 0,
    ) -> None:
        idx = self._idx(env_idx)
        xy_t = (float(xy[0]), float(xy[1]))
        yaw_f = float(yaw)
        pose6 = np.asarray(
            [xy_t[0], xy_t[1], self.default_z, 0.0, 0.0, yaw_f], dtype=np.float32
        )
        lm = self.layout_manager
        try:
            _call_first(
                [
                    (lm, "set_object_pose"),
                    (lm, "set_pose"),
                    (lm, "set_object_pose_batch"),
                ],
                label,
                pose6,
                env_idx=idx,
            )
        except SoftSkip:
            # Alternate (x, y, yaw) signatures.
            _call_first(
                [
                    (lm, "set_object_xy_yaw"),
                    (lm, "set_xy_yaw"),
                    (lm, "place_object"),
                ],
                label,
                xy_t[0],
                xy_t[1],
                yaw_f,
                env_idx=idx,
            )
        self.log.append(("set_object_pose", label, xy_t, yaw_f, idx))

    def apply_robot_joint_delta(
        self, delta: tuple[float, ...], *, env_idx: int = 0
    ) -> None:
        idx = self._idx(env_idx)
        d = np.asarray(delta, dtype=np.float32)
        rm = self.robot_manager
        if rm is None:
            raise SoftSkip("robot_manager missing")

        # Resolve arm name like RoboDojoAdapter.measure does.
        arm_name = None
        try:
            robot = rm.robot_list[0]
            arm_name = rm.process_name(robot.arm_name)
        except Exception:  # noqa: BLE001
            arm_name = getattr(rm, "default_arm_name", None) or "arm"

        joints = None
        for method in ("get_joint_position", "get_joint_pos", "get_qpos"):
            fn = getattr(rm, method, None)
            if not callable(fn):
                continue
            try:
                joints = np.asarray(fn(arm_name, env_idx=idx), dtype=np.float32)
                break
            except TypeError:
                try:
                    joints = np.asarray(fn(arm_name), dtype=np.float32)
                    break
                except Exception:  # noqa: BLE001
                    continue
            except Exception:  # noqa: BLE001
                continue
        if joints is None:
            raise SoftSkip("could not read joint positions")

        n = min(joints.size, d.size)
        new_joints = joints.copy()
        new_joints[:n] = joints[:n] + d[:n]

        _call_first(
            [
                (rm, "set_joint_position"),
                (rm, "set_joint_pos"),
                (rm, "set_qpos"),
                (rm, "write_joint_state"),
            ],
            arm_name,
            new_joints,
            env_idx=idx,
        )
        self.log.append(("apply_robot_joint_delta", tuple(float(x) for x in d), idx))

    def set_instruction(self, text: str, *, env_idx: int = 0) -> None:
        idx = self._idx(env_idx)
        self.instruction = str(text)
        # Prefer explicit hooks; fall back to stashing on the env.
        try:
            _call_first(
                [
                    (self.eval_env, "set_instruction"),
                    (self.eval_env, "set_language_goal"),
                    (getattr(self.eval_env, "task_env", None), "set_instruction"),
                ],
                self.instruction,
                env_idx=idx,
            )
        except SoftSkip:
            setattr(self.eval_env, "_pi05_instruction", self.instruction)
            setattr(self.eval_env, "instruction", self.instruction)
        self.log.append(("set_instruction", self.instruction, idx))

    def set_block_friction(self, value: float, *, env_idx: int = 0) -> None:
        idx = self._idx(env_idx)
        v = float(value)
        lm = self.layout_manager
        _call_first(
            [
                (lm, "set_object_friction"),
                (lm, "set_friction"),
                (self.eval_env, "set_block_friction"),
            ],
            "t",
            v,
            env_idx=idx,
        )
        self.log.append(("set_block_friction", v, idx))

    def set_block_mass(self, value: float, *, env_idx: int = 0) -> None:
        idx = self._idx(env_idx)
        v = float(value)
        lm = self.layout_manager
        _call_first(
            [
                (lm, "set_object_mass"),
                (lm, "set_mass"),
                (self.eval_env, "set_block_mass"),
            ],
            "t",
            v,
            env_idx=idx,
        )
        self.log.append(("set_block_mass", v, idx))

    def set_light_intensity(self, value: float, *, env_idx: int = 0) -> None:
        idx = self._idx(env_idx)
        v = float(value)
        lights = _first_attr(self.eval_env, ("scene_manager", "light_manager")) or getattr(
            self.eval_env, "light_manager", None
        )
        _call_first(
            [
                (lights, "set_intensity_scale"),
                (lights, "set_intensity"),
                (self.eval_env, "set_light_intensity"),
            ],
            v,
            env_idx=idx,
        )
        self.log.append(("set_light_intensity", v, idx))

    def set_camera_noise_std(self, value: float, *, env_idx: int = 0) -> None:
        idx = self._idx(env_idx)
        v = float(value)
        cams = _first_attr(self.eval_env, ("scene_manager", "camera_manager")) or getattr(
            self.eval_env, "camera_manager", None
        )
        try:
            _call_first(
                [
                    (cams, "set_noise_std"),
                    (cams, "set_camera_noise_std"),
                    (self.eval_env, "set_camera_noise_std"),
                ],
                v,
                env_idx=idx,
            )
        except SoftSkip:
            setattr(self.eval_env, "_camera_noise_std", v)
        self.log.append(("set_camera_noise_std", v, idx))


class SceneApplier:
    """Validate (optional) + push an EnvironmentConfig into a backend."""

    def __init__(
        self,
        backend: SceneApplyBackend,
        *,
        require_valid: bool = True,
        apply_physics: bool = True,
        apply_lighting: bool = True,
        apply_camera: bool = True,
        strict_optional: bool = False,
    ) -> None:
        self.backend = backend
        self.require_valid = require_valid
        self.apply_physics = apply_physics
        self.apply_lighting = apply_lighting
        self.apply_camera = apply_camera
        # If True, SoftSkip on optional channels fails the report.
        self.strict_optional = strict_optional or bool(
            getattr(backend, "strict", False)
        )

    def apply(
        self, config: EnvironmentConfig, *, env_idx: int = 0
    ) -> ApplyReport:
        report = ApplyReport(ok=True, config_seed=int(config.seed))

        if self.require_valid:
            result = validate_scenario(config)
            if not result.ok:
                report.ok = False
                report.notes.extend(result.reasons)
                return report

        steps: list[tuple[str, Any]] = [
            (
                "target_t_pose",
                lambda: self.backend.set_object_pose(
                    "target_t", config.target_xy, config.target_yaw, env_idx=env_idx
                ),
            ),
            (
                "t_pose",
                lambda: self.backend.set_object_pose(
                    "t", config.object_xy, config.object_yaw, env_idx=env_idx
                ),
            ),
            (
                "robot_joint_delta",
                lambda: self.backend.apply_robot_joint_delta(
                    config.robot_joint_delta, env_idx=env_idx
                ),
            ),
            (
                "instruction",
                lambda: self.backend.set_instruction(
                    config.instruction, env_idx=env_idx
                ),
            ),
        ]
        if self.apply_physics:
            steps.append(
                (
                    "block_friction",
                    lambda: self.backend.set_block_friction(
                        config.block_friction, env_idx=env_idx
                    ),
                )
            )
            steps.append(
                (
                    "block_mass",
                    lambda: self.backend.set_block_mass(
                        config.block_mass, env_idx=env_idx
                    ),
                )
            )
        else:
            report.skipped.extend(["block_friction", "block_mass"])

        if self.apply_lighting:
            steps.append(
                (
                    "light_intensity",
                    lambda: self.backend.set_light_intensity(
                        config.light_intensity, env_idx=env_idx
                    ),
                )
            )
        else:
            report.skipped.append("light_intensity")

        if self.apply_camera:
            steps.append(
                (
                    "camera_noise_std",
                    lambda: self.backend.set_camera_noise_std(
                        config.camera_noise_std, env_idx=env_idx
                    ),
                )
            )
        else:
            report.skipped.append("camera_noise_std")

        for name, fn in steps:
            optional = name in RoboDojoSceneBackend.OPTIONAL_CHANNELS
            try:
                fn()
                report.applied.append(name)
            except SoftSkip as exc:
                report.skipped.append(name)
                report.notes.append(f"soft_skip:{name}:{exc}")
                if optional and not self.strict_optional:
                    continue
                report.ok = False
                report.notes.append(f"required_channel_failed:{name}")
                return report
            except NotImplementedError as exc:
                report.ok = False
                report.notes.append(f"not_implemented:{name}:{exc}")
                return report
            except Exception as exc:  # noqa: BLE001
                report.ok = False
                report.notes.append(f"error:{name}:{type(exc).__name__}:{exc}")
                return report

        # Document Stage 1 → Stage 2 contract coverage.
        covered = set(report.applied) | set(report.skipped)
        hint_fields = set(STAGE2_APPLY_HINTS)
        # Map apply step names back to config fields roughly.
        report.notes.append(
            f"apply_hints_fields={len(hint_fields)}; steps_touched={sorted(covered)}"
        )
        return report
