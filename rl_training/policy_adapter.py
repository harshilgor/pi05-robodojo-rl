"""π0.5 / OpenPI policy ↔ RoboDojo action bridge (offline-ready).

On the pod, swap ``MockPi05Policy`` for a real client that talks to the
XPolicyLab policy server. Keep the same ``act()`` contract so collection
and RLinf wiring do not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

import numpy as np


@dataclass
class PolicyActInfo:
    """Metadata required later for online PPO/GRPO on flow policies."""

    deterministic: bool = True
    action_dim: int = 7
    chunk_size: int = 1
    log_prob: Optional[float] = None
    entropy: Optional[float] = None
    # Flow / diffusion sampling leftovers (filled by real π0.5 sampler later)
    flow_latent: Optional[Any] = None
    raw_action: Optional[Any] = None
    latency_s: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)


class PolicyBackend(Protocol):
    def reset(self) -> None: ...

    def act(
        self, obs: Mapping[str, Any], *, deterministic: bool = False
    ) -> tuple[dict[str, Any], PolicyActInfo]: ...


class PolicyRolloutAdapter:
    """Normalize policy outputs into RoboDojo-shaped action dicts."""

    def __init__(
        self,
        backend: PolicyBackend,
        *,
        arm_key: str = "left_arm",
        gripper_key: str = "left_gripper",
        action_type: str = "joint",
        joint_dim: int = 7,
        clip: float = 1.0,
    ) -> None:
        self.backend = backend
        self.arm_key = arm_key
        self.gripper_key = gripper_key
        self.action_type = action_type
        self.joint_dim = joint_dim
        self.clip = clip

    def reset(self) -> None:
        self.backend.reset()

    def act(
        self, obs: Mapping[str, Any], *, deterministic: bool = False
    ) -> tuple[dict[str, Any], PolicyActInfo]:
        raw, info = self.backend.act(obs, deterministic=deterministic)
        env_action = self.action_to_env(raw)
        info.raw_action = raw
        return env_action, info

    def action_to_env(self, raw_action: Any) -> dict[str, Any]:
        """Map tensors / lists / partial dicts → RoboDojo action dict."""
        if isinstance(raw_action, Mapping) and self.arm_key in raw_action:
            out = dict(raw_action)
            joints = np.asarray(out[self.arm_key], dtype=np.float32).reshape(-1)
            joints = np.clip(joints, -self.clip, self.clip)
            out[self.arm_key] = joints.tolist()
            if self.gripper_key not in out:
                out[self.gripper_key] = [0.0]
            return out

        vec = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        joints = np.zeros(self.joint_dim, dtype=np.float32)
        n = min(self.joint_dim, vec.size)
        joints[:n] = np.clip(vec[:n], -self.clip, self.clip)
        gripper = float(vec[self.joint_dim]) if vec.size > self.joint_dim else 0.0
        gripper = float(np.clip(gripper, 0.0, 1.0))
        return {
            self.arm_key: joints.tolist(),
            self.gripper_key: [gripper],
        }


class MockPi05Policy:
    """Heuristic policy for offline pipeline tests (no GPU / no server).

    Uses T-block pose from ``info`` when available via ``set_context``, else
    emits small joint noise so the mock env still advances. Also exposes
    analytic Gaussian ``log_prob`` when noise is applied.
    """

    def __init__(self, joint_dim: int = 7, seed: int = 0, noise_std: float = 0.01) -> None:
        self.joint_dim = joint_dim
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self._context: dict[str, Any] = {}

    def reset(self) -> None:
        self._step = 0
        self._context = {}

    def set_context(self, info: Mapping[str, Any]) -> None:
        self._context = dict(info)

    def act(
        self, obs: Mapping[str, Any], *, deterministic: bool = False
    ) -> tuple[dict[str, Any], PolicyActInfo]:
        del obs
        self._step += 1
        sim = self._context.get("sim_state") or {}
        block = np.asarray(sim.get("block_xy", [0.1, 0.0]), dtype=np.float64)
        target = np.asarray(sim.get("target_xy", [0.0, 0.0]), dtype=np.float64)
        delta = target - block
        n = float(np.linalg.norm(delta)) + 1e-8
        step_xy = (0.025 * delta / n).astype(np.float32)
        yaw_err = float(sim.get("yaw_error", 0.0))
        dyaw = float(-0.08 * np.sign(yaw_err + 1e-9))
        mu = np.zeros(self.joint_dim, dtype=np.float32)
        if deterministic or self.noise_std <= 0:
            joints = mu
            log_prob = 0.0
            entropy = 0.0
        else:
            noise = self._rng.normal(0, self.noise_std, size=self.joint_dim).astype(np.float32)
            joints = mu + noise
            var = self.noise_std**2
            log_prob = float(
                -0.5
                * (
                    np.sum(noise**2) / var
                    + self.joint_dim * np.log(2.0 * np.pi * var)
                )
            )
            entropy = float(
                0.5 * self.joint_dim * (1.0 + np.log(2.0 * np.pi * var))
            )
        action = {
            "left_arm": joints.tolist(),
            "left_gripper": [0.0],
            # Mock backend extras consumed by MockRoboDojoBackend
            "delta_xy": step_xy.tolist(),
            "delta_yaw": dyaw,
        }
        info = PolicyActInfo(
            deterministic=deterministic,
            action_dim=self.joint_dim,
            chunk_size=1,
            log_prob=log_prob,
            entropy=entropy,
        )
        return action, info


class Pi05ClientPolicyBackend:
    """Adapt ``rl_training.pi05_client`` backends to the RolloutAdapter contract."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def reset(self) -> None:
        self.backend.reset()

    def act(
        self, obs: Mapping[str, Any], *, deterministic: bool = False
    ) -> tuple[dict[str, Any], PolicyActInfo]:
        pa = self.backend.act(dict(obs), deterministic=deterministic)
        info = PolicyActInfo(
            deterministic=deterministic,
            action_dim=int(pa.action_vector.size),
            chunk_size=1,
            log_prob=float(pa.log_prob),
            entropy=None,
            raw_action=pa.action,
            extras=dict(pa.info),
        )
        return pa.action, info



class ScriptedTowardGoalPolicy(MockPi05Policy):
    """Alias with deterministic=True default for clean demo collection."""

    def act(self, obs, *, deterministic: bool = True):
        return super().act(obs, deterministic=deterministic)
