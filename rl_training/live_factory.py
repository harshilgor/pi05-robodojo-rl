"""Factories for live Isaac/RoboDojo envs and mock fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

import numpy as np


class EnvLike(Protocol):
    def reset(self, *, seed: Optional[int] = None) -> tuple[dict[str, Any], dict]: ...

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict]: ...

    def close(self) -> None: ...


@dataclass
class LiveEnvConfig:
    task: str = "push_t"
    backend: str = "mock"  # mock | robodojo | isaac
    max_episode_steps: int = 200
    seed: int = 0
    scene_hint: Optional[dict[str, Any]] = None
    reward_kind: str = "dense_push_t"
    extra: dict[str, Any] = field(default_factory=dict)


class MockPushTEnv:
    """Lightweight Push-T dynamics for offline RL loop testing."""

    def __init__(self, config: LiveEnvConfig) -> None:
        self.config = config
        self.max_steps = config.max_episode_steps
        self.rng = np.random.default_rng(config.seed)
        self._t = 0
        self._block = np.zeros(2, dtype=np.float32)
        self._goal = np.array([0.4, 0.0], dtype=np.float32)
        self._eef = np.array([0.0, 0.0, 0.1], dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None) -> tuple[dict[str, Any], dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._t = 0
        self._block = self.rng.uniform(-0.2, 0.2, size=2).astype(np.float32)
        self._goal = np.array([0.4, 0.0], dtype=np.float32)
        self._eef = np.array([0.0, 0.0, 0.1], dtype=np.float32)
        return self._obs(), {"seed": seed if seed is not None else self.config.seed}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict]:
        a = self._as_vec(action)
        self._eef[:2] = self._eef[:2] + 0.05 * a[:2]
        # Push if close
        if np.linalg.norm(self._eef[:2] - self._block) < 0.08:
            self._block = self._block + 0.04 * a[:2]
        self._t += 1
        dist = float(np.linalg.norm(self._block - self._goal))
        reward = -dist
        terminated = dist < 0.05
        truncated = self._t >= self.max_steps
        info = {"distance": dist, "success": terminated}
        return self._obs(), reward, terminated, truncated, info

    def close(self) -> None:
        return None

    def _obs(self) -> dict[str, Any]:
        return {
            "eef_pos": self._eef.copy(),
            "block_pos": np.array([self._block[0], self._block[1], 0.0], dtype=np.float32),
            "goal_pos": np.array([self._goal[0], self._goal[1], 0.0], dtype=np.float32),
            "block_yaw": np.array([0.0], dtype=np.float32),
            "goal_yaw": np.array([0.0], dtype=np.float32),
            "state": np.concatenate([self._eef, self._block, self._goal]).astype(np.float32),
        }

    @staticmethod
    def _as_vec(action: Any) -> np.ndarray:
        if isinstance(action, dict):
            if "vector" in action:
                return np.asarray(action["vector"], dtype=np.float32).ravel()
            ee = np.asarray(action.get("ee_delta", [0, 0, 0]), dtype=np.float32).ravel()
            g = np.asarray([action.get("gripper", 0.0)], dtype=np.float32)
            return np.concatenate([ee, g])
        return np.asarray(action, dtype=np.float32).ravel()


def try_make_robodojo_env(config: LiveEnvConfig) -> EnvLike:
    """Attempt to construct a RoboDojo/Isaac env; raise if unavailable."""
    try:
        # Duck-typed import path used on GPU hosts with RoboDojo installed.
        from robodojo.envs import make_env  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "RoboDojo not installed. Use backend='mock' offline, or install RoboDojo "
            "on the Isaac/Lab host."
        ) from exc
    env = make_env(
        config.task,
        seed=config.seed,
        max_episode_steps=config.max_episode_steps,
        **config.extra,
    )
    return env


def make_env(config: Optional[LiveEnvConfig] = None) -> EnvLike:
    config = config or LiveEnvConfig()
    kind = config.backend.lower()
    if kind in ("mock", "offline"):
        return MockPushTEnv(config)
    if kind in ("robodojo", "isaac", "live"):
        return try_make_robodojo_env(config)
    raise ValueError(f"Unknown env backend: {config.backend}")


def make_vec_envs(
    n: int,
    config: Optional[LiveEnvConfig] = None,
    *,
    seed_offset: int = 0,
) -> list[EnvLike]:
    config = config or LiveEnvConfig()
    envs: list[EnvLike] = []
    for i in range(n):
        cfg = LiveEnvConfig(
            task=config.task,
            backend=config.backend,
            max_episode_steps=config.max_episode_steps,
            seed=config.seed + seed_offset + i,
            scene_hint=config.scene_hint,
            reward_kind=config.reward_kind,
            extra=dict(config.extra),
        )
        envs.append(make_env(cfg))
    return envs


EnvFactory = Callable[[LiveEnvConfig], EnvLike]
