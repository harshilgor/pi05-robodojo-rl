"""π0.5 policy backends: mock (local) and OpenPI websocket client."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import numpy as np


@dataclass
class PolicyAction:
    action: dict[str, Any]
    action_vector: np.ndarray
    log_prob: float
    value: float
    info: dict[str, Any]


class PolicyBackend(Protocol):
    def reset(self) -> None: ...

    def act(self, observation: dict[str, Any], *, deterministic: bool = False) -> PolicyAction: ...

    def value(self, observation: dict[str, Any]) -> float: ...

    def log_prob(self, observation: dict[str, Any], action_vector: np.ndarray) -> float: ...


def _obs_vector(observation: dict[str, Any], dim: int = 16) -> np.ndarray:
    """Pack common Push-T / RoboDojo keys into a fixed vector."""
    vec = np.zeros(dim, dtype=np.float32)
    keys = (
        "eef_pos",
        "eef_quat",
        "block_pos",
        "block_yaw",
        "goal_pos",
        "goal_yaw",
        "joint_pos",
    )
    offset = 0
    for key in keys:
        if key not in observation:
            continue
        arr = np.asarray(observation[key], dtype=np.float32).ravel()
        n = min(len(arr), dim - offset)
        if n <= 0:
            break
        vec[offset : offset + n] = arr[:n]
        offset += n
    if offset == 0 and "state" in observation:
        arr = np.asarray(observation["state"], dtype=np.float32).ravel()
        n = min(len(arr), dim)
        vec[:n] = arr[:n]
    return vec


class MockPi05Backend:
    """Deterministic-ish mock π0.5 with Gaussian noise and analytic log_prob."""

    def __init__(
        self,
        act_dim: int = 7,
        obs_dim: int = 16,
        seed: int = 0,
        *,
        noise_std: float = 0.15,
    ) -> None:
        self.act_dim = act_dim
        self.obs_dim = obs_dim
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)
        self._step = 0
        # Lightweight linear mean: a = W x
        self._w = self.rng.normal(0, 0.05, size=(obs_dim, act_dim)).astype(np.float32)
        self._b = np.zeros(act_dim, dtype=np.float32)

    def reset(self) -> None:
        self._step = 0

    def _mean(self, observation: dict[str, Any]) -> np.ndarray:
        x = _obs_vector(observation, self.obs_dim)
        return (x @ self._w + self._b).astype(np.float32)

    def _value_from_obs(self, observation: dict[str, Any]) -> float:
        x = _obs_vector(observation, self.obs_dim)
        # Heuristic: closer block/goal features → higher value
        return float(-np.linalg.norm(x[:3]) * 0.1)

    def act(
        self,
        observation: dict[str, Any],
        *,
        deterministic: bool = False,
    ) -> PolicyAction:
        mu = self._mean(observation)
        if deterministic:
            a = mu
        else:
            a = mu + self.rng.normal(0, self.noise_std, size=self.act_dim).astype(np.float32)
        lp = self._log_prob_vec(mu, a)
        v = self._value_from_obs(observation)
        self._step += 1
        action = {
            "ee_delta": a[:3].tolist() if self.act_dim >= 3 else a.tolist(),
            "gripper": float(a[-1]) if self.act_dim >= 1 else 0.0,
            "vector": a.tolist(),
        }
        return PolicyAction(
            action=action,
            action_vector=a,
            log_prob=float(lp),
            value=v,
            info={"backend": "mock_pi05", "step": self._step},
        )

    def value(self, observation: dict[str, Any]) -> float:
        return self._value_from_obs(observation)

    def log_prob(self, observation: dict[str, Any], action_vector: np.ndarray) -> float:
        mu = self._mean(observation)
        return float(self._log_prob_vec(mu, np.asarray(action_vector, dtype=np.float32)))

    def _log_prob_vec(self, mu: np.ndarray, a: np.ndarray) -> float:
        var = self.noise_std**2
        return float(
            -0.5
            * (
                np.sum((a - mu) ** 2) / var
                + self.act_dim * np.log(2.0 * np.pi * var)
            )
        )


class OpenPIClientBackend:
    """Thin client around an OpenPI / π0.5 websocket or HTTP policy server.

    Requires ``openpi-client`` (or a compatible ``PolicyClient``) on the
    training host. Falls back to raising ``ImportError`` with install hints.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        act_dim: int = 7,
        *,
        default_prompt: str = "push the T block to the goal",
    ) -> None:
        self.host = host
        self.port = port
        self.act_dim = act_dim
        self.default_prompt = default_prompt
        self._client = None
        self._connect()

    def _connect(self) -> None:
        try:
            from openpi_client import websocket_client_policy  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "OpenPI client not installed. On the GPU host run: "
                "pip install openpi-client  (or clone physical-intelligence/openpi)"
            ) from exc
        self._client = websocket_client_policy.WebsocketClientPolicy(
            host=self.host,
            port=self.port,
        )

    def reset(self) -> None:
        # Stateless HTTP/WS policies typically need no reset; keep hook for API parity.
        return None

    def act(
        self,
        observation: dict[str, Any],
        *,
        deterministic: bool = False,
    ) -> PolicyAction:
        assert self._client is not None
        obs = dict(observation)
        if "prompt" not in obs:
            obs["prompt"] = self.default_prompt
        result = self._client.infer(obs)
        # OpenPI returns {"actions": array} or similar; normalize.
        if isinstance(result, dict):
            raw = result.get("actions", result.get("action", result))
        else:
            raw = result
        arr = np.asarray(raw, dtype=np.float32).ravel()
        if arr.size > self.act_dim:
            arr = arr[: self.act_dim]
        elif arr.size < self.act_dim:
            pad = np.zeros(self.act_dim, dtype=np.float32)
            pad[: arr.size] = arr
            arr = pad
        # OpenPI does not always expose log_prob; use a stub based on action norm.
        lp = float(-0.5 * np.sum(arr**2))
        v = 0.0
        action = {
            "ee_delta": arr[:3].tolist(),
            "gripper": float(arr[-1]),
            "vector": arr.tolist(),
            "raw": result if isinstance(result, dict) else {"actions": arr.tolist()},
        }
        return PolicyAction(
            action=action,
            action_vector=arr,
            log_prob=lp,
            value=v,
            info={"backend": "openpi", "host": self.host, "port": self.port},
        )

    def value(self, observation: dict[str, Any]) -> float:
        return 0.0

    def log_prob(self, observation: dict[str, Any], action_vector: np.ndarray) -> float:
        a = np.asarray(action_vector, dtype=np.float32)
        return float(-0.5 * np.sum(a**2))


class GaussianPolicyBackend:
    """Wrap ``GaussianActorCritic`` as a PolicyBackend for live rollouts."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def reset(self) -> None:
        return None

    def act(
        self,
        observation: dict[str, Any],
        *,
        deterministic: bool = False,
    ) -> PolicyAction:
        from rl_training.gaussian_policy import GaussianActorCritic

        assert isinstance(self.policy, GaussianActorCritic)
        x = _obs_vector(observation, self.policy.obs_dim)
        a, lp, v = self.policy.act(x, deterministic=deterministic)
        a = np.asarray(a, dtype=np.float32).ravel()
        return PolicyAction(
            action={"vector": a.tolist(), "ee_delta": a[:3].tolist(), "gripper": float(a[-1])},
            action_vector=a,
            log_prob=float(lp),
            value=float(v),
            info={"backend": "gaussian"},
        )

    def value(self, observation: dict[str, Any]) -> float:
        x = _obs_vector(observation, self.policy.obs_dim)
        return float(self.policy.value(x).ravel()[0])

    def log_prob(self, observation: dict[str, Any], action_vector: np.ndarray) -> float:
        x = _obs_vector(observation, self.policy.obs_dim)
        return float(self.policy.log_prob(x, action_vector).ravel()[0])


def make_policy_backend(
    kind: str = "mock",
    *,
    seed: int = 0,
    act_dim: int = 7,
    host: str = "127.0.0.1",
    port: int = 8000,
    policy: Any = None,
) -> PolicyBackend:
    kind = kind.lower()
    if kind in ("mock", "mock_pi05"):
        return MockPi05Backend(act_dim=act_dim, seed=seed)
    if kind in ("openpi", "pi05", "live"):
        return OpenPIClientBackend(host=host, port=port, act_dim=act_dim)
    if kind in ("gaussian", "ppo"):
        if policy is None:
            from rl_training.gaussian_policy import GaussianActorCritic

            policy = GaussianActorCritic(obs_dim=16, act_dim=act_dim, seed=seed)
        return GaussianPolicyBackend(policy)
    raise ValueError(f"Unknown policy backend kind: {kind}")


def fingerprint_policy(backend: PolicyBackend) -> str:
    name = type(backend).__name__
    raw = f"{name}:{getattr(backend, 'act_dim', '?')}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]
