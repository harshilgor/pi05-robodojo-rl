"""Gymnasium-like vector env façade aimed at RLinf / custom PPO loops.

RLinf's Isaac Lab example expects reset/step with terminated/truncated.
We expose the same shapes from :class:`PushTEnv` without importing RLinf
(so this package stays offline-testable). On the pod, wrap this in RLinf's
env worker config.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from rl_training.push_t_env import PushTEnv
from rl_training.policy_adapter import PolicyRolloutAdapter


@dataclass
class StepBatch:
    observations: list[Any]
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    infos: list[dict[str, Any]]


class RLinfPushTEnv:
    """Single- or multi-env adapter with RLinf-friendly method names."""

    def __init__(self, envs: Sequence[PushTEnv]) -> None:
        if not envs:
            raise ValueError("Need ≥1 PushTEnv")
        self.envs = list(envs)
        self.num_envs = len(self.envs)
        self._obs: list[Any] = [None] * self.num_envs
        self._infos: list[dict] = [{} for _ in range(self.num_envs)]

    def reset(
        self, seeds: Optional[Sequence[int]] = None
    ) -> tuple[list[Any], list[dict[str, Any]]]:
        seeds = list(seeds) if seeds is not None else [None] * self.num_envs
        if len(seeds) < self.num_envs:
            seeds = list(seeds) + [None] * (self.num_envs - len(seeds))
        obs_list = []
        info_list = []
        for i, env in enumerate(self.envs):
            obs, info = env.reset(seed=seeds[i])
            obs_list.append(obs)
            info_list.append(info)
        self._obs = obs_list
        self._infos = info_list
        return obs_list, info_list

    def step(self, actions: Sequence[Mapping[str, Any]]) -> StepBatch:
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")
        obs_out = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        infos = []
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            # Auto-reset finished envs so the vector loop stays alive.
            if not getattr(env, "_episode_active", True):
                seed = None
                outcome = self._infos[i].get("outcome") if self._infos[i] else None
                if outcome is not None and hasattr(outcome, "seed"):
                    seed = int(outcome.seed)
                obs, info = env.reset(seed=seed)
                self._obs[i] = obs
                self._infos[i] = info
            obs, reward, term, trunc, info = env.step(action)
            obs_out.append(obs)
            rewards[i] = reward
            terminated[i] = term
            truncated[i] = trunc
            infos.append(info)
        self._obs = obs_out
        self._infos = infos
        return StepBatch(obs_out, rewards, terminated, truncated, infos)

    def close(self) -> None:
        for env in self.envs:
            env.close()


def rollout_with_policy(
    env: RLinfPushTEnv,
    policy: PolicyRolloutAdapter,
    *,
    num_steps: int,
    seeds: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Collect a short on-policy buffer (for dry-run / PPO plumbing)."""
    obs_list, info_list = env.reset(seeds=seeds)
    policy.reset()
    buf: dict[str, Any] = {
        "rewards": [],
        "terminated": [],
        "truncated": [],
        "dones": [],
        "log_probs": [],
        "values": [],
        "actions": [],
        "infos": [],
    }
    for _ in range(num_steps):
        actions = []
        logps = []
        values = []
        for i in range(env.num_envs):
            if hasattr(policy.backend, "set_context"):
                policy.backend.set_context(info_list[i])
            act, meta = policy.act(obs_list[i], deterministic=False)
            actions.append(act)
            logps.append(meta.log_prob if meta.log_prob is not None else 0.0)
            values.append(0.0)
        batch = env.step(actions)
        obs_list, info_list = batch.observations, batch.infos
        dones = np.logical_or(batch.terminated, batch.truncated)
        buf["rewards"].append(batch.rewards.copy())
        buf["terminated"].append(batch.terminated.copy())
        buf["truncated"].append(batch.truncated.copy())
        buf["dones"].append(dones.astype(np.float32))
        buf["log_probs"].append(np.asarray(logps, dtype=np.float32))
        buf["values"].append(np.asarray(values, dtype=np.float32))
        buf["actions"].append(actions)
        buf["infos"].append(batch.infos)
    buf["rewards"] = np.stack(buf["rewards"])
    buf["terminated"] = np.stack(buf["terminated"])
    buf["truncated"] = np.stack(buf["truncated"])
    buf["dones"] = np.stack(buf["dones"])
    buf["log_probs"] = np.stack(buf["log_probs"])
    buf["values"] = np.stack(buf["values"])
    return buf
