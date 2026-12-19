"""Generalized Advantage Estimation (GAE-λ)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    last_value: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute advantages and returns.

    Arrays are shaped ``(T, N)`` for T steps and N envs.
    ``dones`` is True when an episode ended (terminated | truncated).
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    if rewards.ndim == 1:
        rewards = rewards[:, None]
        values = values[:, None]
        dones = dones[:, None]

    t_steps, n_envs = rewards.shape
    if last_value is None:
        last_value = np.zeros(n_envs, dtype=np.float64)
    else:
        last_value = np.asarray(last_value, dtype=np.float64).reshape(n_envs)

    advantages = np.zeros_like(rewards)
    last_gae = np.zeros(n_envs, dtype=np.float64)
    next_values = last_value
    for t in reversed(range(t_steps)):
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * mask - values[t]
        last_gae = delta + gamma * gae_lambda * mask * last_gae
        advantages[t] = last_gae
        next_values = values[t]

    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def normalize_advantages(advantages: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    adv = np.asarray(advantages, dtype=np.float64)
    return ((adv - adv.mean()) / (adv.std() + eps)).astype(np.float32)
