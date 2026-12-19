"""Clipped PPO and GRPO updates for a Gaussian actor-critic.

This is the in-repo trainer used for offline/mock RL and as a reference loop
before swapping the actor for a real π0.5 sampler on the GPU host.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from rl_training.gae import compute_gae, normalize_advantages
from rl_training.gaussian_policy import GaussianActorCritic


@dataclass
class PPOConfig:
    clip_range: float = 0.2
    learning_rate: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    update_epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    normalize_adv: bool = True


@dataclass
class PPOUpdateStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clipfrac: float
    explained_variance: float


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    var_y = np.var(y_true)
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


class PPOTrainer:
    def __init__(
        self,
        policy: GaussianActorCritic,
        config: Optional[PPOConfig] = None,
    ) -> None:
        self.policy = policy
        self.config = config or PPOConfig()

    def update_from_rollout(self, buf: dict[str, Any]) -> PPOUpdateStats:
        rewards = np.asarray(buf["rewards"], dtype=np.float32)
        values = np.asarray(buf["values"], dtype=np.float32)
        dones = np.asarray(buf["dones"], dtype=np.float32)
        old_logp = np.asarray(buf["log_probs"], dtype=np.float32)
        obs = np.asarray(buf["observations"], dtype=np.float32)
        actions = np.asarray(buf["action_vectors"], dtype=np.float32)

        last_value = buf.get("last_values")
        advantages, returns = compute_gae(
            rewards,
            values,
            dones,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            last_value=last_value,
        )
        if self.config.normalize_adv:
            advantages = normalize_advantages(advantages)

        # Flatten (T, N, ...) → (T*N, ...)
        t_steps, n_envs = rewards.shape
        flat_obs = obs.reshape(t_steps * n_envs, -1)
        flat_act = actions.reshape(t_steps * n_envs, -1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)
        flat_old_logp = old_logp.reshape(-1)
        flat_old_val = values.reshape(-1)

        stats_acc = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clipfrac": [],
        }
        n = flat_obs.shape[0]
        mb = max(1, min(self.config.minibatch_size, n))
        idx = np.arange(n)

        for _ in range(self.config.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, mb):
                batch = idx[start : start + mb]
                out = self.policy.ppo_step(
                    flat_obs[batch],
                    flat_act[batch],
                    flat_old_logp[batch],
                    flat_adv[batch],
                    flat_ret[batch],
                    clip_range=self.config.clip_range,
                    learning_rate=self.config.learning_rate,
                    value_coef=self.config.value_coef,
                    entropy_coef=self.config.entropy_coef,
                    max_grad_norm=self.config.max_grad_norm,
                )
                for k, v in out.items():
                    stats_acc[k].append(v)

        return PPOUpdateStats(
            policy_loss=float(np.mean(stats_acc["policy_loss"])),
            value_loss=float(np.mean(stats_acc["value_loss"])),
            entropy=float(np.mean(stats_acc["entropy"])),
            approx_kl=float(np.mean(stats_acc["approx_kl"])),
            clipfrac=float(np.mean(stats_acc["clipfrac"])),
            explained_variance=explained_variance(flat_old_val, flat_ret),
        )


class GRPOTrainer(PPOTrainer):
    """Group Relative Policy Optimization-style advantage normalization.

    Advantages are re-centered per time-step group (across envs) before the
    clipped surrogate — a lightweight GRPO-inspired variant that needs no
    separate critic target redesign.
    """

    def update_from_rollout(self, buf: dict[str, Any]) -> PPOUpdateStats:
        rewards = np.asarray(buf["rewards"], dtype=np.float32)
        values = np.asarray(buf["values"], dtype=np.float32)
        dones = np.asarray(buf["dones"], dtype=np.float32)
        advantages, returns = compute_gae(
            rewards,
            values,
            dones,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            last_value=buf.get("last_values"),
        )
        # Relative within each timestep across envs.
        mean_t = advantages.mean(axis=1, keepdims=True)
        std_t = advantages.std(axis=1, keepdims=True) + 1e-8
        buf = dict(buf)
        buf["_grpo_advantages"] = ((advantages - mean_t) / std_t).astype(np.float32)
        buf["_grpo_returns"] = returns

        # Inject precomputed adv/ret by temporarily monkey-patching compute path.
        rewards = buf["rewards"]
        old_logp = np.asarray(buf["log_probs"], dtype=np.float32)
        obs = np.asarray(buf["observations"], dtype=np.float32)
        actions = np.asarray(buf["action_vectors"], dtype=np.float32)
        advantages = buf["_grpo_advantages"]
        returns = buf["_grpo_returns"]

        t_steps, n_envs = rewards.shape
        flat_obs = obs.reshape(t_steps * n_envs, -1)
        flat_act = actions.reshape(t_steps * n_envs, -1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)
        flat_old_logp = old_logp.reshape(-1)
        flat_old_val = values.reshape(-1)

        stats_acc = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clipfrac": [],
        }
        n = flat_obs.shape[0]
        mb = max(1, min(self.config.minibatch_size, n))
        idx = np.arange(n)
        for _ in range(self.config.update_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, mb):
                batch = idx[start : start + mb]
                out = self.policy.ppo_step(
                    flat_obs[batch],
                    flat_act[batch],
                    flat_old_logp[batch],
                    flat_adv[batch],
                    flat_ret[batch],
                    clip_range=self.config.clip_range,
                    learning_rate=self.config.learning_rate,
                    value_coef=self.config.value_coef,
                    entropy_coef=self.config.entropy_coef,
                    max_grad_norm=self.config.max_grad_norm,
                )
                for k, v in out.items():
                    stats_acc[k].append(v)

        return PPOUpdateStats(
            policy_loss=float(np.mean(stats_acc["policy_loss"])),
            value_loss=float(np.mean(stats_acc["value_loss"])),
            entropy=float(np.mean(stats_acc["entropy"])),
            approx_kl=float(np.mean(stats_acc["approx_kl"])),
            clipfrac=float(np.mean(stats_acc["clipfrac"])),
            explained_variance=explained_variance(flat_old_val, flat_ret),
        )
