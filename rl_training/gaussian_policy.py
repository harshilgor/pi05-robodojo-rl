"""NumPy Gaussian actor-critic used by the offline PPO/GRPO loop.

When a GPU host with OpenPI is available, TrainManager swaps this for
``Pi05PolicyBackend``. This module keeps RL math testable without torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _xavier(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=(fan_in, fan_out)).astype(np.float32)


@dataclass
class GaussianParams:
    w1: np.ndarray
    b1: np.ndarray
    w_mu: np.ndarray
    b_mu: np.ndarray
    log_std: np.ndarray
    w_v: np.ndarray
    b_v: np.ndarray


class GaussianActorCritic:
    """Two-layer MLP actor (diag Gaussian) + linear value head."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 64,
        seed: int = 0,
    ) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.rng = np.random.default_rng(seed)
        self.params = GaussianParams(
            w1=_xavier(obs_dim, hidden, self.rng),
            b1=np.zeros(hidden, dtype=np.float32),
            w_mu=_xavier(hidden, act_dim, self.rng),
            b_mu=np.zeros(act_dim, dtype=np.float32),
            log_std=np.full(act_dim, -0.5, dtype=np.float32),
            w_v=_xavier(hidden, 1, self.rng),
            b_v=np.zeros(1, dtype=np.float32),
        )

    def _forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        h = np.tanh(x @ self.params.w1 + self.params.b1)
        mu = h @ self.params.w_mu + self.params.b_mu
        v = (h @ self.params.w_v + self.params.b_v).reshape(-1)
        return h, mu, v

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(action, log_prob, value)``."""
        _, mu, v = self._forward(obs)
        std = np.exp(self.params.log_std)
        if deterministic:
            action = mu
        else:
            noise = self.rng.normal(size=mu.shape).astype(np.float32)
            action = mu + noise * std
        log_prob = self.log_prob(obs, action)
        if action.shape[0] == 1:
            return action[0], float(log_prob[0]), float(v[0])
        return action, log_prob, v

    def log_prob(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        _, mu, _ = self._forward(obs)
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        std = np.exp(self.params.log_std)
        var = std**2
        logp = -0.5 * (
            ((actions - mu) ** 2) / var
            + 2.0 * self.params.log_std
            + np.log(2.0 * np.pi)
        )
        return logp.sum(axis=-1).astype(np.float32)

    def value(self, obs: np.ndarray) -> np.ndarray:
        _, _, v = self._forward(obs)
        return v.astype(np.float32)

    def entropy(self) -> float:
        # Entropy of diag Gaussian: 0.5 * sum(log(2πe σ²))
        return float(0.5 * np.sum(2.0 * self.params.log_std + np.log(2.0 * np.pi * np.e)))

    def ppo_step(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_logp: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        *,
        clip_range: float,
        learning_rate: float,
        value_coef: float,
        entropy_coef: float,
        max_grad_norm: float,
    ) -> dict[str, float]:
        """One minibatch PPO update with finite-difference / analytic grads."""
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        old_logp = np.asarray(old_logp, dtype=np.float32).reshape(-1)
        advantages = np.asarray(advantages, dtype=np.float32).reshape(-1)
        returns = np.asarray(returns, dtype=np.float32).reshape(-1)

        h, mu, values = self._forward(obs)
        std = np.exp(self.params.log_std)
        var = std**2
        logp_elem = -0.5 * (
            ((actions - mu) ** 2) / var
            + 2.0 * self.params.log_std
            + np.log(2.0 * np.pi)
        )
        new_logp = logp_elem.sum(axis=-1)
        ratio = np.exp(new_logp - old_logp)
        clipped = np.clip(ratio, 1.0 - clip_range, 1.0 + clip_range)
        surr1 = ratio * advantages
        surr2 = clipped * advantages
        policy_loss = -np.mean(np.minimum(surr1, surr2))
        value_loss = float(np.mean((values - returns) ** 2))
        entropy = self.entropy()
        approx_kl = float(np.mean(old_logp - new_logp))
        clipfrac = float(np.mean(np.abs(ratio - 1.0) > clip_range))

        # Gradients for mu via surrogate (use unclipped path when active).
        # dL/dmu ≈ mean( -adv * ratio * (a-mu)/σ² ) when surr1 <= surr2 else clipped path ≈ 0 for ratio
        use_unclipped = surr1 <= surr2
        # When clipped is better, ratio is outside clip; surrogate gradient w.r.t. mu is 0 for those.
        coeff = np.where(use_unclipped, -advantages * ratio, 0.0).astype(np.float32)
        # Also include cases where clipped wins but we still want some signal: standard PPO uses
        # gradient of min; when clipped is selected, ratio is fixed → no grad through ratio.
        dlogp_dmu = (actions - mu) / var  # ∂logp/∂mu
        # policy_loss = -mean(min(...)); ∂policy_loss/∂mu = -mean( ∂min/∂logp * ∂logp/∂mu )
        # ∂surr1/∂logp = ratio * adv; when unclipped selected: ∂min/∂logp = ratio*adv
        d_mu = (coeff[:, None] * dlogp_dmu) / max(obs.shape[0], 1)

        # Value head grads.
        dv = (2.0 * (values - returns) / max(obs.shape[0], 1)).astype(np.float32)
        # Entropy bonus: ∂H/∂log_std = 1
        d_log_std = -entropy_coef * np.ones_like(self.params.log_std)

        # Backprop value through w_v, b_v, then h.
        dw_v = h.T @ dv[:, None]
        db_v = dv.sum(axis=0, keepdims=True).reshape(1)
        dh_v = dv[:, None] @ self.params.w_v.T

        # Backprop mu through w_mu, b_mu, then h.
        dw_mu = h.T @ d_mu
        db_mu = d_mu.sum(axis=0)
        dh_mu = d_mu @ self.params.w_mu.T
        dh = dh_v + dh_mu
        # tanh': 1 - tanh²
        dpre = dh * (1.0 - h**2)

        dw1 = obs.T @ dpre
        db1 = dpre.sum(axis=0)

        grads = {
            "w1": dw1 + value_coef * 0,  # already in dh
            "b1": db1,
            "w_mu": dw_mu,
            "b_mu": db_mu,
            "log_std": d_log_std + self._log_std_policy_grad(
                actions, mu, var, coeff
            ),
            "w_v": value_coef * dw_v,
            "b_v": value_coef * db_v,
        }
        # Clip grad norm
        flat = np.concatenate([g.ravel() for g in grads.values()])
        norm = float(np.linalg.norm(flat))
        scale = 1.0
        if norm > max_grad_norm > 0:
            scale = max_grad_norm / (norm + 1e-8)

        self.params.w1 -= learning_rate * scale * grads["w1"].astype(np.float32)
        self.params.b1 -= learning_rate * scale * grads["b1"].astype(np.float32)
        self.params.w_mu -= learning_rate * scale * grads["w_mu"].astype(np.float32)
        self.params.b_mu -= learning_rate * scale * grads["b_mu"].astype(np.float32)
        self.params.log_std -= learning_rate * scale * grads["log_std"].astype(np.float32)
        self.params.w_v -= learning_rate * scale * grads["w_v"].astype(np.float32)
        self.params.b_v -= learning_rate * scale * grads["b_v"].astype(np.float32)

        return {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy),
            "approx_kl": approx_kl,
            "clipfrac": clipfrac,
        }

    def _log_std_policy_grad(
        self,
        actions: np.ndarray,
        mu: np.ndarray,
        var: np.ndarray,
        coeff: np.ndarray,
    ) -> np.ndarray:
        # ∂logp/∂log_std = -1 + ((a-mu)/σ)²
        # policy_loss contrib via coeff which already includes -adv*ratio / N scaling intent
        dlogp = -1.0 + ((actions - mu) ** 2) / var
        return (coeff[:, None] * dlogp).mean(axis=0).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "w1": self.params.w1.copy(),
            "b1": self.params.b1.copy(),
            "w_mu": self.params.w_mu.copy(),
            "b_mu": self.params.b_mu.copy(),
            "log_std": self.params.log_std.copy(),
            "w_v": self.params.w_v.copy(),
            "b_v": self.params.b_v.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.obs_dim = int(state["obs_dim"])
        self.act_dim = int(state["act_dim"])
        self.hidden = int(state["hidden"])
        self.params = GaussianParams(
            w1=np.asarray(state["w1"], dtype=np.float32),
            b1=np.asarray(state["b1"], dtype=np.float32),
            w_mu=np.asarray(state["w_mu"], dtype=np.float32),
            b_mu=np.asarray(state["b_mu"], dtype=np.float32),
            log_std=np.asarray(state["log_std"], dtype=np.float32),
            w_v=np.asarray(state["w_v"], dtype=np.float32),
            b_v=np.asarray(state["b_v"], dtype=np.float32),
        )
