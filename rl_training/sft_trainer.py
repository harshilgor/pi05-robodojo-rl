"""Supervised fine-tuning on demonstration trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from rl_training.gaussian_policy import GaussianActorCritic
from rl_training.pi05_client import _obs_vector


@dataclass
class SFTConfig:
    learning_rate: float = 1e-3
    epochs: int = 5
    batch_size: int = 64
    obs_dim: int = 16
    act_dim: int = 7
    hidden: int = 64
    seed: int = 0


@dataclass
class SFTStats:
    epoch: int
    loss: float
    n_samples: int


def iter_demo_batches(
    demos: list[dict[str, Any]],
    *,
    batch_size: int,
    obs_dim: int,
    act_dim: int,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    for ep in demos:
        observations = ep.get("observations", ep.get("obs", []))
        actions = ep.get("actions", ep.get("action", []))
        if observations is None:
            observations = []
        if actions is None:
            actions = []
        # npz may store a single stacked array (T, D) instead of a list.
        if isinstance(observations, np.ndarray) and observations.ndim == 2:
            observations = list(observations)
        if isinstance(actions, np.ndarray) and actions.ndim == 2:
            actions = list(actions)
        for o, a in zip(list(observations), list(actions)):
            if isinstance(o, dict):
                ov = _obs_vector(o, obs_dim)
            else:
                ov = np.asarray(o, dtype=np.float32).ravel()
                if ov.size < obs_dim:
                    pad = np.zeros(obs_dim, dtype=np.float32)
                    pad[: ov.size] = ov
                    ov = pad
                else:
                    ov = ov[:obs_dim]
            if isinstance(a, dict):
                av = np.asarray(
                    a.get("vector", a.get("ee_delta", [0] * act_dim)),
                    dtype=np.float32,
                ).ravel()
            else:
                av = np.asarray(a, dtype=np.float32).ravel()
            if av.size < act_dim:
                pad = np.zeros(act_dim, dtype=np.float32)
                pad[: av.size] = av
                av = pad
            else:
                av = av[:act_dim]
            obs_list.append(ov)
            act_list.append(av)

    if not obs_list:
        return
    obs_arr = np.stack(obs_list)
    act_arr = np.stack(act_list)
    n = obs_arr.shape[0]
    idx = np.arange(n)
    rng.shuffle(idx)
    for start in range(0, n, batch_size):
        batch = idx[start : start + batch_size]
        yield obs_arr[batch], act_arr[batch]


def load_demos_from_dir(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    demos: list[dict[str, Any]] = []
    if path.is_file() and path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        if "episodes" in data.files:
            demos.extend(list(data["episodes"]))
        else:
            ep = {k: data[k] for k in data.files}
            # Prefer list-of-vectors object arrays from tests/exports.
            for key in ("observations", "actions", "obs", "action"):
                if key in ep and isinstance(ep[key], np.ndarray) and ep[key].dtype == object:
                    ep[key] = list(ep[key])
            demos.append(ep)
        return demos
    if path.is_file() and path.suffix == ".json":
        import json

        with open(path, encoding="utf-8") as fh:
            obj = json.load(fh)
        if isinstance(obj, list):
            return list(obj)
        if isinstance(obj, dict):
            return [obj]
        return []
    for f in sorted(path.glob("**/*.json")):
        demos.extend(load_demos_from_dir(f))
    for f in sorted(path.glob("**/*.npz")):
        demos.extend(load_demos_from_dir(f))
    return demos


class SFTTrainer:
    def __init__(
        self,
        policy: Optional[GaussianActorCritic] = None,
        config: Optional[SFTConfig] = None,
    ) -> None:
        self.config = config or SFTConfig()
        self.policy = policy or GaussianActorCritic(
            obs_dim=self.config.obs_dim,
            act_dim=self.config.act_dim,
            hidden=self.config.hidden,
            seed=self.config.seed,
        )
        self.rng = np.random.default_rng(self.config.seed)

    def fit(self, demos: list[dict[str, Any]]) -> list[SFTStats]:
        history: list[SFTStats] = []
        for epoch in range(self.config.epochs):
            losses: list[float] = []
            n_samples = 0
            for obs, acts in iter_demo_batches(
                demos,
                batch_size=self.config.batch_size,
                obs_dim=self.config.obs_dim,
                act_dim=self.config.act_dim,
                rng=self.rng,
            ):
                loss = self._mse_step(obs, acts)
                losses.append(loss)
                n_samples += obs.shape[0]
            mean_loss = float(np.mean(losses)) if losses else 0.0
            history.append(SFTStats(epoch=epoch, loss=mean_loss, n_samples=n_samples))
        return history

    def _mse_step(self, obs: np.ndarray, acts: np.ndarray) -> float:
        _, mu, _ = self.policy._forward(obs)
        err = mu - acts
        loss = float(np.mean(err**2))
        # Gradients of MSE w.r.t. mu
        d_mu = (2.0 * err) / max(obs.shape[0], 1)
        h = np.tanh(obs @ self.policy.params.w1 + self.policy.params.b1)
        dw_mu = h.T @ d_mu
        db_mu = d_mu.sum(axis=0)
        dh = d_mu @ self.policy.params.w_mu.T
        dpre = dh * (1.0 - h**2)
        dw1 = obs.T @ dpre
        db1 = dpre.sum(axis=0)
        lr = self.config.learning_rate
        self.policy.params.w_mu -= lr * dw_mu.astype(np.float32)
        self.policy.params.b_mu -= lr * db_mu.astype(np.float32)
        self.policy.params.w1 -= lr * dw1.astype(np.float32)
        self.policy.params.b1 -= lr * db1.astype(np.float32)
        return loss
