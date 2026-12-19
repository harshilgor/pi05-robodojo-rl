"""Stage 8 — Official RoboDojo evaluation bookkeeping (no training reward hacks).

Offline: runs held-out episodes on the mock Push-T env and records arm tables.
On pod: swap ``env_backend='robodojo'`` for unchanged EvalEnv success checks.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from rl_training.checkpointing import load_checkpoint
from rl_training.gaussian_policy import GaussianActorCritic
from rl_training.live_factory import LiveEnvConfig, make_env
from rl_training.pi05_client import GaussianPolicyBackend, MockPi05Backend, make_policy_backend


EXPERIMENT_ARMS = {
    "A": "Original π0.5, no new training",
    "B": "Supervised fine-tuning on successful trajectories",
    "C": "Online RL only",
    "D": "Online RL combined with self-imitation",
    "E": "Combined training with adaptive curriculum",
}


@dataclass
class EvalProtocol:
    held_out_seeds: list[int] = field(default_factory=lambda: list(range(0, 10)))
    tasks: list[str] = field(default_factory=lambda: ["push_T"])
    checkpoint_selection: str = "last"
    max_episode_steps: int = 80
    success_distance: float = 0.05
    env_backend: str = "mock"  # mock | robodojo
    notes: str = "Official success checks only — no dense training rewards in reported scores."


@dataclass
class ArmResult:
    arm: str
    checkpoint: str
    success_rate: Optional[float] = None
    n_episodes: int = 0
    official_score_mean: Optional[float] = None
    train_env_steps: Optional[int] = None
    train_episodes: Optional[int] = None
    demo_count: Optional[int] = None
    gpu_hours: Optional[float] = None
    checkpoint_selection: str = "last"
    status: str = "pending"  # pending | recorded | blocked_no_gpu
    extras: dict[str, Any] = field(default_factory=dict)


class EvalManager:
    def __init__(self, out_dir: str | Path, protocol: Optional[EvalProtocol] = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.protocol = protocol or EvalProtocol()
        self.results: dict[str, ArmResult] = {
            k: ArmResult(arm=k, checkpoint="") for k in EXPERIMENT_ARMS
        }

    def register_arm(
        self,
        arm: str,
        *,
        checkpoint: str,
        train_env_steps: Optional[int] = None,
        train_episodes: Optional[int] = None,
        demo_count: Optional[int] = None,
        gpu_hours: Optional[float] = None,
        checkpoint_selection: Optional[str] = None,
    ) -> ArmResult:
        if arm not in EXPERIMENT_ARMS:
            raise ValueError(f"Unknown arm {arm}; expected one of {list(EXPERIMENT_ARMS)}")
        r = self.results[arm]
        r.checkpoint = checkpoint
        r.train_env_steps = train_env_steps
        r.train_episodes = train_episodes
        r.demo_count = demo_count
        r.gpu_hours = gpu_hours
        if checkpoint_selection:
            r.checkpoint_selection = checkpoint_selection
        return r

    def record_held_out_score(
        self,
        arm: str,
        *,
        success_rate: float,
        n_episodes: int,
        official_score_mean: Optional[float] = None,
        extras: Optional[dict] = None,
    ) -> ArmResult:
        """Record scores produced by the *official* evaluator only."""
        r = self.results[arm]
        r.success_rate = float(success_rate)
        r.n_episodes = int(n_episodes)
        r.official_score_mean = official_score_mean
        r.status = "recorded"
        if extras:
            r.extras.update(extras)
        return r

    def mark_blocked_no_gpu(self, arm: str) -> ArmResult:
        r = self.results[arm]
        r.status = "blocked_no_gpu"
        return r

    def compare_experiments(self) -> dict[str, Any]:
        table = []
        for arm, desc in EXPERIMENT_ARMS.items():
            r = self.results[arm]
            table.append(
                {
                    "arm": arm,
                    "description": desc,
                    **asdict(r),
                }
            )
        payload = {
            "protocol": asdict(self.protocol),
            "created_at": time.time(),
            "arms": table,
            "warning": (
                "Do not mix training dense rewards into these scores. "
                "Held-out seeds must never appear in train_seeds."
            ),
        }
        path = self.out_dir / "experiment_comparison.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    def evaluate_checkpoint_placeholder(
        self, arm: str, checkpoint: str, *, n_episodes: int
    ) -> ArmResult:
        """Stub until Isaac/RoboDojo is available — does not invent success rates."""
        self.register_arm(arm, checkpoint=checkpoint)
        r = self.mark_blocked_no_gpu(arm)
        r.n_episodes = n_episodes
        r.extras["message"] = (
            "Official eval requires RoboDojo EvalEnv on GPU. "
            f"Would run {n_episodes} held-out episodes on seeds {self.protocol.held_out_seeds}."
        )
        return r

    def evaluate_checkpoint(
        self,
        arm: str,
        checkpoint: str,
        *,
        n_episodes: Optional[int] = None,
        policy_kind: str = "auto",
    ) -> ArmResult:
        """Run held-out eval. Uses mock env offline; RoboDojo when configured."""
        seeds = list(self.protocol.held_out_seeds)
        if n_episodes is not None:
            seeds = seeds[:n_episodes]
        self.register_arm(arm, checkpoint=checkpoint)

        if self.protocol.env_backend in ("robodojo", "isaac", "live"):
            try:
                return self._run_eval(arm, checkpoint, seeds, policy_kind=policy_kind)
            except ImportError as exc:
                r = self.mark_blocked_no_gpu(arm)
                r.n_episodes = len(seeds)
                r.extras["message"] = str(exc)
                return r

        return self._run_eval(arm, checkpoint, seeds, policy_kind=policy_kind)

    def _load_policy(self, checkpoint: str, policy_kind: str):
        ckpt = Path(checkpoint) if checkpoint else None
        if policy_kind == "mock" or not checkpoint:
            return MockPi05Backend(seed=0)
        if policy_kind in ("openpi", "pi05"):
            return make_policy_backend("openpi")

        # auto / gaussian: load weights if present
        policy_path = None
        if ckpt is not None:
            if ckpt.is_dir() and (ckpt / "policy.npz").exists():
                policy_path = ckpt / "policy.npz"
            elif ckpt.suffix == ".npz":
                policy_path = ckpt
        if policy_path is not None:
            data = load_checkpoint(policy_path)
            state = data.get("policy", data)
            policy = GaussianActorCritic(
                obs_dim=int(state.get("obs_dim", 16)),
                act_dim=int(state.get("act_dim", 7)),
                hidden=int(state.get("hidden", 64)),
            )
            policy.load_state_dict(state)
            return GaussianPolicyBackend(policy)
        return MockPi05Backend(seed=0)

    def _run_eval(
        self,
        arm: str,
        checkpoint: str,
        seeds: Sequence[int],
        *,
        policy_kind: str,
    ) -> ArmResult:
        backend = self._load_policy(checkpoint, policy_kind)
        successes = 0
        scores: list[float] = []
        per_seed: list[dict[str, Any]] = []

        for seed in seeds:
            env = make_env(
                LiveEnvConfig(
                    backend=self.protocol.env_backend
                    if self.protocol.env_backend != "live"
                    else "mock",
                    max_episode_steps=self.protocol.max_episode_steps,
                    seed=int(seed),
                )
            )
            # Force mock when backend is robodojo but we fell through — already handled.
            if self.protocol.env_backend == "mock":
                pass
            obs, _ = env.reset(seed=int(seed))
            backend.reset()
            done = False
            success = False
            last_dist = 1.0
            steps = 0
            while not done and steps < self.protocol.max_episode_steps:
                pa = backend.act(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(pa.action)
                steps += 1
                last_dist = float(info.get("distance", -reward if reward < 0 else 1.0))
                success = bool(info.get("success", last_dist < self.protocol.success_distance))
                done = bool(term or trunc)
            env.close()
            # Official score: binary success (not dense reward)
            score = 1.0 if success else 0.0
            scores.append(score)
            if success:
                successes += 1
            per_seed.append(
                {
                    "seed": int(seed),
                    "success": success,
                    "steps": steps,
                    "final_distance": last_dist,
                }
            )

        n = len(seeds)
        sr = successes / max(n, 1)
        return self.record_held_out_score(
            arm,
            success_rate=sr,
            n_episodes=n,
            official_score_mean=float(np.mean(scores)) if scores else 0.0,
            extras={
                "per_seed": per_seed,
                "checkpoint": checkpoint,
                "env_backend": self.protocol.env_backend,
                "success_definition": f"distance < {self.protocol.success_distance}",
            },
        )
