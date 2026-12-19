"""Parallel / batched episode collection over one or more PushTEnv adapters.

Start with ``num_envs=1``, then measure throughput at 2 and 4. RoboDojo may
force ``num_envs=1`` when the policy ``eval_batch`` flag is false — verify
π0.5 batch support before scaling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from rl_training.push_t_env import PushTEnv
from rl_training.rollout_metrics import RolloutMetrics
from rl_training.scenario_generator import ScenarioGenerator


ActionFn = Callable[[Any, dict], Any]


@dataclass
class CollectionResult:
    episodes_requested: int
    episodes_saved: int
    elapsed_s: float
    saved_dirs: list[Path] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class RolloutManager:
    def __init__(
        self,
        envs: Sequence[PushTEnv],
        *,
        scenario_generator: Optional[ScenarioGenerator] = None,
        metrics: Optional[RolloutMetrics] = None,
    ) -> None:
        if not envs:
            raise ValueError("Need at least one PushTEnv")
        self.envs = list(envs)
        self.scenarios = scenario_generator or ScenarioGenerator()
        self.metrics = metrics or RolloutMetrics()

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def collect(
        self,
        num_episodes: int,
        policy_fn: ActionFn,
        *,
        seeds: Optional[Sequence[int]] = None,
        max_steps: int = 600,
    ) -> CollectionResult:
        """Collect episodes round-robin across envs (serial per env for now)."""
        t0 = time.perf_counter()
        saved: list[Path] = []
        if seeds is not None:
            seed_iter = iter(int(s) for s in seeds)
        else:
            seed_iter = (sc.seed for sc in self.scenarios.iter_train_seeds(num_episodes))

        for ep_i in range(num_episodes):
            env = self.envs[ep_i % self.num_envs]
            seed = next(seed_iter)
            ep_t0 = time.perf_counter()
            obs, info = env.reset(seed=seed, episode_id=f"push_T_{ep_i:04d}")
            total_reward = 0.0
            steps = 0
            terminated = truncated = False
            while steps < max_steps:
                action = policy_fn(obs, info)
                step_t0 = time.perf_counter()
                obs, reward, terminated, truncated, info = env.step(action)
                self.metrics.note_sim_step(time.perf_counter() - step_t0)
                total_reward += float(reward)
                steps += 1
                if terminated or truncated:
                    break

            outcome = info.get("outcome")
            success = bool(getattr(outcome, "success", False))
            invalid = bool(getattr(outcome, "invalid", False))
            self.metrics.note_episode(
                success=success,
                invalid=invalid,
                length=steps,
                total_reward=total_reward,
                elapsed_s=time.perf_counter() - ep_t0,
            )
            if env.logger is not None:
                # Prefer explicit last path if env tracked it; else scan.
                last = getattr(env, "last_saved_path", None)
                if last is not None:
                    saved.append(Path(last))
                else:
                    candidates = sorted(env.logger.out_dir.glob("push_T_*"))
                    if candidates:
                        saved.append(candidates[-1])

        elapsed = time.perf_counter() - t0
        return CollectionResult(
            episodes_requested=num_episodes,
            episodes_saved=len(saved),
            elapsed_s=elapsed,
            saved_dirs=saved,
            metrics=self.metrics.summary(),
        )
