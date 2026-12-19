"""Episode controller: RoboDojo adapter + dense reward + trajectory logger.

Gymnasium-style API::

    obs, info = env.reset(seed=...)
    obs, reward, terminated, truncated, info = env.step(action_chunk)

One RL transition = one executed action chunk. Low-level sub-actions inside a
chunk are still preserved in the logger when provided as a sequence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from rl_training.robodojo_adapter import RoboDojoAdapter, SimMeasurement
from rl_training.rollout_logger import (
    EpisodeOutcome,
    EpisodeProvenance,
    RolloutLogger,
)
from rl_training.push_t_rewards import PushTRewardCalculator


class PushTEnv:
    def __init__(
        self,
        adapter: RoboDojoAdapter,
        *,
        logger: Optional[RolloutLogger] = None,
        reward_calculator: Optional[PushTRewardCalculator] = None,
        checkpoint: str = "",
        provenance: Optional[EpisodeProvenance | Mapping[str, Any]] = None,
        max_chunk_steps: Optional[int] = None,
    ) -> None:
        self.adapter = adapter
        self.logger = logger
        self.rewards = reward_calculator or PushTRewardCalculator()
        self.checkpoint = checkpoint
        self.provenance = provenance
        self.max_chunk_steps = max_chunk_steps

        self._step_idx = 0
        self._seed = 0
        self._last_obs: Optional[Mapping[str, Any]] = None
        self._last_measure: Optional[SimMeasurement] = None
        self._episode_active = False
        self.last_saved_path: Optional[Path] = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Optional[dict] = None,
        episode_id: Optional[str] = None,
        environment_config: Any = None,
        scene_applier: Any = None,
    ) -> tuple[Mapping[str, Any], dict[str, Any]]:
        """Reset the env.

        If ``environment_config`` is provided, reset with
        ``skip_random_layout`` and apply the Stage 1 config via
        ``scene_applier`` (or a default ``MockSceneBackend`` applier).
        """
        options = dict(options or {})
        cfg = environment_config
        if cfg is not None:
            options.setdefault("skip_random_layout", True)
            seed = int(cfg.seed) if seed is None else seed

        obs = self.adapter.reset(seed=seed, options=options)

        apply_report = None
        if cfg is not None:
            if scene_applier is None:
                from stage02_rollout_collection.scene_applier import (
                    MockSceneBackend,
                    SceneApplier,
                )

                scene_applier = SceneApplier(MockSceneBackend(sim=self.adapter.backend))
            apply_report = scene_applier.apply(cfg)
            if not apply_report.ok:
                raise RuntimeError(f"Scene apply failed: {apply_report.notes}")
            obs = self.adapter.observe()

        measurement = self.adapter.measure()
        self.rewards.reset(measurement)

        self._step_idx = 0
        self._seed = int(seed if seed is not None else self.adapter.get_outcome().seed)
        self._last_obs = obs
        self._last_measure = measurement
        self._episode_active = True

        if self.logger is not None:
            self.logger.start_episode(
                episode_id=episode_id,
                task="push_T",
                seed=self._seed,
                checkpoint=self.checkpoint,
                provenance=self.provenance,
            )

        info = {
            "seed": self._seed,
            "sim_state": measurement.as_dict(),
            "outcome": self.adapter.get_outcome(),
        }
        if cfg is not None:
            info["environment_config"] = cfg.to_dict()
        if apply_report is not None:
            if hasattr(apply_report, "as_dict"):
                info["apply_report"] = apply_report.as_dict()
            else:
                info["apply_report"] = {
                    "ok": apply_report.ok,
                    "applied": list(apply_report.applied),
                    "skipped": list(getattr(apply_report, "skipped", [])),
                    "notes": list(getattr(apply_report, "notes", [])),
                }
        return obs, info

    def step(
        self, action: Mapping[str, Any] | Sequence[Mapping[str, Any]]
    ) -> tuple[Mapping[str, Any], float, bool, bool, dict[str, Any]]:
        if not self._episode_active:
            raise RuntimeError("Call reset() before step().")

        obs_before = self._last_obs if self._last_obs is not None else self.adapter.observe()

        self.adapter.execute(action)
        obs_after = self.adapter.observe()
        measurement = self.adapter.measure()
        outcome = self.adapter.get_outcome()

        breakdown = self.rewards.compute(
            measurement,
            success=outcome.success,
            invalid=outcome.invalid,
        )
        reward = float(breakdown.total)

        terminated = bool(outcome.terminated or (outcome.end_flag and outcome.success))
        truncated = bool(outcome.truncated or (outcome.end_flag and not outcome.success and not outcome.invalid))
        if outcome.invalid:
            terminated = False
            truncated = True

        info = {
            "seed": self._seed,
            "sim_state": measurement.as_dict(),
            "reward_components": breakdown.as_dict(),
            "outcome": outcome,
            "official_score": outcome.official_score,
        }

        if self.logger is not None:
            self.logger.append_step(
                observation=obs_before,
                action_commanded=action,
                action_executed=action,
                reward=reward,
                reward_components=breakdown.as_dict(),
                sim_state=measurement.as_dict(),
                info={
                    "official_score": outcome.official_score,
                    "step_count": outcome.step_count,
                },
            )

        self._step_idx += 1
        self._last_obs = obs_after
        self._last_measure = measurement

        if terminated or truncated or outcome.end_flag or outcome.invalid:
            self._finish_logging(outcome)
            self._episode_active = False

        return obs_after, reward, terminated, truncated, info

    def close(self) -> None:
        if self.logger is not None:
            self.logger.close()

    def _finish_logging(self, outcome) -> None:
        if self.logger is None or self.logger.current_episode is None:
            return
        if outcome.invalid:
            ep_outcome = EpisodeOutcome.INVALID
        elif outcome.success:
            ep_outcome = EpisodeOutcome.SUCCESS
        elif outcome.truncated or outcome.step_count >= outcome.step_limit:
            ep_outcome = EpisodeOutcome.TIMEOUT
        else:
            ep_outcome = EpisodeOutcome.FAILURE
        self.logger.finish_episode(
            ep_outcome,
            success=outcome.success,
            official_score=outcome.official_score,
            notes=outcome.reason,
        )
        self.last_saved_path = self.logger.save_episode()


def run_scripted_push_episodes(
    env: PushTEnv,
    *,
    num_episodes: int = 10,
    seeds: Optional[Sequence[int]] = None,
    toward_goal: bool = True,
) -> list[Path]:
    """Helper used by tests / dry collection without π0.5."""
    import numpy as np

    saved: list[Path] = []
    seed_list = list(seeds) if seeds is not None else list(range(num_episodes))
    for i, seed in enumerate(seed_list[:num_episodes]):
        obs, info = env.reset(seed=int(seed), episode_id=f"push_T_{i:04d}")
        del obs
        done = False
        steps = 0
        while not done and steps < 100:
            measure = info["sim_state"]
            block = np.asarray(measure["block_xy"], dtype=np.float64)
            target = np.asarray(measure["target_xy"], dtype=np.float64)
            delta = target - block
            norm = float(np.linalg.norm(delta)) + 1e-8
            step_delta = (0.02 if toward_goal else -0.02) * (delta / norm)
            yaw_err = float(measure["yaw_error"])
            action = {
                "delta_xy": step_delta.tolist(),
                "delta_yaw": (-0.1 if toward_goal else 0.1) * (1.0 if yaw_err > 0 else -1.0),
                "left_arm": [0.0] * 7,
            }
            obs, reward, terminated, truncated, info = env.step(action)
            del obs, reward
            done = terminated or truncated
            steps += 1
        if env.last_saved_path is not None:
            saved.append(env.last_saved_path)
    return saved
