"""Stage 1 → Stage 2 collection path (CPU-mockable, live-ready).

Flow::

    EnvironmentGenerator.sample
        → validate_scenario
        → save scene JSON (optional)
        → SceneApplier.apply
        → PushTEnv.reset(environment_config=...)
        → policy rollout + trajectory log
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from stage01_environment_generation.environment_config import (
    DifficultyLevel,
    EnvironmentConfig,
    save_config,
)
from stage01_environment_generation.environment_generator import EnvironmentGenerator
from stage01_environment_generation.environment_validator import validate_scenario
from stage02_rollout_collection.rollout_worker import RolloutWorker
from stage02_rollout_collection.scene_applier import (
    ApplyReport,
    MockSceneBackend,
    RoboDojoSceneBackend,
    SceneApplier,
)
from rl_training.policy_adapter import MockPi05Policy, PolicyRolloutAdapter
from rl_training.push_t_env import PushTEnv
from rl_training.robodojo_adapter import MockRoboDojoBackend, RoboDojoAdapter
from rl_training.rollout_logger import RolloutLogger


SimFactory = Callable[[int], Any]
PolicyFactory = Callable[[int], PolicyRolloutAdapter]
SceneBackendFactory = Callable[[Any], Any]


@dataclass
class PipelineEpisodeResult:
    config: EnvironmentConfig
    apply_report: dict[str, Any]
    rollout: dict[str, Any] = field(default_factory=dict)
    config_path: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.apply_report.get("ok", True))


def _default_mock_sim(max_steps: int) -> SimFactory:
    def factory(_seed: int) -> Any:
        return MockRoboDojoBackend(step_lim=max(max_steps, 10))

    return factory


def _default_mock_policy() -> PolicyFactory:
    def factory(seed: int) -> PolicyRolloutAdapter:
        return PolicyRolloutAdapter(MockPi05Policy(seed=seed))

    return factory


def _default_mock_scene() -> SceneBackendFactory:
    def factory(sim: Any) -> Any:
        return MockSceneBackend(sim=sim)

    return factory


class CollectionPipeline:
    """Generate → validate → apply → rollout.

    ``mode='mock'`` (default) uses in-process fakes.
    ``mode='live'`` expects ``eval_env`` and a real ``policy_factory``.
    """

    def __init__(
        self,
        *,
        traj_out: str | Path = "data/rollouts",
        scenes_out: str | Path | None = "data/scenes",
        difficulty: DifficultyLevel | str = DifficultyLevel.MEDIUM,
        generator: EnvironmentGenerator | None = None,
        mode: str = "mock",
        eval_env: Any = None,
        sim_factory: SimFactory | None = None,
        policy_factory: PolicyFactory | None = None,
        scene_backend_factory: SceneBackendFactory | None = None,
        checkpoint: str = "pipeline",
        apply_physics: bool = True,
        apply_lighting: bool = True,
        apply_camera: bool = True,
        strict_optional: bool = False,
    ) -> None:
        self.traj_out = Path(traj_out)
        self.scenes_out = Path(scenes_out) if scenes_out else None
        self.difficulty = difficulty
        self.generator = generator or EnvironmentGenerator()
        self.mode = str(mode).lower()
        self.eval_env = eval_env
        self.sim_factory = sim_factory
        self.policy_factory = policy_factory
        self.scene_backend_factory = scene_backend_factory
        self.checkpoint = checkpoint
        self.apply_physics = apply_physics
        self.apply_lighting = apply_lighting
        self.apply_camera = apply_camera
        self.strict_optional = strict_optional

        if self.mode not in {"mock", "live"}:
            raise ValueError(f"mode must be 'mock' or 'live', got {mode!r}")
        if self.mode == "live" and eval_env is None and sim_factory is None:
            raise ValueError("live mode requires eval_env or sim_factory")

        self.traj_out.mkdir(parents=True, exist_ok=True)
        if self.scenes_out is not None:
            self.scenes_out.mkdir(parents=True, exist_ok=True)

    def make_config(self, seed: int) -> tuple[EnvironmentConfig, Optional[Path]]:
        cfg = self.generator.sample_validated(self.difficulty, seed=seed)
        path = None
        if self.scenes_out is not None:
            path = (
                self.scenes_out
                / f"{cfg.task}_{cfg.seed:06d}_{cfg.difficulty.value}.json"
            )
            save_config(cfg, path)
        return cfg, path

    def _build_stack(
        self, *, seed: int, max_steps: int
    ) -> tuple[Any, RoboDojoAdapter, SceneApplier, PolicyRolloutAdapter, RolloutLogger]:
        if self.mode == "mock":
            sim_factory = self.sim_factory or _default_mock_sim(max_steps)
            sim = sim_factory(seed)
            scene_factory = self.scene_backend_factory or _default_mock_scene()
            scene_backend = scene_factory(sim)
            policy_factory = self.policy_factory or _default_mock_policy()
            policy = policy_factory(seed)
        else:
            sim = self.eval_env if self.eval_env is not None else self.sim_factory(seed)  # type: ignore[misc]
            if self.scene_backend_factory is not None:
                scene_backend = self.scene_backend_factory(sim)
            else:
                scene_backend = RoboDojoSceneBackend(
                    sim, strict=self.strict_optional
                )
            if self.policy_factory is None:
                raise ValueError("live mode requires policy_factory")
            policy = self.policy_factory(seed)

        adapter = RoboDojoAdapter(sim)
        applier = SceneApplier(
            scene_backend,
            apply_physics=self.apply_physics,
            apply_lighting=self.apply_lighting,
            apply_camera=self.apply_camera,
            strict_optional=self.strict_optional,
        )
        logger = RolloutLogger(self.traj_out)
        return sim, adapter, applier, policy, logger

    def run_episode(
        self,
        *,
        seed: int,
        max_steps: int = 40,
        deterministic: bool = True,
        config: EnvironmentConfig | None = None,
    ) -> PipelineEpisodeResult:
        try:
            if config is None:
                cfg, config_path = self.make_config(seed)
            else:
                cfg = config
                vr = validate_scenario(cfg)
                if not vr.ok:
                    raise RuntimeError(f"Invalid config seed={cfg.seed}: {vr.reasons}")
                config_path = None
                if self.scenes_out is not None:
                    config_path = (
                        self.scenes_out
                        / f"{cfg.task}_{cfg.seed:06d}_{cfg.difficulty.value}.json"
                    )
                    save_config(cfg, config_path)

            _sim, adapter, applier, policy, logger = self._build_stack(
                seed=cfg.seed, max_steps=max_steps
            )
            env = PushTEnv(adapter, logger=logger, checkpoint=self.checkpoint)
            worker = RolloutWorker(env, policy)
            rollout = worker.run_episode(
                seed=cfg.seed,
                episode_id=f"{cfg.task}_{cfg.seed:04d}",
                max_steps=max_steps,
                deterministic=deterministic,
                environment_config=cfg,
                scene_applier=applier,
            )
            env.close()

            apply_report = rollout.get("apply_report") or {"ok": True, "applied": []}
            return PipelineEpisodeResult(
                config=cfg,
                apply_report=dict(apply_report),
                rollout=dict(rollout),
                config_path=str(config_path) if config_path else None,
            )
        except Exception as exc:  # noqa: BLE001 — surface in job manifest
            level = (
                self.difficulty
                if isinstance(self.difficulty, DifficultyLevel)
                else DifficultyLevel(str(self.difficulty).lower())
            )
            try:
                cfg = config or self.generator.sample(level, seed=int(seed))
            except Exception:  # noqa: BLE001
                cfg = EnvironmentConfig(
                    seed=int(seed),
                    difficulty=level,
                    object_xy=(0.05, 0.0),
                    object_yaw=0.0,
                    target_xy=(0.0, 0.0),
                    target_yaw=0.0,
                )
            return PipelineEpisodeResult(
                config=cfg,
                apply_report={"ok": False, "applied": [], "notes": [str(exc)]},
                rollout={},
                error=f"{type(exc).__name__}: {exc}",
            )

    def run_batch(
        self, seeds: Sequence[int], **kwargs: Any
    ) -> list[PipelineEpisodeResult]:
        return [self.run_episode(seed=int(s), **kwargs) for s in seeds]
