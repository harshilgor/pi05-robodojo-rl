"""Stage 1 — Environment generation: scenario sampler.

Turns DifficultySpec ranges into concrete EnvironmentConfig instances.
Does not talk to Isaac Sim / RoboDojo — Stage 2 applies these configs later.

Training only: held-out evaluation seeds are rejected so Stage 8 stays clean.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from stage01_environment_generation.environment_config import (
    DEFAULT_INSTRUCTION,
    INSTRUCTION_VARIANTS,
    NUM_ARM_JOINTS,
    DifficultyLevel,
    DifficultySpec,
    EnvironmentConfig,
)
from stage01_environment_generation.environment_validator import validate_scenario
from stage01_environment_generation.spatial_placer import SpatialPlacer
from stage01_environment_generation.task_recipes import get_task_recipe

# Approximate Push T table / physics ranges. Retune on the VM after measuring
# RoboDojo defaults (friction, mass, lights, joint home).
DIFFICULTY_PRESETS: dict[DifficultyLevel, DifficultySpec] = {
    DifficultyLevel.EASY: DifficultySpec(
        # Must leave room for footprints + clearance vs target (see task_recipes).
        x_range=(-0.12, 0.12),
        y_range=(-0.09, 0.09),
        yaw_range=(-0.30, 0.30),
        target_x_range=(-0.02, 0.02),
        target_y_range=(-0.02, 0.02),
        target_yaw_range=(-0.10, 0.10),
        robot_joint_jitter_range=(0.0, 0.0),
        block_friction_range=(0.55, 0.65),
        block_mass_range=(0.09, 0.11),
        light_intensity_range=(1.0, 1.0),
        camera_noise_std_range=(0.0, 0.0),
    ),
    DifficultyLevel.MEDIUM: DifficultySpec(
        x_range=(-0.14, 0.14),
        y_range=(-0.10, 0.10),
        yaw_range=(-1.00, 1.00),
        target_x_range=(-0.05, 0.05),
        target_y_range=(-0.05, 0.05),
        target_yaw_range=(-0.50, 0.50),
        robot_joint_jitter_range=(0.0, 0.05),
        block_friction_range=(0.35, 0.80),
        block_mass_range=(0.07, 0.15),
        light_intensity_range=(0.85, 1.15),
        camera_noise_std_range=(0.0, 0.02),
    ),
    DifficultyLevel.HARD: DifficultySpec(
        x_range=(-0.18, 0.18),
        y_range=(-0.12, 0.12),
        yaw_range=(-np.pi, np.pi),
        target_x_range=(-0.10, 0.10),
        target_y_range=(-0.08, 0.08),
        target_yaw_range=(-np.pi, np.pi),
        robot_joint_jitter_range=(0.0, 0.12),
        block_friction_range=(0.20, 1.00),
        block_mass_range=(0.05, 0.20),
        light_intensity_range=(0.60, 1.40),
        camera_noise_std_range=(0.0, 0.05),
    ),
}

# Which instruction strings each difficulty may sample from.
INSTRUCTION_POOLS: dict[DifficultyLevel, tuple[str, ...]] = {
    DifficultyLevel.EASY: (DEFAULT_INSTRUCTION,),
    DifficultyLevel.MEDIUM: INSTRUCTION_VARIANTS[:3],
    DifficultyLevel.HARD: INSTRUCTION_VARIANTS,
}

DEFAULT_HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(10))


def _sample_range(rng: np.random.Generator, pair: tuple[float, float]) -> float:
    return float(rng.uniform(pair[0], pair[1]))


def _coerce_difficulty(difficulty: DifficultyLevel | str) -> DifficultyLevel:
    if isinstance(difficulty, DifficultyLevel):
        return difficulty
    return DifficultyLevel(str(difficulty).lower())


class EnvironmentGenerator:
    """Seeded sampler: difficulty + seed → concrete Push T EnvironmentConfig.

    XY poses come from ``SpatialPlacer`` + the task recipe (objects know each
    other's footprints). Other knobs are still sampled from DifficultySpec.
    """

    def __init__(
        self,
        presets: dict[DifficultyLevel, DifficultySpec] | None = None,
        held_out_seeds: Sequence[int] = DEFAULT_HELD_OUT_SEEDS,
        instruction_pools: dict[DifficultyLevel, tuple[str, ...]] | None = None,
        *,
        task: str = "push_T",
        placer: SpatialPlacer | None = None,
    ) -> None:
        self.task = task
        self.presets = dict(presets) if presets is not None else dict(DIFFICULTY_PRESETS)
        self.held_out_seeds = {int(s) for s in held_out_seeds}
        self.instruction_pools = (
            dict(instruction_pools)
            if instruction_pools is not None
            else dict(INSTRUCTION_POOLS)
        )
        self.placer = placer or SpatialPlacer()
        self.recipe = get_task_recipe(task)

    def spec_for(self, difficulty: DifficultyLevel | str) -> DifficultySpec:
        level = _coerce_difficulty(difficulty)
        if level not in self.presets:
            raise KeyError(f"No DifficultySpec preset for {level!r}")
        return self.presets[level]

    def sample(
        self,
        difficulty: DifficultyLevel | str = DifficultyLevel.MEDIUM,
        *,
        seed: int,
        instruction: str | None = None,
    ) -> EnvironmentConfig:
        """Sample one config.

        If ``instruction`` is passed, it overrides the difficulty instruction pool.
        """
        seed = int(seed)
        if seed in self.held_out_seeds:
            raise ValueError(
                f"Seed {seed} is reserved for held-out evaluation; "
                "do not use it for RL training scenarios."
            )

        level = _coerce_difficulty(difficulty)
        spec = self.spec_for(level)
        rng = np.random.default_rng(seed)

        # Spatial understanding: place target, then block in free space.
        layout = self.placer.place(self.recipe, spec, rng)
        block = layout.placed["t"]
        target = layout.placed["target_t"]
        object_xy, object_yaw = block.xy, block.yaw
        target_xy, target_yaw = target.xy, target.yaw

        # Per-joint additive delta in [-jitter, +jitter], jitter drawn once.
        jitter = _sample_range(rng, spec.robot_joint_jitter_range)
        robot_joint_delta = tuple(
            float(rng.uniform(-jitter, jitter)) for _ in range(NUM_ARM_JOINTS)
        )

        block_friction = _sample_range(rng, spec.block_friction_range)
        block_mass = _sample_range(rng, spec.block_mass_range)
        light_intensity = _sample_range(rng, spec.light_intensity_range)
        camera_noise_std = _sample_range(rng, spec.camera_noise_std_range)

        if instruction is None:
            pool = self.instruction_pools.get(level) or (DEFAULT_INSTRUCTION,)
            instruction = str(rng.choice(np.asarray(pool, dtype=object)))

        return EnvironmentConfig(
            seed=seed,
            difficulty=level,
            object_xy=object_xy,
            object_yaw=object_yaw,
            target_xy=target_xy,
            target_yaw=target_yaw,
            robot_joint_delta=robot_joint_delta,
            block_friction=block_friction,
            block_mass=block_mass,
            light_intensity=light_intensity,
            camera_noise_std=camera_noise_std,
            instruction=instruction,
        )

    def sample_batch(
        self,
        n: int,
        difficulty: DifficultyLevel | str = DifficultyLevel.MEDIUM,
        *,
        start_seed: int,
        instruction: str | None = None,
        validate: bool = True,
        max_tries_per_scene: int = 50,
    ) -> list[EnvironmentConfig]:
        if n < 0:
            raise ValueError("n must be >= 0")
        configs: list[EnvironmentConfig] = []
        seed = int(start_seed)
        while len(configs) < n:
            if seed in self.held_out_seeds:
                seed += 1
                continue
            cfg = self.sample_validated(
                difficulty,
                seed=seed,
                instruction=instruction,
                validate=validate,
                max_tries=max_tries_per_scene,
            )
            configs.append(cfg)
            seed = cfg.seed + 1
        return configs

    def sample_validated(
        self,
        difficulty: DifficultyLevel | str = DifficultyLevel.MEDIUM,
        *,
        seed: int,
        instruction: str | None = None,
        validate: bool = True,
        max_tries: int = 50,
    ) -> EnvironmentConfig:
        """Sample until spatial validation passes (or ``validate=False``)."""
        seed = int(seed)
        for offset in range(max_tries):
            cand = seed + offset
            if cand in self.held_out_seeds:
                continue
            try:
                cfg = self.sample(difficulty, seed=cand, instruction=instruction)
            except (ValueError, RuntimeError):
                continue
            if not validate:
                return cfg
            if validate_scenario(cfg).ok:
                return cfg
        raise RuntimeError(
            f"Could not sample a valid {difficulty!r} scene starting at seed={seed} "
            f"within {max_tries} tries."
        )

    def sample_mix(
        self,
        n: int,
        mix: Mapping[str, float],
        *,
        start_seed: int,
        instruction: str | None = None,
        validate: bool = True,
    ) -> list[EnvironmentConfig]:
        """Sample a curriculum mix, e.g. ``{\"easy\": 0.3, \"medium\": 0.5, \"hard\": 0.2}``."""
        from stage01_environment_generation.scene_dataset import allocate_counts

        counts = allocate_counts(n, mix)
        configs: list[EnvironmentConfig] = []
        seed = int(start_seed)
        for level, need in counts.items():
            batch = self.sample_batch(
                need,
                level,
                start_seed=seed,
                instruction=instruction,
                validate=validate,
            )
            configs.extend(batch)
            if batch:
                seed = batch[-1].seed + 1
            else:
                seed += 1
        return configs


def save_difficulty_presets(
    presets: Mapping[DifficultyLevel, DifficultySpec],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {level.value: spec.to_dict() for level, spec in presets.items()}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_difficulty_presets(path: str | Path) -> dict[DifficultyLevel, DifficultySpec]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("difficulty presets file must be a JSON object")
    return {
        DifficultyLevel(str(key).lower()): DifficultySpec.from_dict(val)
        for key, val in raw.items()
    }
