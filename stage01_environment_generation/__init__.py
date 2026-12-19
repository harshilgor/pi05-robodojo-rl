"""Stage 1 — training environment schema, sampling, spatial placement, validation."""

from stage01_environment_generation.apply_hints import STAGE2_APPLY_HINTS, apply_checklist
from stage01_environment_generation.environment_config import (
    DEFAULT_INSTRUCTION,
    INSTRUCTION_VARIANTS,
    DifficultyLevel,
    DifficultySpec,
    EnvironmentConfig,
    load_config,
    save_config,
)
from stage01_environment_generation.environment_generator import (
    DIFFICULTY_PRESETS,
    EnvironmentGenerator,
    load_difficulty_presets,
    save_difficulty_presets,
)
from stage01_environment_generation.environment_validator import (
    ValidationResult,
    validate_scenario,
)
from stage01_environment_generation.scene_dataset import (
    DEFAULT_MIX,
    SceneExportResult,
    export_scenes,
)
from stage01_environment_generation.spatial_placer import SpatialPlacer
from stage01_environment_generation.task_recipes import TASK_RECIPES, get_task_recipe

__all__ = [
    "DEFAULT_INSTRUCTION",
    "DEFAULT_MIX",
    "INSTRUCTION_VARIANTS",
    "DIFFICULTY_PRESETS",
    "STAGE2_APPLY_HINTS",
    "TASK_RECIPES",
    "DifficultyLevel",
    "DifficultySpec",
    "EnvironmentConfig",
    "EnvironmentGenerator",
    "SceneExportResult",
    "SpatialPlacer",
    "ValidationResult",
    "apply_checklist",
    "export_scenes",
    "get_task_recipe",
    "load_config",
    "load_difficulty_presets",
    "save_config",
    "save_difficulty_presets",
    "validate_scenario",
]
