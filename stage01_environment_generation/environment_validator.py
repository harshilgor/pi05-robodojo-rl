"""Lightweight layout gate for Stage 1 configs.

Heavy spatial reasoning lives in ``spatial_placer`` (placement-by-construction).
This module only verifies invariants — mainly for JSON-loaded configs that
bypassed the generator.
"""

from __future__ import annotations

from dataclasses import dataclass

from stage01_environment_generation.environment_config import EnvironmentConfig
from stage01_environment_generation.spatial_placer import (
    Footprint,
    PlacedObject,
    validate_placement,
)
from stage01_environment_generation.task_recipes import get_task_recipe


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reasons: list[str]
    config: EnvironmentConfig | None


def _config_to_placed(config: EnvironmentConfig) -> dict[str, PlacedObject]:
    """Map Push T EnvironmentConfig fields onto recipe labels."""
    from stage01_environment_generation.spatial_placer import FootprintKind

    recipe = get_task_recipe(config.task)
    by_label = {r.label: r for r in recipe.objects}
    # Push T field mapping; other tasks will need their own config schema later.
    field_xy = {
        "t": (config.object_xy, config.object_yaw),
        "target_t": (config.target_xy, config.target_yaw),
    }
    placed: dict[str, PlacedObject] = {}
    for label, (xy, yaw) in field_xy.items():
        rule = by_label.get(label)
        fp = (
            rule.footprint
            if rule is not None
            else Footprint(kind=FootprintKind.CIRCLE, radius_m=0.0)
        )
        placed[label] = PlacedObject(label=label, xy=xy, yaw=float(yaw), footprint=fp)
    return placed


def validate_scenario(
    config: EnvironmentConfig,
    *,
    repair: bool = False,
) -> ValidationResult:
    """Check spatial recipe invariants for a concrete config.

    ``repair`` is reserved; v1 is reject-only (placement should happen upstream).
    """
    del repair  # not implemented — placer prevents bad layouts at generation time
    reasons: list[str] = []
    try:
        recipe = get_task_recipe(config.task)
    except KeyError as exc:
        return ValidationResult(ok=False, reasons=[str(exc)], config=None)

    if config.split != "train":
        reasons.append("split_not_train")

    placed = _config_to_placed(config)
    reasons.extend(validate_placement(recipe, placed))

    ok = not reasons
    return ValidationResult(ok=ok, reasons=reasons, config=config if ok else None)
