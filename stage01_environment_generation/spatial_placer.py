"""Task-agnostic spatial placement for RoboDojo training layouts.

Idea (same as a dedicated placement library): objects have footprints and are
placed in order into *free space* so they never overlap or sit in weird poses.

Architecture
------------
1. ``Footprint`` — how much table space an object occupies (circle or AABB).
2. ``ObjectPlacementRule`` — one object: label, footprint, which XY/yaw ranges
   to use, clearance rules, placement order.
3. ``TaskSpatialRecipe`` — declarative list of rules for one RoboDojo task.
4. ``SpatialPlacer`` — engine that places any recipe (no task-specific code).

Adding a new RoboDojo task should mean **registering a recipe**, not rewriting
this engine. Later, recipes can be drafted from RoboDojo task YAML labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol

import numpy as np


class FootprintKind(str, Enum):
    CIRCLE = "circle"
    AABB = "aabb"  # axis-aligned box on the table (xy)


@dataclass(frozen=True)
class Footprint:
    """2D occupancy on the table plane (z ignored for Stage 1)."""

    kind: FootprintKind
    # CIRCLE: radius_m. AABB: half_extents (hx, hy) in meters.
    radius_m: float = 0.0
    half_extents_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.kind is FootprintKind.CIRCLE and self.radius_m < 0:
            raise ValueError("circle radius must be >= 0")
        if self.kind is FootprintKind.AABB:
            hx, hy = self.half_extents_m
            if hx < 0 or hy < 0:
                raise ValueError("AABB half extents must be >= 0")

    def clearance_radius(self) -> float:
        """Conservative radius used for pairwise separation checks."""
        if self.kind is FootprintKind.CIRCLE:
            return float(self.radius_m)
        hx, hy = self.half_extents_m
        return float(np.hypot(hx, hy))


@dataclass(frozen=True)
class TableBounds:
    x_range: tuple[float, float]
    y_range: tuple[float, float]

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x_range[0] + margin <= x <= self.x_range[1] - margin
            and self.y_range[0] + margin <= y <= self.y_range[1] - margin
        )


@dataclass(frozen=True)
class ObjectPlacementRule:
    """Declarative rule for placing one named object (RoboDojo label)."""

    label: str
    footprint: Footprint
    # Keys into a RangeProvider (e.g. DifficultySpec field names), or None → table.
    x_range_key: str | None = None
    y_range_key: str | None = None
    yaw_range_key: str | None = None
    # Must stay this far (center distance) from these already-placed labels.
    clear_of: tuple[str, ...] = ()
    min_clearance_m: float | None = None  # None → recipe default
    # If True, reject poses closer than min_start_separation_m to clear_of[0]
    # *goal* (useful so Push T is not already solved).
    avoid_already_solved: bool = False
    min_start_separation_m: float | None = None
    place_order: int = 0


@dataclass(frozen=True)
class TaskSpatialRecipe:
    """Per-task placement program — data, not code."""

    task: str
    table: TableBounds
    objects: tuple[ObjectPlacementRule, ...]
    default_min_clearance_m: float = 0.03
    max_placement_tries: int = 64

    def ordered_rules(self) -> list[ObjectPlacementRule]:
        return sorted(self.objects, key=lambda r: (r.place_order, r.label))


@dataclass(frozen=True)
class PlacedObject:
    label: str
    xy: tuple[float, float]
    yaw: float
    footprint: Footprint


@dataclass(frozen=True)
class PlacementResult:
    task: str
    placed: dict[str, PlacedObject]
    tries_used: dict[str, int] = field(default_factory=dict)


class RangeProvider(Protocol):
    """Anything that can supply named (low, high) ranges — e.g. DifficultySpec."""

    def get_range(self, key: str) -> tuple[float, float]: ...


class MappingRangeProvider:
    """Adapter: dict-like or object with attributes → RangeProvider."""

    def __init__(self, source: Mapping[str, tuple[float, float]] | object) -> None:
        self._source = source

    def get_range(self, key: str) -> tuple[float, float]:
        if isinstance(self._source, Mapping):
            if key not in self._source:
                raise KeyError(key)
            pair = self._source[key]
        else:
            if not hasattr(self._source, key):
                raise KeyError(key)
            pair = getattr(self._source, key)
        low, high = float(pair[0]), float(pair[1])
        return low, high


def center_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def footprints_overlap(
    a_xy: tuple[float, float],
    a_fp: Footprint,
    b_xy: tuple[float, float],
    b_fp: Footprint,
    *,
    min_clearance_m: float,
) -> bool:
    """True if centers are closer than r_a + r_b + clearance (conservative)."""
    need = a_fp.clearance_radius() + b_fp.clearance_radius() + min_clearance_m
    return center_distance(a_xy, b_xy) < need


class SpatialPlacer:
    """Generic engine: recipe + ranges + rng → non-overlapping placements."""

    def place(
        self,
        recipe: TaskSpatialRecipe,
        ranges: RangeProvider | Mapping[str, tuple[float, float]] | object,
        rng: np.random.Generator,
    ) -> PlacementResult:
        provider: RangeProvider
        if hasattr(ranges, "get_range"):
            provider = ranges  # type: ignore[assignment]
        else:
            provider = MappingRangeProvider(ranges)

        placed: dict[str, PlacedObject] = {}
        tries_used: dict[str, int] = {}

        for rule in recipe.ordered_rules():
            obj, n_tries = self._place_one(recipe, rule, provider, rng, placed)
            placed[rule.label] = obj
            tries_used[rule.label] = n_tries

        return PlacementResult(task=recipe.task, placed=placed, tries_used=tries_used)

    def _place_one(
        self,
        recipe: TaskSpatialRecipe,
        rule: ObjectPlacementRule,
        provider: RangeProvider,
        rng: np.random.Generator,
        already: Mapping[str, PlacedObject],
    ) -> tuple[PlacedObject, int]:
        x_range = self._resolve_xy_range(rule.x_range_key, recipe.table.x_range, provider)
        y_range = self._resolve_xy_range(rule.y_range_key, recipe.table.y_range, provider)
        yaw_range = (
            provider.get_range(rule.yaw_range_key)
            if rule.yaw_range_key
            else (0.0, 0.0)
        )
        clearance = (
            recipe.default_min_clearance_m
            if rule.min_clearance_m is None
            else float(rule.min_clearance_m)
        )
        margin = rule.footprint.clearance_radius()

        for attempt in range(1, recipe.max_placement_tries + 1):
            x = float(rng.uniform(x_range[0], x_range[1]))
            y = float(rng.uniform(y_range[0], y_range[1]))
            yaw = float(rng.uniform(yaw_range[0], yaw_range[1]))
            xy = (x, y)

            if not recipe.table.contains_point(x, y, margin=margin):
                continue

            if not self._satisfies_clearance(rule, xy, clearance, already):
                continue

            if rule.avoid_already_solved and rule.clear_of:
                ref = already.get(rule.clear_of[0])
                if ref is not None:
                    min_sep = float(
                        rule.min_start_separation_m
                        if rule.min_start_separation_m is not None
                        else clearance
                    )
                    if center_distance(xy, ref.xy) < min_sep:
                        continue

            return (
                PlacedObject(
                    label=rule.label,
                    xy=xy,
                    yaw=yaw,
                    footprint=rule.footprint,
                ),
                attempt,
            )

        raise RuntimeError(
            f"Failed to place '{rule.label}' for task '{recipe.task}' after "
            f"{recipe.max_placement_tries} tries. Widen ranges or reduce footprints."
        )

    @staticmethod
    def _resolve_xy_range(
        key: str | None,
        table_axis: tuple[float, float],
        provider: RangeProvider,
    ) -> tuple[float, float]:
        if key is None:
            return table_axis
        return provider.get_range(key)

    @staticmethod
    def _satisfies_clearance(
        rule: ObjectPlacementRule,
        xy: tuple[float, float],
        clearance: float,
        already: Mapping[str, PlacedObject],
    ) -> bool:
        labels = rule.clear_of or tuple(already.keys())
        for lab in labels:
            other = already.get(lab)
            if other is None:
                continue
            if footprints_overlap(
                xy, rule.footprint, other.xy, other.footprint, min_clearance_m=clearance
            ):
                return False
        return True


def validate_placement(
    recipe: TaskSpatialRecipe,
    placed: Mapping[str, PlacedObject],
) -> list[str]:
    """Return reason codes if a finished layout violates recipe invariants."""
    reasons: list[str] = []
    by_label = dict(placed)
    for rule in recipe.objects:
        obj = by_label.get(rule.label)
        if obj is None:
            reasons.append(f"missing:{rule.label}")
            continue
        margin = obj.footprint.clearance_radius()
        if not recipe.table.contains_point(obj.xy[0], obj.xy[1], margin=margin):
            reasons.append(f"out_of_table:{rule.label}")
        clearance = (
            recipe.default_min_clearance_m
            if rule.min_clearance_m is None
            else float(rule.min_clearance_m)
        )
        for lab in rule.clear_of or ():
            other = by_label.get(lab)
            if other is None:
                continue
            if footprints_overlap(
                obj.xy, obj.footprint, other.xy, other.footprint, min_clearance_m=clearance
            ):
                reasons.append(f"overlap:{rule.label}:{lab}")
            if rule.avoid_already_solved:
                min_sep = float(
                    rule.min_start_separation_m
                    if rule.min_start_separation_m is not None
                    else clearance
                )
                if center_distance(obj.xy, other.xy) < min_sep:
                    reasons.append(f"already_solved:{rule.label}:{lab}")
    return reasons
