"""Tests for task-agnostic spatial placement."""

from __future__ import annotations

import unittest

import numpy as np

from stage01_environment_generation.environment_config import DifficultyLevel
from stage01_environment_generation.environment_generator import EnvironmentGenerator
from stage01_environment_generation.environment_validator import validate_scenario
from stage01_environment_generation.spatial_placer import (
    SpatialPlacer,
    center_distance,
    validate_placement,
)
from stage01_environment_generation.task_recipes import (
    PUSH_T_RECIPE,
    STACK_BOWLS_RECIPE,
    get_task_recipe,
)


class TestSpatialPlacer(unittest.TestCase):
    def test_push_t_never_too_close(self):
        gen = EnvironmentGenerator()
        for seed in range(10000, 10040):
            cfg = gen.sample(DifficultyLevel.HARD, seed=seed)
            dist = center_distance(cfg.object_xy, cfg.target_xy)
            self.assertGreaterEqual(dist, 0.03 - 1e-9)
            result = validate_scenario(cfg)
            self.assertTrue(result.ok, msg=result.reasons)

    def test_all_difficulties_place_reliably(self):
        gen = EnvironmentGenerator()
        for level in DifficultyLevel:
            for seed in range(10000, 10020):
                cfg = gen.sample_validated(level, seed=seed)
                self.assertEqual(cfg.difficulty, level)
                self.assertTrue(validate_scenario(cfg).ok)

    def test_deterministic_with_placer(self):
        gen = EnvironmentGenerator()
        a = gen.sample(DifficultyLevel.MEDIUM, seed=10042)
        b = gen.sample(DifficultyLevel.MEDIUM, seed=10042)
        self.assertEqual(a, b)

    def test_stack_bowls_recipe_places_three(self):
        placer = SpatialPlacer()
        rng = np.random.default_rng(0)
        ranges = {
            "x_range": (-0.15, 0.15),
            "y_range": (-0.10, 0.10),
            "yaw_range": (-0.5, 0.5),
        }
        result = placer.place(STACK_BOWLS_RECIPE, ranges, rng)
        self.assertEqual(set(result.placed), {"bowl_1", "bowl_2", "bowl_3"})
        reasons = validate_placement(STACK_BOWLS_RECIPE, result.placed)
        self.assertEqual(reasons, [])

    def test_recipe_registry(self):
        self.assertEqual(get_task_recipe("push_T").task, "push_T")
        self.assertIs(get_task_recipe("push_T"), PUSH_T_RECIPE)

    def test_validator_rejects_overlapping_manual_config(self):
        gen = EnvironmentGenerator()
        cfg = gen.sample(DifficultyLevel.EASY, seed=10042)
        # Force overlap by reconstructing with identical XY (bypass generator).
        from dataclasses import replace

        bad = replace(cfg, object_xy=cfg.target_xy)
        result = validate_scenario(bad)
        self.assertFalse(result.ok)
        self.assertTrue(any("overlap" in r or "already_solved" in r for r in result.reasons))


if __name__ == "__main__":
    unittest.main()
