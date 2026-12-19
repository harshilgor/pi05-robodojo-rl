"""Unit tests for Stage 1 config + generator knobs (no Isaac)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from stage01_environment_generation.environment_config import (
    DifficultyLevel,
    EnvironmentConfig,
    load_config,
    save_config,
)
from stage01_environment_generation.environment_generator import EnvironmentGenerator


class TestKnobsAndGenerator(unittest.TestCase):
    def test_deterministic_sample(self):
        gen = EnvironmentGenerator()
        a = gen.sample(DifficultyLevel.HARD, seed=10042)
        b = gen.sample(DifficultyLevel.HARD, seed=10042)
        self.assertEqual(a, b)
        self.assertEqual(len(a.robot_joint_delta), 7)
        self.assertGreaterEqual(a.block_friction, 0.0)
        self.assertGreaterEqual(a.block_mass, 0.0)

    def test_easy_vs_hard_instruction_pool(self):
        gen = EnvironmentGenerator()
        easy = gen.sample(DifficultyLevel.EASY, seed=10042)
        # Easy pool is a single canonical instruction.
        self.assertIn("T-shaped", easy.instruction)

    def test_json_roundtrip_includes_new_knobs(self):
        gen = EnvironmentGenerator()
        cfg = gen.sample(DifficultyLevel.MEDIUM, seed=10050)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            save_config(cfg, path)
            loaded = load_config(path)
        self.assertEqual(loaded, cfg)
        self.assertEqual(loaded.schema_version, 2)

    def test_from_dict_backfills_v1_payload(self):
        legacy = {
            "seed": 10060,
            "difficulty": "easy",
            "object_xy": [0.01, -0.02],
            "object_yaw": 0.1,
            "target_xy": [0.0, 0.0],
            "target_yaw": 0.0,
            "schema_version": 1,
            "task": "push_T",
            "split": "train",
            "instruction": "Push the T-shaped block to align it precisely with the gray T-shaped pad.",
        }
        cfg = EnvironmentConfig.from_dict(legacy)
        self.assertEqual(len(cfg.robot_joint_delta), 7)
        self.assertEqual(cfg.block_friction, 0.5)

    def test_held_out_seed_blocked(self):
        gen = EnvironmentGenerator()
        with self.assertRaises(ValueError):
            gen.sample(DifficultyLevel.EASY, seed=0)


if __name__ == "__main__":
    unittest.main()
