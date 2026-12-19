"""Tests for Stage 1 scene export + curriculum mix."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stage01_environment_generation.apply_hints import STAGE2_APPLY_HINTS, apply_checklist
from stage01_environment_generation.environment_config import DifficultyLevel
from stage01_environment_generation.environment_generator import (
    DIFFICULTY_PRESETS,
    EnvironmentGenerator,
    load_difficulty_presets,
    save_difficulty_presets,
)
from stage01_environment_generation.scene_dataset import (
    allocate_counts,
    export_scenes,
)


class TestSceneDataset(unittest.TestCase):
    def test_allocate_counts_sums_to_n(self):
        counts = allocate_counts(10, {"easy": 0.3, "medium": 0.5, "hard": 0.2})
        self.assertEqual(sum(counts.values()), 10)
        self.assertIn(DifficultyLevel.MEDIUM, counts)

    def test_export_single_difficulty_writes_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scenes"
            result = export_scenes(out, n=5, start_seed=10_000, difficulty="easy")
            self.assertEqual(result.n, 5)
            self.assertTrue(result.manifest_path.is_file())
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["n"], 5)
            self.assertEqual(manifest["by_difficulty"], {"easy": 5})
            for path in result.paths:
                self.assertTrue(path.is_file())

    def test_export_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mix"
            result = export_scenes(
                out,
                n=10,
                start_seed=10_000,
                mix={"easy": 0.3, "medium": 0.5, "hard": 0.2},
            )
            self.assertEqual(result.n, 10)
            difficulties = {c.difficulty for c in result.configs}
            self.assertTrue(difficulties)  # at least one level present

    def test_sample_mix_api(self):
        gen = EnvironmentGenerator()
        configs = gen.sample_mix(
            8, {"easy": 0.5, "medium": 0.5}, start_seed=10_000
        )
        self.assertEqual(len(configs), 8)
        self.assertTrue(all(c.seed >= 10 for c in configs))

    def test_preset_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "presets.json"
            save_difficulty_presets(DIFFICULTY_PRESETS, path)
            loaded = load_difficulty_presets(path)
        self.assertEqual(
            loaded[DifficultyLevel.HARD].x_range,
            DIFFICULTY_PRESETS[DifficultyLevel.HARD].x_range,
        )

    def test_apply_hints_cover_knobs(self):
        keys = set(apply_checklist())
        self.assertIn("object_xy", keys)
        self.assertIn("block_friction", keys)
        self.assertEqual(len(STAGE2_APPLY_HINTS), len(keys))


if __name__ == "__main__":
    unittest.main()
