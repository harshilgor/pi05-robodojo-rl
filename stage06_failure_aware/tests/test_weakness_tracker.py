"""Unit tests for cross-episode weakness aggregation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from stage06_failure_aware.failure_detector import FailureLabel
from stage06_failure_aware.stage_analyzer import StageReport
from stage06_failure_aware.weakness_tracker import (
    EpisodeRecord,
    WeaknessTracker,
    wilson_ci,
)


def _stages(**flags: bool) -> dict[str, bool]:
    base = {
        "reached": False,
        "contacted": False,
        "moved": False,
        "position_ok": False,
        "orientation_ok": False,
        "retreated": False,
        "success": False,
    }
    base.update(flags)
    return base


def _ep(
    eid: str,
    label: FailureLabel,
    stages: dict[str, bool],
    *,
    ckpt: str = "ckpt0",
    seed: int = 0,
    conditions: dict | None = None,
    demo: bool = False,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=eid,
        label=label,
        stages=stages,
        ckpt_id=ckpt,
        seed=seed,
        conditions=conditions or {},
        demo_available=demo,
    )


class TestWilsonCI(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(wilson_ci(0, 0), (None, None))

    def test_bounds(self):
        lo, hi = wilson_ci(8, 10)
        assert lo is not None and hi is not None
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)


class TestWeaknessTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = WeaknessTracker()

    def tearDown(self) -> None:
        self.tracker.close()

    def test_invalid_excluded_from_milestone_table(self):
        self.tracker.record(
            _ep(
                "bad",
                FailureLabel.INVALID_EPISODE,
                _stages(),
            )
        )
        self.tracker.record(
            _ep(
                "ok",
                FailureLabel.APPROACH_FAILURE,
                _stages(),
            )
        )
        table = self.tracker.milestone_table()
        reached = next(r for r in table if r.milestone == "reached")
        self.assertEqual(reached.n_attempts, 1)
        self.assertEqual(self.tracker.n_invalid(), 1)

    def test_milestone_conditional_rates(self):
        # 4 valid episodes:
        # 1) fails at approach
        # 2) reaches moved, fails alignment (position ok, ori not)
        # 3) reaches moved + position + ori, fails retreat
        # 4) full success
        self.tracker.record_many(
            [
                _ep("a", FailureLabel.APPROACH_FAILURE, _stages()),
                _ep(
                    "b",
                    FailureLabel.ALIGNMENT_FAILURE,
                    _stages(
                        reached=True,
                        contacted=True,
                        moved=True,
                        position_ok=True,
                    ),
                ),
                _ep(
                    "c",
                    FailureLabel.COMPLETION_FAILURE,
                    _stages(
                        reached=True,
                        contacted=True,
                        moved=True,
                        position_ok=True,
                        orientation_ok=True,
                    ),
                ),
                _ep(
                    "d",
                    FailureLabel.SUCCESS,
                    _stages(
                        reached=True,
                        contacted=True,
                        moved=True,
                        position_ok=True,
                        orientation_ok=True,
                        retreated=True,
                        success=True,
                    ),
                ),
            ]
        )
        table = {r.milestone: r for r in self.tracker.milestone_table()}

        self.assertEqual(table["reached"].n_attempts, 4)
        self.assertEqual(table["reached"].n_success, 3)
        self.assertEqual(table["reached"].n_failures, 1)
        self.assertAlmostEqual(table["reached"].success_rate, 0.75)

        # Among those who contacted (3), all moved
        self.assertEqual(table["moved"].n_attempts, 3)
        self.assertEqual(table["moved"].n_success, 3)

        # Among position_ok (3), 2 got orientation_ok
        self.assertEqual(table["orientation_ok"].n_attempts, 3)
        self.assertEqual(table["orientation_ok"].n_success, 2)
        self.assertAlmostEqual(table["orientation_ok"].success_rate, 2 / 3)

        # Among orientation_ok (2), 1 retreated
        self.assertEqual(table["retreated"].n_attempts, 2)
        self.assertEqual(table["retreated"].n_success, 1)

    def test_alignment_given_moved(self):
        """How often does alignment fail after the block was moved?"""
        self.tracker.record_many(
            [
                _ep(
                    "moved_bad_ori",
                    FailureLabel.ALIGNMENT_FAILURE,
                    _stages(reached=True, contacted=True, moved=True, position_ok=True),
                ),
                _ep(
                    "moved_ok_ori",
                    FailureLabel.SUCCESS,
                    _stages(
                        reached=True,
                        contacted=True,
                        moved=True,
                        position_ok=True,
                        orientation_ok=True,
                        retreated=True,
                        success=True,
                    ),
                ),
                # never moved — must not enter the denominator
                _ep(
                    "no_move",
                    FailureLabel.CONTACT_FAILURE,
                    _stages(reached=True, contacted=True),
                ),
            ]
        )
        stats = self.tracker.conditional_rate("orientation_ok", "moved")
        self.assertEqual(stats.n_attempts, 2)
        self.assertEqual(stats.n_success, 1)
        self.assertAlmostEqual(stats.success_rate, 0.5)

    def test_slice_by_initial_yaw(self):
        self.tracker.record_many(
            [
                _ep(
                    "small",
                    FailureLabel.SUCCESS,
                    _stages(reached=True, success=True),
                    conditions={"initial_yaw_rad": 0.05},
                ),
                _ep(
                    "large_fail",
                    FailureLabel.ALIGNMENT_FAILURE,
                    _stages(reached=True, contacted=True, moved=True),
                    conditions={"initial_yaw_rad": 0.9},
                ),
                _ep(
                    "large_fail2",
                    FailureLabel.ALIGNMENT_FAILURE,
                    _stages(reached=True, contacted=True, moved=True),
                    conditions={"initial_yaw_rad": 1.1},
                ),
            ]
        )
        rows = self.tracker.slice_by_condition(
            "initial_yaw_rad",
            numeric_edges=(0.3, 0.8),
            bin_labels=("small", "medium", "large"),
        )
        by_bucket = {r.bucket: r for r in rows}
        self.assertEqual(by_bucket["small"].n_valid, 1)
        self.assertAlmostEqual(by_bucket["small"].success_rate, 1.0)
        self.assertEqual(by_bucket["large"].n_valid, 2)
        self.assertAlmostEqual(by_bucket["large"].success_rate, 0.0)
        self.assertAlmostEqual(
            by_bucket["large"].label_rates["alignment_failure"], 1.0
        )

    def test_slice_by_seed_consistency(self):
        self.tracker.record_many(
            [
                _ep("s0a", FailureLabel.SUCCESS, _stages(success=True), seed=0),
                _ep("s0b", FailureLabel.SUCCESS, _stages(success=True), seed=0),
                _ep(
                    "s1a",
                    FailureLabel.APPROACH_FAILURE,
                    _stages(),
                    seed=1,
                ),
                _ep(
                    "s1b",
                    FailureLabel.APPROACH_FAILURE,
                    _stages(),
                    seed=1,
                ),
            ]
        )
        rows = {r.bucket: r for r in self.tracker.slice_by_seed()}
        self.assertAlmostEqual(rows["0"].success_rate, 1.0)
        self.assertAlmostEqual(rows["1"].success_rate, 0.0)

    def test_learning_progress(self):
        self.tracker.record(
            _ep(
                "old",
                FailureLabel.APPROACH_FAILURE,
                _stages(),
                ckpt="v1",
            )
        )
        self.tracker.record(
            _ep(
                "new",
                FailureLabel.SUCCESS,
                _stages(
                    reached=True,
                    contacted=True,
                    moved=True,
                    position_ok=True,
                    orientation_ok=True,
                    retreated=True,
                    success=True,
                ),
                ckpt="v2",
            )
        )
        progress = {
            name: delta
            for name, _p, _n, delta in self.tracker.learning_progress("v1", "v2")
        }
        self.assertAlmostEqual(progress["reached"], 1.0)
        self.assertAlmostEqual(progress["success"], 1.0)

    def test_from_parts_and_format(self):
        report = StageReport(
            stages_reached=_stages(reached=True, contacted=True),
            first_missed="moved",
            conditional_hint="Broke at 'moved'",
        )
        rec = EpisodeRecord.from_parts(
            episode_id="p1",
            label=FailureLabel.CONTACT_FAILURE,
            stage_report=report,
            ckpt_id="ckpt0",
            seed=3,
            conditions={"target_x": 0.1},
        )
        self.tracker.record(rec)
        text = WeaknessTracker.format_milestone_table(self.tracker.milestone_table())
        self.assertIn("milestone", text)
        self.assertIn("reached", text)

    def test_sqlite_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weak.db"
            full = _stages(
                reached=True,
                contacted=True,
                moved=True,
                position_ok=True,
                orientation_ok=True,
                retreated=True,
                success=True,
            )
            with WeaknessTracker(path) as t:
                t.record(_ep("persist", FailureLabel.SUCCESS, full))
            with WeaknessTracker(path) as t2:
                table = {r.milestone: r for r in t2.milestone_table()}
                self.assertEqual(table["success"].n_attempts, 1)
                self.assertEqual(table["success"].n_success, 1)
                self.assertEqual(table["reached"].n_attempts, 1)

    def test_demo_availability(self):
        self.tracker.record(
            _ep(
                "d1",
                FailureLabel.ALIGNMENT_FAILURE,
                _stages(reached=True, moved=True, position_ok=True),
                demo=True,
            )
        )
        self.tracker.record(
            _ep(
                "d2",
                FailureLabel.ALIGNMENT_FAILURE,
                _stages(reached=True, moved=True, position_ok=True),
                demo=False,
            )
        )
        avail = self.tracker.demo_availability()
        self.assertEqual(avail["alignment_failure"], (1, 2))


if __name__ == "__main__":
    unittest.main()
