"""Aggregate failure statistics across tasks and conditions (SQLite OK at first).

Input:  per-episode FailureLabel + StageReport + condition tags + ckpt id
Output: skill/condition rows with rates, confidence, demo availability

Critical distinction:
  weakness  = skill fails often when attempted
  learning opportunity = partial progress / non-zero gradient signal

A 0% task with no progress is NOT automatically the top RL target.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .failure_detector import FailureLabel
from .stage_analyzer import PUSH_T_STAGES, StageReport


# ---------------------------------------------------------------------------
# Records / report rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeRecord:
    """One diagnostic episode ready for aggregation.

    ``conditions`` holds free-form tags used for slicing, e.g.
    ``{"initial_yaw_rad": 0.4, "target_x": 0.1, "target_y": -0.05}``.
    """

    episode_id: str
    label: FailureLabel
    stages: Mapping[str, bool]
    ckpt_id: str
    seed: int
    task: str = "push_t"
    conditions: Mapping[str, Any] = field(default_factory=dict)
    demo_available: bool = False

    @classmethod
    def from_parts(
        cls,
        *,
        episode_id: str,
        label: FailureLabel,
        stage_report: StageReport,
        ckpt_id: str,
        seed: int,
        task: str = "push_t",
        conditions: Mapping[str, Any] | None = None,
        demo_available: bool = False,
    ) -> EpisodeRecord:
        return cls(
            episode_id=episode_id,
            label=label,
            stages=dict(stage_report.stages_reached),
            ckpt_id=ckpt_id,
            seed=seed,
            task=task,
            conditions=dict(conditions or {}),
            demo_available=demo_available,
        )


@dataclass(frozen=True)
class MilestoneStats:
    """Conditional success at one milestone given the previous stage was reached.

    For the first milestone, the conditioning set is all valid episodes.
    """

    milestone: str
    n_attempts: int
    n_success: int
    n_failures: int
    success_rate: float
    rate_ci_low: float | None = None
    rate_ci_high: float | None = None

    @property
    def is_weak(self) -> bool:
        """Heuristic: often attempted and frequently fails when attempted."""
        return self.n_attempts >= 5 and self.success_rate < 0.5


@dataclass(frozen=True)
class FailureRateRow:
    label: str
    n: int
    rate: float


@dataclass(frozen=True)
class ConditionSliceRow:
    """Rates for one condition bucket (yaw bin, target cell, seed, …)."""

    bucket: str
    n_valid: int
    n_success: int
    success_rate: float
    label_rates: Mapping[str, float]
    rate_ci_low: float | None = None
    rate_ci_high: float | None = None


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------


def wilson_ci(
    n_success: int, n: int, z: float = 1.96
) -> tuple[float | None, float | None]:
    """Wilson score interval for a binomial proportion. None when n == 0."""
    if n <= 0:
        return None, None
    p = n_success / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4 * n * n))
    return max(0.0, center - margin), min(1.0, center + margin)


def _rate(n_success: int, n: int) -> float:
    return (n_success / n) if n else 0.0


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bin_label(value: float, edges: Sequence[float], labels: Sequence[str] | None) -> str:
    for i, edge in enumerate(edges):
        if value < edge:
            if labels is not None and i < len(labels):
                return labels[i]
            lo = "-inf" if i == 0 else f"{edges[i - 1]:g}"
            return f"[{lo}, {edge:g})"
    if labels is not None and len(labels) > len(edges):
        return labels[len(edges)]
    lo = f"{edges[-1]:g}" if edges else "-inf"
    return f"[{lo}, +inf)"


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id     TEXT PRIMARY KEY,
    task           TEXT NOT NULL,
    label          TEXT NOT NULL,
    ckpt_id        TEXT NOT NULL,
    seed           INTEGER NOT NULL,
    stages_json    TEXT NOT NULL,
    conditions_json TEXT NOT NULL,
    demo_available INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_episodes_ckpt ON episodes(ckpt_id);
CREATE INDEX IF NOT EXISTS idx_episodes_seed ON episodes(seed);
CREATE INDEX IF NOT EXISTS idx_episodes_task ON episodes(task);
CREATE INDEX IF NOT EXISTS idx_episodes_label ON episodes(label);
"""


class WeaknessTracker:
    """Persist episode diagnoses and answer cross-episode weakness questions.

    First deliverable: a milestone table with attempts / failures / conditional
    success rate. Later hooks estimate uncertainty and learning progress for
    the curriculum scheduler.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._path = ":memory:" if db_path is None else str(db_path)
        self._conn = sqlite3.connect(self._path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> WeaknessTracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- ingest -------------------------------------------------------------

    def record(self, episode: EpisodeRecord) -> None:
        """Insert or replace one episode. Invalid labels are stored but excluded
        from all rate denominators."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO episodes
                (episode_id, task, label, ckpt_id, seed,
                 stages_json, conditions_json, demo_available)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                episode.episode_id,
                episode.task,
                episode.label.value
                if isinstance(episode.label, FailureLabel)
                else str(episode.label),
                episode.ckpt_id,
                int(episode.seed),
                json.dumps(dict(episode.stages)),
                json.dumps(dict(episode.conditions)),
                1 if episode.demo_available else 0,
            ),
        )
        self._conn.commit()

    def record_many(self, episodes: Iterable[EpisodeRecord]) -> int:
        n = 0
        for ep in episodes:
            self.record(ep)
            n += 1
        return n

    # -- queries ------------------------------------------------------------

    def milestone_table(
        self,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
        seed: int | None = None,
        stages: Sequence[str] | None = None,
        with_ci: bool = True,
    ) -> list[MilestoneStats]:
        """Attempts / failures / conditional success rate for each milestone.

        Conditional definition for stage ``stages[i]``:
          attempts  = valid episodes that reached ``stages[i-1]``
                      (all valid episodes when i == 0)
          successes = those attempts that also reached ``stages[i]``
          failures  = attempts − successes
          rate      = successes / attempts
        """
        stage_order = tuple(stages) if stages is not None else PUSH_T_STAGES
        rows = self._fetch_valid(task=task, ckpt_id=ckpt_id, seed=seed)
        out: list[MilestoneStats] = []
        for i, name in enumerate(stage_order):
            if i == 0:
                attempted = rows
            else:
                prev = stage_order[i - 1]
                attempted = [r for r in rows if r["stages"].get(prev, False)]
            n_attempts = len(attempted)
            n_success = sum(1 for r in attempted if r["stages"].get(name, False))
            n_failures = n_attempts - n_success
            lo = hi = None
            if with_ci:
                lo, hi = wilson_ci(n_success, n_attempts)
            out.append(
                MilestoneStats(
                    milestone=name,
                    n_attempts=n_attempts,
                    n_success=n_success,
                    n_failures=n_failures,
                    success_rate=_rate(n_success, n_attempts),
                    rate_ci_low=lo,
                    rate_ci_high=hi,
                )
            )
        return out

    def conditional_rate(
        self,
        success_stage: str,
        given_stage: str,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
        seed: int | None = None,
    ) -> MilestoneStats:
        """P(success_stage | given_stage) over valid episodes.

        Example: alignment after the block moved →
        ``conditional_rate("orientation_ok", "moved")``.
        """
        rows = self._fetch_valid(task=task, ckpt_id=ckpt_id, seed=seed)
        attempted = [r for r in rows if r["stages"].get(given_stage, False)]
        n_attempts = len(attempted)
        n_success = sum(1 for r in attempted if r["stages"].get(success_stage, False))
        lo, hi = wilson_ci(n_success, n_attempts)
        return MilestoneStats(
            milestone=f"{success_stage}|{given_stage}",
            n_attempts=n_attempts,
            n_success=n_success,
            n_failures=n_attempts - n_success,
            success_rate=_rate(n_success, n_attempts),
            rate_ci_low=lo,
            rate_ci_high=hi,
        )

    def failure_label_table(
        self,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
        seed: int | None = None,
    ) -> list[FailureRateRow]:
        """Frequency of each FailureLabel among valid episodes."""
        rows = self._fetch_valid(task=task, ckpt_id=ckpt_id, seed=seed)
        n = len(rows)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        out: list[FailureRateRow] = []
        for lab in FailureLabel:
            if lab == FailureLabel.INVALID_EPISODE:
                continue
            c = counts.get(lab.value, 0)
            out.append(FailureRateRow(label=lab.value, n=c, rate=_rate(c, n)))
        return out

    def slice_by_condition(
        self,
        condition_key: str,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
        seed: int | None = None,
        numeric_edges: Sequence[float] | None = None,
        bin_labels: Sequence[str] | None = None,
        with_ci: bool = True,
    ) -> list[ConditionSliceRow]:
        """Group valid episodes by a condition tag.

        Pass ``numeric_edges`` to bin continuous keys (e.g. initial yaw).
        Without edges, values are stringified as discrete buckets (seeds,
        target cells, etc.).
        """
        rows = self._fetch_valid(task=task, ckpt_id=ckpt_id, seed=seed)
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            raw = r["conditions"].get(condition_key)
            if numeric_edges is not None:
                num = _as_float(raw)
                if num is None:
                    bucket = "missing"
                else:
                    bucket = _bin_label(num, numeric_edges, bin_labels)
            else:
                bucket = "missing" if raw is None else str(raw)
            buckets.setdefault(bucket, []).append(r)

        out: list[ConditionSliceRow] = []
        for bucket, group in sorted(buckets.items(), key=lambda kv: kv[0]):
            n_valid = len(group)
            n_success = sum(1 for r in group if r["label"] == FailureLabel.SUCCESS.value)
            label_counts: dict[str, int] = {}
            for r in group:
                label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1
            label_rates = {
                lab: _rate(c, n_valid) for lab, c in sorted(label_counts.items())
            }
            lo = hi = None
            if with_ci:
                lo, hi = wilson_ci(n_success, n_valid)
            out.append(
                ConditionSliceRow(
                    bucket=bucket,
                    n_valid=n_valid,
                    n_success=n_success,
                    success_rate=_rate(n_success, n_valid),
                    label_rates=label_rates,
                    rate_ci_low=lo,
                    rate_ci_high=hi,
                )
            )
        return out

    def slice_by_seed(
        self,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
    ) -> list[ConditionSliceRow]:
        """Per-seed success / label rates — check consistency across seeds."""
        rows = self._fetch_valid(task=task, ckpt_id=ckpt_id, seed=None)
        by_seed: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_seed.setdefault(str(r["seed"]), []).append(r)

        out: list[ConditionSliceRow] = []
        for bucket, group in sorted(by_seed.items(), key=lambda kv: int(kv[0])):
            n_valid = len(group)
            n_success = sum(1 for r in group if r["label"] == FailureLabel.SUCCESS.value)
            label_counts: dict[str, int] = {}
            for r in group:
                label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1
            lo, hi = wilson_ci(n_success, n_valid)
            out.append(
                ConditionSliceRow(
                    bucket=bucket,
                    n_valid=n_valid,
                    n_success=n_success,
                    success_rate=_rate(n_success, n_valid),
                    label_rates={
                        lab: _rate(c, n_valid)
                        for lab, c in sorted(label_counts.items())
                    },
                    rate_ci_low=lo,
                    rate_ci_high=hi,
                )
            )
        return out

    def learning_progress(
        self,
        prev_ckpt: str,
        next_ckpt: str,
        *,
        task: str = "push_t",
        stages: Sequence[str] | None = None,
    ) -> list[tuple[str, float, float, float]]:
        """Per-milestone rate delta between two checkpoints.

        Returns ``(milestone, rate_prev, rate_next, delta)``. Positive delta
        is evidence of learnability on that skill for the curriculum scheduler.
        """
        prev = {
            m.milestone: m.success_rate
            for m in self.milestone_table(
                task=task, ckpt_id=prev_ckpt, stages=stages, with_ci=False
            )
        }
        nxt = {
            m.milestone: m.success_rate
            for m in self.milestone_table(
                task=task, ckpt_id=next_ckpt, stages=stages, with_ci=False
            )
        }
        names = tuple(stages) if stages is not None else PUSH_T_STAGES
        return [
            (name, prev.get(name, 0.0), nxt.get(name, 0.0), nxt.get(name, 0.0) - prev.get(name, 0.0))
            for name in names
        ]

    def n_invalid(
        self,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
        seed: int | None = None,
    ) -> int:
        return len(self._fetch(task=task, ckpt_id=ckpt_id, seed=seed, valid_only=False)) - len(
            self._fetch_valid(task=task, ckpt_id=ckpt_id, seed=seed)
        )

    def demo_availability(
        self,
        *,
        task: str = "push_t",
        ckpt_id: str | None = None,
    ) -> dict[str, tuple[int, int]]:
        """Per failure label: (n_with_demo, n_total_valid_with_label)."""
        rows = self._fetch_valid(task=task, ckpt_id=ckpt_id)
        out: dict[str, list[int]] = {}
        for r in rows:
            lab = r["label"]
            pair = out.setdefault(lab, [0, 0])
            pair[1] += 1
            if r["demo_available"]:
                pair[0] += 1
        return {k: (v[0], v[1]) for k, v in sorted(out.items())}

    # -- formatting ---------------------------------------------------------

    @staticmethod
    def format_milestone_table(rows: Sequence[MilestoneStats]) -> str:
        """Plain-text table for notebooks / pilot inspection."""
        header = (
            f"{'milestone':<16} {'attempts':>8} {'failures':>8} "
            f"{'successes':>9} {'rate':>8} {'95% CI':>16}"
        )
        lines = [header, "-" * len(header)]
        for r in rows:
            if r.rate_ci_low is None or r.rate_ci_high is None:
                ci = "—"
            else:
                ci = f"[{r.rate_ci_low:.2f}, {r.rate_ci_high:.2f}]"
            lines.append(
                f"{r.milestone:<16} {r.n_attempts:8d} {r.n_failures:8d} "
                f"{r.n_success:9d} {r.success_rate:8.2%} {ci:>16}"
            )
        return "\n".join(lines)

    # -- internals ----------------------------------------------------------

    def _fetch_valid(
        self,
        *,
        task: str,
        ckpt_id: str | None,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        return self._fetch(task=task, ckpt_id=ckpt_id, seed=seed, valid_only=True)

    def _fetch(
        self,
        *,
        task: str,
        ckpt_id: str | None,
        seed: int | None,
        valid_only: bool,
    ) -> list[dict[str, Any]]:
        clauses = ["task = ?"]
        params: list[Any] = [task]
        if ckpt_id is not None:
            clauses.append("ckpt_id = ?")
            params.append(ckpt_id)
        if seed is not None:
            clauses.append("seed = ?")
            params.append(seed)
        if valid_only:
            clauses.append("label != ?")
            params.append(FailureLabel.INVALID_EPISODE.value)
        sql = f"SELECT * FROM episodes WHERE {' AND '.join(clauses)}"
        cur = self._conn.execute(sql, params)
        out: list[dict[str, Any]] = []
        for row in cur.fetchall():
            out.append(
                {
                    "episode_id": row["episode_id"],
                    "task": row["task"],
                    "label": row["label"],
                    "ckpt_id": row["ckpt_id"],
                    "seed": int(row["seed"]),
                    "stages": json.loads(row["stages_json"]),
                    "conditions": json.loads(row["conditions_json"]),
                    "demo_available": bool(row["demo_available"]),
                }
            )
        return out
