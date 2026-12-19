"""Stage 2 — in-episode trajectory builder (delegates to rl_training)."""

from __future__ import annotations

from rl_training.rollout_logger import (  # noqa: F401
    EpisodeOutcome,
    EpisodeProvenance,
    EpisodeRecord,
    RolloutLogger as TrajectoryRecorder,
)
