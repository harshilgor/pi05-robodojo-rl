"""Save trajectories, simulator state, and episode metadata.

Input:  live EvalEnv / TaskEnv step callbacks (or post-hoc episode buffers)
Output: on-disk episode records consumed by stage_analyzer / failure_detector

Do NOT score success here — reuse official RoboDojo results unchanged.
Do NOT mark sim crashes as policy failures; set `invalid=True` instead.

Implementation lives in ``rl_training.rollout_logger`` (fast-track data
collection). Re-export here so stage06 failure analysis can share the same
on-disk schema without a second recorder.
"""

from __future__ import annotations

from rl_training.rollout_logger import (  # noqa: F401
    SCHEMA_VERSION,
    EpisodeOutcome,
    EpisodeProvenance,
    EpisodeRecord,
    RolloutLogger,
)
