"""Failure-Aware RL Curriculum Engine.

Diagnose where RoboDojo-adapted π0.5 breaks down, aggregate weaknesses,
prioritize learnable skills, and feed targeted Isaac Lab scenarios into RL.

Module I/O contracts (do not blur these boundaries):

  rollout_logger       sim episode  →  stored trajectory + metadata
  stage_analyzer       trajectory   →  milestone / stage-completion flags
  failure_detector     trajectory + stages  →  observable failure label
  weakness_tracker     many labels  →  aggregated skill / condition stats
  curriculum_scheduler stats        →  ranked training targets
  scenario_generator   target skill →  valid training scenario configs
  training_coordinator target batch →  RL run + re-eval hooks

Layer A (this package, first): deterministic Isaac ground-truth rules.
Layer B (later): optional VLM explanations — never treated as ground truth.
Layer C (later): learned failure predictor (e.g. SAFE-style) — optional.
"""

from .failure_detector import (
    FailureLabel,
    PushTEpisodeSnapshot,
    classify_push_t_failure,
)
from .weakness_tracker import (
    EpisodeRecord,
    MilestoneStats,
    WeaknessTracker,
)

__all__ = [
    "EpisodeRecord",
    "FailureLabel",
    "MilestoneStats",
    "PushTEpisodeSnapshot",
    "WeaknessTracker",
    "classify_push_t_failure",
]
