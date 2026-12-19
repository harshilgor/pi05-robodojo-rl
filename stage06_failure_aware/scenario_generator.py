"""Generate physically valid Isaac Lab / RoboDojo-training task variations.

Input:  TrainingTarget (skill, difficulty band)
Output: EnvironmentConfig batch for stage01 / training sim ONLY

Rule: vary ONE factor family at a time first (e.g. initial yaw for alignment)
so you can attribute improvement. Never mutate official eval layouts here.
"""

from __future__ import annotations

# TODO: map FailureLabel → parameter knobs (yaw range, friction, clearance, …)
# TODO: validity checks via stage01 environment_validator
