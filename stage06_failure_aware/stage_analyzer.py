"""Detect task milestones and where progress stopped.

Input:  logged episode trajectory (poses, contacts, official flags)
Output: stage-completion vector + first failing stage

For Push T, stages of interest:
  reached → contacted → moved → position_ok → orientation_ok → retreated → success

Conditional rates like P(aligned | lifted) belong in weakness_tracker, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

from .failure_detector import PushTEpisodeSnapshot


PUSH_T_STAGES = (
    "reached",
    "contacted",
    "moved",
    "position_ok",
    "orientation_ok",
    "retreated",
    "success",
)


@dataclass(frozen=True)
class StageReport:
    stages_reached: dict[str, bool]
    first_missed: str | None
    conditional_hint: str


def analyze_push_t_stages(ep: PushTEpisodeSnapshot) -> StageReport:
    stages = {
        "reached": ep.gripper_reached_block,
        "contacted": ep.block_contacted,
        "moved": ep.block_moved,
        "position_ok": ep.position_within_7mm,
        "orientation_ok": ep.orientation_aligned,
        "retreated": ep.robot_back_to_origin,
        "success": ep.success,
    }
    first_missed = next((name for name, ok in stages.items() if not ok), None)
    return StageReport(
        stages_reached=stages,
        first_missed=first_missed,
        conditional_hint=(
            f"Broke at '{first_missed}'" if first_missed else "All stages reached"
        ),
    )
