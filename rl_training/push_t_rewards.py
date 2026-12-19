"""Dense training rewards for Push T (official RoboDojo checks stay separate).

Starting model (coefficients are uncalibrated)::

    r_t = 10 (d_{t-1} - d_t) + 2 (e_{t-1} - e_t)
        + 20 I_success - 10 I_invalid

Orientation error uses the T-block symmetry period (default π). Success and
invalid bonuses fire once per episode, not on every subsequent step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

from rl_training.robodojo_adapter import SimMeasurement, t_block_yaw_error


@dataclass
class PushTRewardWeights:
    xy_progress: float = 10.0
    yaw_progress: float = 2.0
    success_bonus: float = 20.0
    invalid_penalty: float = 10.0


@dataclass
class PushTRewardState:
    prev_xy_error: Optional[float] = None
    prev_yaw_error: Optional[float] = None
    success_awarded: bool = False
    invalid_awarded: bool = False


@dataclass
class PushTRewardBreakdown:
    total: float
    xy_progress: float = 0.0
    yaw_progress: float = 0.0
    success_bonus: float = 0.0
    invalid_penalty: float = 0.0
    xy_error: float = 0.0
    yaw_error: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total),
            "xy_progress": float(self.xy_progress),
            "yaw_progress": float(self.yaw_progress),
            "success_bonus": float(self.success_bonus),
            "invalid_penalty": float(self.invalid_penalty),
            "xy_error": float(self.xy_error),
            "yaw_error": float(self.yaw_error),
        }


class PushTRewardCalculator:
    def __init__(
        self,
        weights: Optional[PushTRewardWeights] = None,
        *,
        yaw_symmetry: float = np.pi,
    ) -> None:
        self.weights = weights or PushTRewardWeights()
        self.yaw_symmetry = float(yaw_symmetry)
        self.state = PushTRewardState()

    def reset(self, measurement: Optional[SimMeasurement] = None) -> None:
        self.state = PushTRewardState()
        if measurement is not None:
            self.state.prev_xy_error = float(measurement.xy_error)
            self.state.prev_yaw_error = t_block_yaw_error(
                measurement.block_yaw, measurement.target_yaw, self.yaw_symmetry
            )

    def compute(
        self,
        measurement: SimMeasurement,
        *,
        success: bool = False,
        invalid: bool = False,
    ) -> PushTRewardBreakdown:
        xy_err = float(measurement.xy_error)
        yaw_err = t_block_yaw_error(
            measurement.block_yaw, measurement.target_yaw, self.yaw_symmetry
        )

        xy_prog = 0.0
        yaw_prog = 0.0
        if self.state.prev_xy_error is not None:
            xy_prog = self.weights.xy_progress * (self.state.prev_xy_error - xy_err)
        if self.state.prev_yaw_error is not None:
            yaw_prog = self.weights.yaw_progress * (self.state.prev_yaw_error - yaw_err)

        success_bonus = 0.0
        if success and not self.state.success_awarded:
            success_bonus = self.weights.success_bonus
            self.state.success_awarded = True

        invalid_penalty = 0.0
        if invalid and not self.state.invalid_awarded:
            invalid_penalty = -self.weights.invalid_penalty
            self.state.invalid_awarded = True

        total = xy_prog + yaw_prog + success_bonus + invalid_penalty
        self.state.prev_xy_error = xy_err
        self.state.prev_yaw_error = yaw_err

        return PushTRewardBreakdown(
            total=float(total),
            xy_progress=float(xy_prog),
            yaw_progress=float(yaw_prog),
            success_bonus=float(success_bonus),
            invalid_penalty=float(invalid_penalty),
            xy_error=xy_err,
            yaw_error=yaw_err,
        )

    def compute_from_mapping(
        self,
        sim_state: Mapping[str, float],
        *,
        success: bool = False,
        invalid: bool = False,
    ) -> PushTRewardBreakdown:
        m = SimMeasurement(
            block_xy=np.asarray(sim_state["block_xy"], dtype=np.float32),
            block_yaw=float(sim_state["block_yaw"]),
            target_xy=np.asarray(sim_state["target_xy"], dtype=np.float32),
            target_yaw=float(sim_state["target_yaw"]),
            robot_joint_pos=np.asarray(
                sim_state.get("robot_joint_pos", np.zeros(7)), dtype=np.float32
            ),
        )
        return self.compute(m, success=success, invalid=invalid)
