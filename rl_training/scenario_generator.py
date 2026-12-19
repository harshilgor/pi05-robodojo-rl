"""Generate varied but physically valid Push T starting configurations.

Uses the existing RoboDojo Push T scene — no new USD assets. Produces a
seed + config; the simulator loads the corresponding layout.

Official held-out evaluation seeds must stay out of the training pool.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterator, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PushTScenario:
    seed: int
    object_xy: tuple[float, float]
    object_yaw: float
    goal_layout_id: int
    split: str = "train"  # train | eval_held_out
    notes: str = ""
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


class ScenarioGenerator:
    """Sample object pose / goal layout within a safe table region."""

    def __init__(
        self,
        *,
        table_xy_low: tuple[float, float] = (-0.18, -0.12),
        table_xy_high: tuple[float, float] = (0.18, 0.12),
        yaw_low: float = -np.pi,
        yaw_high: float = np.pi,
        goal_layout_ids: Sequence[int] = (0, 1, 2, 3, 4),
        held_out_seeds: Sequence[int] = (),
        base_seed: int = 10_000,
    ) -> None:
        self.table_xy_low = np.asarray(table_xy_low, dtype=np.float64)
        self.table_xy_high = np.asarray(table_xy_high, dtype=np.float64)
        self.yaw_low = float(yaw_low)
        self.yaw_high = float(yaw_high)
        self.goal_layout_ids = list(goal_layout_ids)
        self.held_out_seeds = set(int(s) for s in held_out_seeds)
        self.base_seed = int(base_seed)
        self._rng = np.random.default_rng(base_seed)

    def sample(self, *, seed: Optional[int] = None) -> PushTScenario:
        if seed is None:
            seed = int(self._rng.integers(self.base_seed, self.base_seed + 1_000_000))
        seed = int(seed)
        if seed in self.held_out_seeds:
            raise ValueError(
                f"Seed {seed} is reserved for held-out evaluation; "
                "do not use it for RL training scenarios."
            )

        rng = np.random.default_rng(seed)
        xy = rng.uniform(self.table_xy_low, self.table_xy_high)
        yaw = float(rng.uniform(self.yaw_low, self.yaw_high))
        layout = int(rng.choice(self.goal_layout_ids))
        return PushTScenario(
            seed=seed,
            object_xy=(float(xy[0]), float(xy[1])),
            object_yaw=yaw,
            goal_layout_id=layout,
            split="train",
        )

    def iter_train_seeds(self, n: int, *, start_seed: Optional[int] = None) -> Iterator[PushTScenario]:
        s = self.base_seed if start_seed is None else int(start_seed)
        produced = 0
        while produced < n:
            if s not in self.held_out_seeds:
                yield self.sample(seed=s)
                produced += 1
            s += 1
