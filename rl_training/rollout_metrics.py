"""Throughput and collection-health metrics (GPU-hour productivity).

Track these separately so a busy GPU is not mistaken for useful progress:

  - policy inference latency
  - simulator execution latency
  - reset time
  - image capture / serialization time
  - valid episodes per hour
  - GPU memory (filled in by the RunPod monitor, not here)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class LatencyAccumulator:
    total_s: float = 0.0
    count: int = 0

    def add(self, seconds: float) -> None:
        self.total_s += float(seconds)
        self.count += 1

    @property
    def mean_ms(self) -> float:
        if self.count == 0:
            return 0.0
        return 1000.0 * self.total_s / self.count


@dataclass
class RolloutMetrics:
    started_at: float = field(default_factory=time.time)
    n_success: int = 0
    n_fail: int = 0
    n_invalid: int = 0
    n_episodes: int = 0
    total_steps: int = 0
    total_return: float = 0.0
    policy_latency: LatencyAccumulator = field(default_factory=LatencyAccumulator)
    sim_latency: LatencyAccumulator = field(default_factory=LatencyAccumulator)
    reset_latency: LatencyAccumulator = field(default_factory=LatencyAccumulator)
    serialize_latency: LatencyAccumulator = field(default_factory=LatencyAccumulator)

    def note_policy(self, seconds: float) -> None:
        self.policy_latency.add(seconds)

    def note_sim_step(self, seconds: float) -> None:
        self.sim_latency.add(seconds)

    def note_reset(self, seconds: float) -> None:
        self.reset_latency.add(seconds)

    def note_serialize(self, seconds: float) -> None:
        self.serialize_latency.add(seconds)

    def note_episode(
        self,
        *,
        success: bool,
        invalid: bool,
        length: int,
        total_reward: float,
        elapsed_s: float,
    ) -> None:
        del elapsed_s
        self.n_episodes += 1
        self.total_steps += int(length)
        self.total_return += float(total_reward)
        if invalid:
            self.n_invalid += 1
        elif success:
            self.n_success += 1
        else:
            self.n_fail += 1

    def summary(self) -> dict[str, Any]:
        elapsed_h = max((time.time() - self.started_at) / 3600.0, 1e-9)
        n_valid = self.n_success + self.n_fail
        return {
            "n_episodes": self.n_episodes,
            "n_success": self.n_success,
            "n_fail": self.n_fail,
            "n_invalid": self.n_invalid,
            "success_rate_valid": (self.n_success / n_valid) if n_valid else 0.0,
            "mean_episode_length": (self.total_steps / self.n_episodes) if self.n_episodes else 0.0,
            "mean_return": (self.total_return / self.n_episodes) if self.n_episodes else 0.0,
            "valid_episodes_per_hour": n_valid / elapsed_h,
            "policy_inference_ms_mean": self.policy_latency.mean_ms,
            "simulator_step_ms_mean": self.sim_latency.mean_ms,
            "reset_ms_mean": self.reset_latency.mean_ms,
            "serialize_ms_mean": self.serialize_latency.mean_ms,
            "elapsed_hours": elapsed_h,
        }

    def dump(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=2)
            f.write("\n")
