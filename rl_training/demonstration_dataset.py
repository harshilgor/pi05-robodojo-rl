"""Build an SFT / self-imitation dataset from filtered successful trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from rl_training.lerobot_export import ExportConfig, export_to_lerobot, load_episode_bundle
from rl_training.trajectory_filter import FilterRules, TrajectoryFilter


@dataclass
class DemoSample:
    observation_state: np.ndarray
    action: np.ndarray
    instruction: str
    episode_id: str
    seed: int
    frame_index: int


class DemonstrationDataset:
    def __init__(
        self,
        samples: list[DemoSample],
        *,
        stats: Optional[dict[str, Any]] = None,
        source_manifest: Optional[str] = None,
    ) -> None:
        self.samples = samples
        self.stats = stats or {}
        self.source_manifest = source_manifest

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        return {
            "observation.state": s.observation_state,
            "action": s.action,
            "instruction": s.instruction,
            "episode_id": s.episode_id,
            "seed": s.seed,
            "frame_index": s.frame_index,
        }

    def iter_batches(self, batch_size: int) -> Iterator[dict[str, np.ndarray | list]]:
        for i in range(0, len(self.samples), batch_size):
            chunk = self.samples[i : i + batch_size]
            yield {
                "observation.state": np.stack([c.observation_state for c in chunk]),
                "action": np.stack([c.action for c in chunk]),
                "instruction": [c.instruction for c in chunk],
                "seed": np.asarray([c.seed for c in chunk], dtype=np.int64),
            }

    def dataset_stats(self) -> dict[str, Any]:
        seeds = {s.seed for s in self.samples}
        episodes = {s.episode_id for s in self.samples}
        return {
            "n_transitions": len(self.samples),
            "n_episodes": len(episodes),
            "n_unique_seeds": len(seeds),
            "source_manifest": self.source_manifest,
            **self.stats,
        }

    @classmethod
    def from_rollout_dir(
        cls,
        traj_root: str | Path,
        *,
        held_out_seeds: Sequence[int] = (),
        success_only: bool = True,
        manifest_path: Optional[str | Path] = None,
    ) -> "DemonstrationDataset":
        rules = FilterRules(
            success_only=success_only,
            exclude_seeds=list(held_out_seeds),
            require_outcome=("success",) if success_only else (),
        )
        filt = TrajectoryFilter(rules)
        decisions = filt.filter_dir(traj_root)
        if manifest_path:
            filt.write_manifest(decisions, manifest_path)

        samples: list[DemoSample] = []
        for d in decisions:
            if not d.accepted:
                continue
            meta, bundle = load_episode_bundle(Path(d.path))
            n = len(bundle["rewards"])
            for t in range(n):
                samples.append(
                    DemoSample(
                        observation_state=np.asarray(bundle["states"][t], dtype=np.float32),
                        action=np.asarray(bundle["actions"][t], dtype=np.float32),
                        instruction=bundle["instructions"][t]
                        or meta.get("task", "push_T"),
                        episode_id=meta["episode_id"],
                        seed=int(meta.get("seed", d.seed)),
                        frame_index=t,
                    )
                )
        return cls(
            samples,
            source_manifest=str(manifest_path) if manifest_path else None,
            stats={"success_only": success_only},
        )

    def export_lerobot(self, out_dir: str | Path, traj_root: str | Path, **cfg_kwargs) -> Path:
        """Re-export from original traj root with SFT filters (images preserved)."""
        cfg = ExportConfig(
            success_only=True,
            exclude_seeds=cfg_kwargs.pop("exclude_seeds", ()),
            **cfg_kwargs,
        )
        stats = export_to_lerobot(traj_root, out_dir, cfg)
        assert stats.out_dir is not None
        return stats.out_dir
