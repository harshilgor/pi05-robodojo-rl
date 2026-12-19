#!/usr/bin/env python3
"""Filter successful rollouts and export a LeRobot-ready dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_training.demonstration_dataset import DemonstrationDataset
from rl_training.lerobot_export import ExportConfig, export_to_lerobot
from rl_training.trajectory_filter import FilterRules, TrajectoryFilter


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traj-root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/lerobot_push_t"))
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--repo-id", type=str, default="local/push_t_pi05")
    p.add_argument("--held-out-seeds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--include-failures", action="store_true")
    args = p.parse_args()

    held = [int(x) for x in args.held_out_seeds.split(",") if x.strip()]
    manifest = args.manifest or (args.out / "filter_manifest.json")

    rules = FilterRules(
        success_only=not args.include_failures,
        exclude_seeds=held,
        require_outcome=() if args.include_failures else ("success",),
    )
    decisions = TrajectoryFilter(rules).filter_dir(args.traj_root)
    TrajectoryFilter(rules).write_manifest(decisions, manifest)

    # Also build in-memory demo dataset for sanity stats
    demo = DemonstrationDataset.from_rollout_dir(
        args.traj_root,
        held_out_seeds=held,
        success_only=not args.include_failures,
        manifest_path=None,
    )

    cfg = ExportConfig(
        repo_id=args.repo_id,
        success_only=not args.include_failures,
        exclude_seeds=held,
    )
    stats = export_to_lerobot(args.traj_root, args.out, cfg)
    report = {
        "export": {
            "n_episodes": stats.n_episodes,
            "n_frames": stats.n_frames,
            "n_skipped": stats.n_skipped,
            "out_dir": str(stats.out_dir),
        },
        "demo_stats": demo.dataset_stats(),
        "manifest": str(manifest),
        "accepted": sum(1 for d in decisions if d.accepted),
        "rejected": sum(1 for d in decisions if not d.accepted),
    }
    print(json.dumps(report, indent=2))
    (args.out / "export_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
