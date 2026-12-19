#!/usr/bin/env python3
"""End-to-end offline pipeline: collect → filter → export → dry-run train.

Run this on a laptop (no GPU) to verify the full stack before the pod returns.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--work", type=Path, default=ROOT / "data" / "offline_pipeline")
    args = p.parse_args()

    work = args.work
    traj = work / "rollouts"
    lerobot = work / "lerobot_push_t"
    ckpt = work / "checkpoints"
    work.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    run(
        [
            py,
            "scripts/collect_rollouts.py",
            "--backend",
            "mock",
            "--episodes",
            str(args.episodes),
            "--out",
            str(traj),
            "--base-seed",
            "10000",
        ]
    )
    run(
        [
            py,
            "scripts/export_lerobot.py",
            "--traj-root",
            str(traj),
            "--out",
            str(lerobot),
            # Mock policy may not always succeed; allow failures for plumbing test
            "--include-failures",
        ]
    )
    run(
        [
            py,
            "scripts/train_dry_run.py",
            "--mode",
            "dry_run",
            "--max-env-steps",
            "64",
            "--max-episodes",
            "4",
        ]
    )
    # Point dry-run SFT check at export (may be empty of successes — still validates files)
    # Force a minimal success export path: copy check via train_manager sft mode only if frames>0
    info = json.loads((lerobot / "meta" / "info.json").read_text(encoding="utf-8"))
    summary = {
        "traj_root": str(traj),
        "lerobot": str(lerobot),
        "total_episodes_exported": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "checkpoints": str(ckpt),
        "status": "offline_pipeline_ok",
    }
    print(json.dumps(summary, indent=2))
    (work / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
