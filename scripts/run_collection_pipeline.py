#!/usr/bin/env python3
"""Stage 2 collection: sample scenes → apply → rollouts (resume-safe).

Mock (default, no Isaac)::

  python scripts/run_collection_pipeline.py --episodes 5 --difficulty medium

Resume an interrupted job::

  python scripts/run_collection_pipeline.py --episodes 20 --resume

Live mode (on the VM, after wiring policy + EvalEnv)::

  python scripts/run_collection_pipeline.py --mode live --episodes 5
  # requires injecting eval_env/policy via a small driver; see collection_pipeline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage01_environment_generation.environment_config import DifficultyLevel
from stage02_rollout_collection.collection_job import CollectionJob
from stage02_rollout_collection.collection_pipeline import CollectionPipeline


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--start-seed", type=int, default=10_000)
    p.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    p.add_argument("--traj-out", type=Path, default=Path("data/rollouts"))
    p.add_argument("--scenes-out", type=Path, default=Path("data/scenes"))
    p.add_argument("--job-dir", type=Path, default=None)
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--mode", default="mock", choices=["mock", "live"])
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", action="store_false", dest="resume")
    p.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Halt the job after the first failed episode.",
    )
    args = p.parse_args()

    if args.mode == "live":
        raise SystemExit(
            "live mode needs an EvalEnv + policy_factory. "
            "Use CollectionPipeline(mode='live', eval_env=..., policy_factory=...) "
            "from a VM driver script, or pass them through run_collection_job()."
        )

    pipe = CollectionPipeline(
        traj_out=args.traj_out,
        scenes_out=args.scenes_out,
        difficulty=DifficultyLevel(args.difficulty),
        mode=args.mode,
    )
    job_dir = args.job_dir or (args.traj_out / "_job")
    job = CollectionJob(pipe, job_dir=job_dir, max_steps=args.max_steps)
    result = job.run(
        args.episodes,
        start_seed=args.start_seed,
        resume=args.resume,
        stop_on_error=args.stop_on_error,
    )

    summary = {
        "manifest": str(result.manifest_path),
        "filter_manifest": str(result.filter_manifest_path)
        if result.filter_manifest_path
        else None,
        "episodes_ok": result.episodes_ok,
        "episodes_failed": result.episodes_failed,
        "accepted_for_sft": result.accepted_for_sft,
        "pending_left": len(result.manifest.pending),
        "traj_out": str(args.traj_out),
        "scenes_out": str(args.scenes_out),
        "mode": args.mode,
        "difficulty": args.difficulty,
    }
    print(json.dumps(summary, indent=2))
    (Path(job_dir) / "job_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
