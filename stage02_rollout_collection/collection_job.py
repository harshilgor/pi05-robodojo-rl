"""Resume-safe Stage 2 collection jobs.

Tracks pending / done / failed seeds in ``job_manifest.json`` so a crash or
Ctrl+C can continue without redoing finished episodes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from stage01_environment_generation.environment_config import DifficultyLevel
from stage01_environment_generation.environment_generator import (
    DEFAULT_HELD_OUT_SEEDS,
    EnvironmentGenerator,
)
from stage02_rollout_collection.collection_pipeline import (
    CollectionPipeline,
    PipelineEpisodeResult,
)
from rl_training.trajectory_filter import FilterRules, TrajectoryFilter


@dataclass
class JobManifest:
    job_id: str
    traj_out: str
    scenes_out: Optional[str]
    difficulty: str
    mode: str
    max_steps: int
    pending: list[int] = field(default_factory=list)
    done: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def save(self, path: Path) -> None:
        self.updated_at = time.time()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "JobManifest":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**raw)


def plan_seeds(
    n: int,
    *,
    start_seed: int = 10_000,
    held_out: Sequence[int] = DEFAULT_HELD_OUT_SEEDS,
) -> list[int]:
    blocked = {int(s) for s in held_out}
    seeds: list[int] = []
    seed = int(start_seed)
    while len(seeds) < n:
        if seed not in blocked:
            seeds.append(seed)
        seed += 1
    return seeds


@dataclass
class CollectionJobResult:
    manifest_path: Path
    manifest: JobManifest
    filter_manifest_path: Optional[Path]
    episodes_ok: int
    episodes_failed: int
    accepted_for_sft: int


class CollectionJob:
    """Run / resume a batch collection with on-disk progress."""

    def __init__(
        self,
        pipeline: CollectionPipeline,
        *,
        job_dir: str | Path,
        job_id: str = "collect",
        max_steps: int = 40,
        filter_rules: Optional[FilterRules] = None,
    ) -> None:
        self.pipeline = pipeline
        self.job_dir = Path(job_dir)
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.job_id = job_id
        self.max_steps = int(max_steps)
        self.filter_rules = filter_rules or FilterRules(
            success_only=True,
            exclude_invalid=True,
            exclude_seeds=tuple(DEFAULT_HELD_OUT_SEEDS),
        )
        self.manifest_path = self.job_dir / "job_manifest.json"

    def start(
        self,
        n: int,
        *,
        start_seed: int = 10_000,
        resume: bool = True,
    ) -> JobManifest:
        if resume and self.manifest_path.is_file():
            manifest = JobManifest.load(self.manifest_path)
            return manifest

        difficulty = self.pipeline.difficulty
        if isinstance(difficulty, DifficultyLevel):
            diff_s = difficulty.value
        else:
            diff_s = str(difficulty)

        seeds = plan_seeds(
            n,
            start_seed=start_seed,
            held_out=self.pipeline.generator.held_out_seeds,
        )
        # Drop already-finished seeds if reusing traj dir without resume file.
        done_seeds = self._existing_done_seeds()
        pending = [s for s in seeds if s not in done_seeds]

        manifest = JobManifest(
            job_id=self.job_id,
            traj_out=str(self.pipeline.traj_out),
            scenes_out=str(self.pipeline.scenes_out) if self.pipeline.scenes_out else None,
            difficulty=diff_s,
            mode=self.pipeline.mode,
            max_steps=self.max_steps,
            pending=pending,
            done=[
                {"seed": s, "recovered": True}
                for s in sorted(done_seeds)
                if s in seeds
            ],
        )
        manifest.save(self.manifest_path)
        return manifest

    def _existing_done_seeds(self) -> set[int]:
        out: set[int] = set()
        for meta_path in self.pipeline.traj_out.glob("*/meta.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                out.add(int(meta.get("seed", -1)))
            except Exception:  # noqa: BLE001
                continue
        return out

    def run(
        self,
        n: int,
        *,
        start_seed: int = 10_000,
        resume: bool = True,
        deterministic: bool = True,
        stop_on_error: bool = False,
    ) -> CollectionJobResult:
        manifest = self.start(n, start_seed=start_seed, resume=resume)
        while manifest.pending:
            seed = int(manifest.pending[0])
            result = self.pipeline.run_episode(
                seed=seed,
                max_steps=self.max_steps,
                deterministic=deterministic,
            )
            self._record(manifest, result)
            manifest.pending.pop(0)
            manifest.save(self.manifest_path)
            if not result.ok and stop_on_error:
                break

        filter_path = self._write_filter_manifest()
        accepted = 0
        if filter_path is not None and filter_path.is_file():
            raw = json.loads(filter_path.read_text(encoding="utf-8"))
            if isinstance(raw.get("accepted"), list):
                accepted = int(raw.get("n_accepted", len(raw["accepted"])))
            else:
                accepted = int(raw.get("n_accepted", raw.get("accepted", 0)) or 0)

        return CollectionJobResult(
            manifest_path=self.manifest_path,
            manifest=manifest,
            filter_manifest_path=filter_path,
            episodes_ok=len(manifest.done),
            episodes_failed=len(manifest.failed),
            accepted_for_sft=accepted,
        )

    def _record(self, manifest: JobManifest, result: PipelineEpisodeResult) -> None:
        entry = {
            "seed": result.config.seed,
            "difficulty": result.config.difficulty.value,
            "config_path": result.config_path,
            "saved_path": result.rollout.get("saved_path"),
            "success": result.rollout.get("success"),
            "steps": result.rollout.get("steps"),
            "apply_report": result.apply_report,
            "error": result.error,
        }
        if result.ok and result.rollout.get("saved_path"):
            manifest.done.append(entry)
        elif result.ok:
            # Episode finished but maybe no logger path — still count as done.
            manifest.done.append(entry)
        else:
            manifest.failed.append(entry)

    def _write_filter_manifest(self) -> Optional[Path]:
        filt = TrajectoryFilter(self.filter_rules)
        decisions = filt.filter_dir(self.pipeline.traj_out)
        path = self.job_dir / "filter_manifest.json"
        filt.write_manifest(decisions, path)
        return path


def run_collection_job(
    *,
    n: int,
    traj_out: str | Path = "data/rollouts",
    scenes_out: str | Path | None = "data/scenes",
    job_dir: str | Path | None = None,
    difficulty: str = "medium",
    start_seed: int = 10_000,
    max_steps: int = 40,
    mode: str = "mock",
    resume: bool = True,
    eval_env: Any = None,
    policy_factory: Any = None,
) -> CollectionJobResult:
    """Convenience entry for scripts."""
    pipe = CollectionPipeline(
        traj_out=traj_out,
        scenes_out=scenes_out,
        difficulty=DifficultyLevel(difficulty),
        mode=mode,
        eval_env=eval_env,
        policy_factory=policy_factory,
        generator=EnvironmentGenerator(),
    )
    jdir = Path(job_dir) if job_dir else Path(traj_out) / "_job"
    job = CollectionJob(pipe, job_dir=jdir, max_steps=max_steps)
    return job.run(n, start_seed=start_seed, resume=resume)
