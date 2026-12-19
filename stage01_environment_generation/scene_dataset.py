"""Export Stage 1 scenes to disk with a reproducible manifest.

This is the Stage 1 → Stage 2 handoff: JSON configs + manifest.json.
No Isaac / RoboDojo calls.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from stage01_environment_generation.environment_config import (
    DifficultyLevel,
    EnvironmentConfig,
    save_config,
)
from stage01_environment_generation.environment_generator import EnvironmentGenerator
from stage01_environment_generation.environment_validator import validate_scenario


DEFAULT_MIX: dict[str, float] = {"easy": 0.3, "medium": 0.5, "hard": 0.2}


@dataclass(frozen=True)
class SceneExportResult:
    out_dir: Path
    configs: list[EnvironmentConfig]
    paths: list[Path]
    manifest_path: Path

    @property
    def n(self) -> int:
        return len(self.configs)


def _normalize_mix(mix: Mapping[str, float]) -> dict[DifficultyLevel, float]:
    if not mix:
        raise ValueError("mix must be non-empty")
    out: dict[DifficultyLevel, float] = {}
    total = 0.0
    for key, weight in mix.items():
        level = DifficultyLevel(str(key).lower())
        w = float(weight)
        if w < 0:
            raise ValueError(f"mix weight for {key!r} must be >= 0")
        out[level] = w
        total += w
    if total <= 0:
        raise ValueError("mix weights must sum to > 0")
    return {k: v / total for k, v in out.items()}


def allocate_counts(n: int, mix: Mapping[str, float]) -> dict[DifficultyLevel, int]:
    """Split n scenes across difficulties; remainder goes to the largest share."""
    if n < 0:
        raise ValueError("n must be >= 0")
    weights = _normalize_mix(mix)
    levels = list(weights.keys())
    raw = {lvl: weights[lvl] * n for lvl in levels}
    counts = {lvl: int(raw[lvl]) for lvl in levels}
    assigned = sum(counts.values())
    remainder = n - assigned
    # Give leftovers to highest-weight levels first for stability.
    order = sorted(levels, key=lambda lvl: (-weights[lvl], lvl.value))
    i = 0
    while remainder > 0:
        counts[order[i % len(order)]] += 1
        remainder -= 1
        i += 1
    return counts


def export_scenes(
    out_dir: str | Path,
    *,
    n: int,
    start_seed: int = 10_000,
    difficulty: DifficultyLevel | str | None = None,
    mix: Mapping[str, float] | None = None,
    generator: EnvironmentGenerator | None = None,
    validate: bool = True,
    max_seed_scan: int = 100_000,
) -> SceneExportResult:
    """Write N validated scene JSONs + manifest.json under ``out_dir``.

    Pass either ``difficulty`` (single level) or ``mix`` (curriculum fractions).
    Default mix is easy/medium/hard = 0.3/0.5/0.2 when both are omitted.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = generator or EnvironmentGenerator()

    if difficulty is not None and mix is not None:
        raise ValueError("pass difficulty or mix, not both")
    if difficulty is not None:
        counts = {DifficultyLevel(str(difficulty).lower()): int(n)}
    else:
        counts = allocate_counts(n, mix or DEFAULT_MIX)

    configs: list[EnvironmentConfig] = []
    paths: list[Path] = []
    seed = int(start_seed)
    scanned = 0

    for level, need in counts.items():
        got = 0
        while got < need:
            if scanned >= max_seed_scan:
                raise RuntimeError(
                    f"Gave up after scanning {max_seed_scan} seeds; "
                    f"only produced {len(configs)}/{n} scenes."
                )
            scanned += 1
            if seed in gen.held_out_seeds:
                seed += 1
                continue
            try:
                cfg = gen.sample(level, seed=seed)
            except (ValueError, RuntimeError):
                seed += 1
                continue
            if validate:
                vr = validate_scenario(cfg)
                if not vr.ok:
                    seed += 1
                    continue
            path = out / f"{cfg.task}_{cfg.seed:06d}_{cfg.difficulty.value}.json"
            save_config(cfg, path)
            configs.append(cfg)
            paths.append(path)
            got += 1
            seed += 1

    manifest = build_manifest(configs, paths, out)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return SceneExportResult(
        out_dir=out, configs=configs, paths=paths, manifest_path=manifest_path
    )


def build_manifest(
    configs: Sequence[EnvironmentConfig],
    paths: Sequence[Path],
    out_dir: Path,
) -> dict:
    by_diff: dict[str, int] = {}
    scenes = []
    for cfg, path in zip(configs, paths):
        key = cfg.difficulty.value
        by_diff[key] = by_diff.get(key, 0) + 1
        scenes.append(
            {
                "seed": cfg.seed,
                "difficulty": key,
                "task": cfg.task,
                "path": str(path),
            }
        )
    return {
        "n": len(configs),
        "out": str(out_dir),
        "by_difficulty": by_diff,
        "schema_version": configs[0].schema_version if configs else None,
        "held_out_seeds_blocked": True,
        "scenes": scenes,
    }
