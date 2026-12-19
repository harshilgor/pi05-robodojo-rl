#!/usr/bin/env python3
"""Sample N Stage 1 Push T configs and write them under data/scenes/.

Single difficulty:
  python scripts/export_training_scenes.py --n 20 --difficulty medium --out data/scenes

Curriculum mix (default easy/medium/hard = 0.3/0.5/0.2):
  python scripts/export_training_scenes.py --n 100 --mix --out data/scenes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage01_environment_generation.scene_dataset import DEFAULT_MIX, export_scenes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--start-seed", type=int, default=10_000)
    p.add_argument(
        "--difficulty",
        default=None,
        choices=["easy", "medium", "hard"],
        help="Single difficulty. Omit with --mix for a curriculum blend.",
    )
    p.add_argument(
        "--mix",
        action="store_true",
        help=f"Use curriculum mix {DEFAULT_MIX}. Ignored if --difficulty is set.",
    )
    p.add_argument("--out", type=Path, default=Path("data/scenes"))
    args = p.parse_args()

    if args.difficulty is None and not args.mix:
        # Backward-compatible default: single medium difficulty.
        args.difficulty = "medium"

    result = export_scenes(
        args.out,
        n=args.n,
        start_seed=args.start_seed,
        difficulty=args.difficulty,
        mix=None if args.difficulty is not None else DEFAULT_MIX,
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
