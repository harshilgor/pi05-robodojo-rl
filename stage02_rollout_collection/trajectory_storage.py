"""Stage 2 — persistence layer over RolloutLogger episode directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from rl_training.rollout_logger import RolloutLogger


class TrajectoryStorage:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save_via_logger(self, logger: RolloutLogger) -> Path:
        return logger.save_episode()

    def list_episodes(self) -> list[Path]:
        return sorted(p.parent for p in self.root.glob("*/meta.json"))

    def load_meta(self, episode_id: str) -> dict[str, Any]:
        return RolloutLogger.load_meta(self.root / episode_id)

    def query(
        self,
        *,
        success: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> Iterator[dict[str, Any]]:
        for ep_dir in self.list_episodes():
            meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
            if success is not None and bool(meta.get("success")) != success:
                continue
            if seed is not None and int(meta.get("seed", -1)) != int(seed):
                continue
            meta["_path"] = str(ep_dir)
            yield meta
