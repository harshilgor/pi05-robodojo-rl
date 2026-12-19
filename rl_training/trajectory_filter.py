"""Accept / reject collected episodes for SFT and self-imitation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


@dataclass
class FilterRules:
    success_only: bool = True
    exclude_invalid: bool = True
    min_steps: int = 1
    max_steps: int = 10_000
    min_total_reward: Optional[float] = None
    exclude_seeds: Sequence[int] = field(default_factory=tuple)
    require_outcome: Sequence[str] = field(default_factory=lambda: ("success",))


@dataclass
class FilterDecision:
    episode_id: str
    path: str
    accepted: bool
    reason: str
    seed: int
    success: bool
    num_steps: int
    total_reward: float


class TrajectoryFilter:
    def __init__(self, rules: Optional[FilterRules] = None) -> None:
        self.rules = rules or FilterRules()

    def accept_meta(self, meta: dict[str, Any], *, path: str = "") -> FilterDecision:
        eid = str(meta.get("episode_id", "unknown"))
        seed = int(meta.get("seed", -1))
        success = bool(meta.get("success", False))
        outcome = str(meta.get("outcome", ""))
        n = int(meta.get("num_steps", 0))
        rew = float(meta.get("total_reward", 0.0))
        held = set(int(s) for s in self.rules.exclude_seeds)

        def reject(reason: str) -> FilterDecision:
            return FilterDecision(eid, path, False, reason, seed, success, n, rew)

        if seed in held:
            return reject("held_out_seed")
        if self.rules.exclude_invalid and outcome == "invalid":
            return reject("invalid")
        if self.rules.success_only and not success:
            return reject("not_success")
        if self.rules.require_outcome and outcome not in self.rules.require_outcome:
            # allow success_only path to dominate when require_outcome empty-ish
            if not (self.rules.success_only and success):
                return reject(f"outcome:{outcome}")
        if n < self.rules.min_steps:
            return reject("too_short")
        if n > self.rules.max_steps:
            return reject("too_long")
        if self.rules.min_total_reward is not None and rew < self.rules.min_total_reward:
            return reject("reward_too_low")
        return FilterDecision(eid, path, True, "ok", seed, success, n, rew)

    def filter_dir(self, traj_root: str | Path) -> list[FilterDecision]:
        root = Path(traj_root)
        out: list[FilterDecision] = []
        for meta_path in sorted(root.glob("*/meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            out.append(self.accept_meta(meta, path=str(meta_path.parent)))
        return out

    def write_manifest(
        self, decisions: Iterable[FilterDecision], path: str | Path
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        accepted = [asdict(d) for d in decisions if d.accepted]
        rejected = [asdict(d) for d in decisions if not d.accepted]
        payload = {
            "n_accepted": len(accepted),
            "n_rejected": len(rejected),
            "rules": asdict(self.rules),
            "accepted": accepted,
            "rejected": rejected,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path
