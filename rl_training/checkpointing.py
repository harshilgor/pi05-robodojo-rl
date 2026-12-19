"""Weight and training-state checkpoint helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np


def save_checkpoint(
    path: str | Path,
    *,
    policy_state: dict[str, Any],
    trainer_state: Optional[dict[str, Any]] = None,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": policy_state,
        "trainer": trainer_state or {},
        "meta": {
            "saved_at": time.time(),
            **(meta or {}),
        },
    }
    np.savez_compressed(path, **_flatten(payload))
    sidecar = path.with_suffix(path.suffix + ".json") if path.suffix else Path(str(path) + ".json")
    if path.suffix == ".npz":
        sidecar = path.with_name(path.stem + ".meta.json")
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": payload["meta"],
                "trainer": _jsonable(trainer_state or {}),
                "keys": list(policy_state.keys()),
            },
            f,
            indent=2,
        )
    return path


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = np.load(path, allow_pickle=True)
    return _unflatten(dict(data))


def latest_checkpoint(dir_path: str | Path, pattern: str = "ckpt_*.npz") -> Optional[Path]:
    d = Path(dir_path)
    if not d.exists():
        return None
    files = sorted(d.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _flatten(obj: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obj.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        elif isinstance(v, (np.ndarray, np.generic)):
            out[key] = np.asarray(v)
        elif isinstance(v, (list, tuple)):
            out[key] = np.asarray(v, dtype=object)
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[key] = np.asarray(v, dtype=object)
        else:
            out[key] = np.asarray(v, dtype=object)
    return out


def _unflatten(flat: dict[str, Any]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for key, val in flat.items():
        parts = key.split(".")
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        item = val.item() if getattr(val, "shape", ()) == () else val
        if isinstance(item, np.ndarray) and item.dtype == object and item.shape == ():
            item = item.item()
        cur[parts[-1]] = item
    return root


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
