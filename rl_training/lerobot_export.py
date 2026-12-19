"""Export saved HDF5 episodes into a LeRobot-compatible dataset layout.

Produces a practical on-disk package that OpenPI / LeRobot fine-tuning can
consume after a light conversion on the GPU pod:

  <out>/
    meta/info.json
    meta/stats.json          # includes q01/q99 for π0.5 quantile norm
    meta/tasks.jsonl
    meta/episodes.jsonl
    data/chunk-000/file-000.parquet   # if pyarrow available
    data/chunk-000/file-000.jsonl     # always written (fallback)
    images/<episode_id>/<camera>/000000.jpg

Official RoboDojo success is not altered — only successful (or explicitly
requested) training episodes should be exported for SFT / self-imitation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover
    raise ImportError("h5py required for lerobot export") from exc

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore


@dataclass
class ExportConfig:
    repo_id: str = "local/push_t_pi05"
    fps: float = 10.0
    robot_type: str = "arx_x5"
    action_dim: int = 7
    state_dim: int = 7
    image_size: tuple[int, int] = (224, 224)  # H, W for exported frames
    success_only: bool = True
    exclude_seeds: Sequence[int] = field(default_factory=tuple)
    task_text: str = (
        "Push the T-shaped block to align it precisely with the gray T-shaped pad."
    )


@dataclass
class ExportStats:
    n_episodes: int = 0
    n_frames: int = 0
    n_skipped: int = 0
    out_dir: Optional[Path] = None


def discover_episodes(traj_root: str | Path) -> list[Path]:
    root = Path(traj_root)
    dirs = []
    for meta in sorted(root.glob("*/meta.json")):
        dirs.append(meta.parent)
    return dirs


def load_episode_bundle(ep_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    h5_path = ep_dir / "trajectory.h5"
    with h5py.File(h5_path, "r") as f:
        rewards = np.array(f["reward"])
        timestamps = np.array(f["timestamp"])
        n = len(rewards)
        states = []
        actions = []
        instructions = []
        for i in range(n):
            obs = json.loads(f["observation_json"][i])
            act = json.loads(f["action_commanded"][i])
            instructions.append(
                obs.get("instruction")
                or (obs.get("instructions") or [None])[0]
                or ""
            )
            state_vec = _state_from_obs_and_h5(obs, f, i)
            action_vec = _action_from_dict(act)
            states.append(state_vec)
            actions.append(action_vec)

        images: dict[str, list[np.ndarray]] = {}
        if "images" in f:
            for cam in f["images"].keys():
                frames = []
                ds = f["images"][cam]
                for i in range(n):
                    raw = np.asarray(ds[i])
                    if raw.ndim == 1 and raw.dtype == np.uint8:
                        frames.append(_decode_jpeg(raw.tobytes()))
                    else:
                        frames.append(np.asarray(raw))
                images[str(cam)] = frames

        # Prefer compact state arrays if present
        if "state" in f and "robot_joint_pos" in f["state"]:
            jp = np.array(f["state"]["robot_joint_pos"])
            if jp.ndim == 2 and len(jp) == n:
                states = [jp[i] for i in range(n)]

    bundle = {
        "rewards": rewards,
        "timestamps": timestamps,
        "states": np.stack([_pad_vec(s, 7) for s in states], axis=0),
        "actions": np.stack([_pad_vec(a, 7) for a in actions], axis=0),
        "instructions": instructions,
        "images": images,
    }
    return meta, bundle


def export_to_lerobot(
    traj_root: str | Path,
    out_dir: str | Path,
    config: Optional[ExportConfig] = None,
) -> ExportStats:
    cfg = config or ExportConfig()
    out = Path(out_dir)
    meta_dir = out / "meta"
    data_dir = out / "data" / "chunk-000"
    img_root = out / "images"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    img_root.mkdir(parents=True, exist_ok=True)

    held_out = set(int(s) for s in cfg.exclude_seeds)
    frames_rows: list[dict[str, Any]] = []
    episodes_meta: list[dict[str, Any]] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    cameras: set[str] = set()

    global_index = 0
    ep_index = 0
    skipped = 0

    for ep_dir in discover_episodes(traj_root):
        meta, bundle = load_episode_bundle(ep_dir)
        seed = int(meta.get("seed", -1))
        if seed in held_out:
            skipped += 1
            continue
        if cfg.success_only and not meta.get("success", False):
            skipped += 1
            continue

        n = int(meta.get("num_steps", len(bundle["rewards"])))
        if n == 0:
            skipped += 1
            continue

        ep_from = global_index
        task = bundle["instructions"][0] or cfg.task_text
        for t in range(n):
            state = _pad_vec(bundle["states"][t], cfg.state_dim)
            action = _pad_vec(bundle["actions"][t], cfg.action_dim)
            all_states.append(state)
            all_actions.append(action)
            row = {
                "index": global_index,
                "episode_index": ep_index,
                "frame_index": t,
                "timestamp": float(t) / float(cfg.fps),
                "observation.state": state.tolist(),
                "action": action.tolist(),
                "task": task,
                "episode_id": meta["episode_id"],
                "seed": seed,
            }
            # Dump images
            for cam, frames in bundle["images"].items():
                cameras.add(cam)
                if t < len(frames):
                    rel = _write_image(
                        img_root / meta["episode_id"] / cam,
                        t,
                        frames[t],
                        cfg.image_size,
                    )
                    row[f"observation.images.{cam}"] = rel
            frames_rows.append(row)
            global_index += 1

        episodes_meta.append(
            {
                "episode_index": ep_index,
                "episode_id": meta["episode_id"],
                "seed": seed,
                "length": n,
                "dataset_from_index": ep_from,
                "dataset_to_index": global_index,
                "tasks": [task],
                "success": bool(meta.get("success", False)),
                "total_reward": float(meta.get("total_reward", 0.0)),
            }
        )
        ep_index += 1

    # Write metadata
    tasks_path = meta_dir / "tasks.jsonl"
    with open(tasks_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"task_index": 0, "task": cfg.task_text}) + "\n")

    episodes_path = meta_dir / "episodes.jsonl"
    with open(episodes_path, "w", encoding="utf-8") as f:
        for ep in episodes_meta:
            f.write(json.dumps(ep) + "\n")

    stats = _compute_stats(all_states, all_actions, cfg)
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    features = {
        "observation.state": {"dtype": "float32", "shape": [cfg.state_dim]},
        "action": {"dtype": "float32", "shape": [cfg.action_dim]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
    }
    for cam in sorted(cameras):
        features[f"observation.images.{cam}"] = {
            "dtype": "image",
            "shape": [cfg.image_size[0], cfg.image_size[1], 3],
            "names": ["height", "width", "channel"],
        }

    info = {
        "codebase_version": "v2.1",
        "robot_type": cfg.robot_type,
        "fps": cfg.fps,
        "total_episodes": ep_index,
        "total_frames": global_index,
        "repo_id": cfg.repo_id,
        "features": features,
        "data_path": "data/chunk-{episode_chunk:03d}/file-{file_index:03d}.jsonl",
        "image_path": "images/{episode_id}/{camera}/{frame:06d}.jpg",
        "source": "rl_training.lerobot_export",
        "note": (
            "JSONL shard is always written. On the GPU pod, convert to Parquet/MP4 "
            "with LeRobot tooling if required by OpenPI. stats.json includes q01/q99."
        ),
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    jsonl_path = data_dir / "file-000.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in frames_rows:
            f.write(json.dumps(row) + "\n")

    _try_write_parquet(data_dir / "file-000.parquet", frames_rows)

    return ExportStats(
        n_episodes=ep_index,
        n_frames=global_index,
        n_skipped=skipped,
        out_dir=out,
    )


def _try_write_parquet(path: Path, rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return False

    # Flatten vectors into fixed columns for a simple parquet shard
    flat = []
    for r in rows:
        flat.append(
            {
                "index": r["index"],
                "episode_index": r["episode_index"],
                "frame_index": r["frame_index"],
                "timestamp": r["timestamp"],
                "observation.state": r["observation.state"],
                "action": r["action"],
                "task": r["task"],
                "episode_id": r["episode_id"],
                "seed": r["seed"],
            }
        )
    table = pa.Table.from_pylist(flat)
    pq.write_table(table, path)
    return True


def _compute_stats(
    states: list[np.ndarray], actions: list[np.ndarray], cfg: ExportConfig
) -> dict[str, Any]:
    if not states:
        z_s = np.zeros((0, cfg.state_dim), dtype=np.float32)
        z_a = np.zeros((0, cfg.action_dim), dtype=np.float32)
    else:
        z_s = np.stack(states).astype(np.float32)
        z_a = np.stack(actions).astype(np.float32)

    def feat_stats(arr: np.ndarray) -> dict[str, Any]:
        if arr.size == 0:
            shape = [arr.shape[-1] if arr.ndim else 1]
            zeros = [0.0] * shape[0]
            return {
                "mean": zeros,
                "std": zeros,
                "min": zeros,
                "max": zeros,
                "q01": zeros,
                "q99": zeros,
            }
        return {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        }

    return {
        "observation.state": feat_stats(z_s),
        "action": feat_stats(z_a),
    }


def _write_image(
    folder: Path, frame_idx: int, image: np.ndarray, size_hw: tuple[int, int]
) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{frame_idx:06d}.jpg"
    img = image
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if Image is not None:
        pil = Image.fromarray(img)
        if pil.size != (size_hw[1], size_hw[0]):
            pil = pil.resize((size_hw[1], size_hw[0]))
        pil.save(path, quality=90)
    else:
        path.with_suffix(".npy").write_bytes(img.tobytes())  # last resort
        return str(path.with_suffix(".npy").as_posix())
    # Return path relative to dataset root (images/...)
    # Caller stores under images/<ep>/<cam>/...
    parts = path.parts
    # find 'images' component
    if "images" in parts:
        i = parts.index("images")
        return "/".join(parts[i:])
    return str(path.as_posix())


def _decode_jpeg(blob: bytes) -> np.ndarray:
    if Image is None:
        return np.zeros((48, 64, 3), dtype=np.uint8)
    import io

    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))


def _pad_vec(vec: Any, dim: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == dim:
        return arr
    out = np.zeros(dim, dtype=np.float32)
    n = min(dim, arr.size)
    out[:n] = arr[:n]
    return out


def _state_from_obs_and_h5(obs: dict, f, i: int) -> np.ndarray:
    state = obs.get("state") or {}
    if isinstance(state, dict) and "joint_pos" in state:
        return np.asarray(state["joint_pos"], dtype=np.float32)
    if "state" in f and "robot_joint_pos" in f["state"]:
        return np.asarray(f["state"]["robot_joint_pos"][i], dtype=np.float32)
    return np.zeros(7, dtype=np.float32)


def _action_from_dict(action: Any) -> np.ndarray:
    if isinstance(action, dict):
        for key in ("left_arm", "right_arm", "arm", "joint", "actions"):
            if key in action:
                return np.asarray(action[key], dtype=np.float32).reshape(-1)
        # Fallback: concatenate numeric leaves
        vals = []
        for v in action.values():
            if isinstance(v, (list, tuple, np.ndarray)):
                vals.extend(np.asarray(v, dtype=np.float32).reshape(-1).tolist())
            elif isinstance(v, (int, float)):
                vals.append(float(v))
        if vals:
            return np.asarray(vals, dtype=np.float32)
    if isinstance(action, (list, tuple, np.ndarray)):
        return np.asarray(action, dtype=np.float32).reshape(-1)
    return np.zeros(7, dtype=np.float32)
