"""Capture everything π0.5 experiences during one episode.

Format
------
Per episode directory::

    <out_dir>/<episode_id>/
        meta.json          # small JSON provenance + outcome
        trajectory.h5      # chunked arrays (obs, actions, rewards, poses)
        trajectory.h5.tmp  # only while writing (never treat as complete)

Observation is recorded *before* each action; resulting simulator state
afterward. Commanded and executed actions are both stored when available.

Atomicity: write HDF5 to ``*.tmp``, flush, fsync, then rename. A crash
leaves either no file or a complete ``trajectory.h5`` — never a half-written
file that looks valid.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover - exercised when h5py missing
    h5py = None  # type: ignore


SCHEMA_VERSION = "1.0.0"


class EpisodeOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"
    INVALID = "invalid"
    TRUNCATED = "truncated"
    RUNNING = "running"


@dataclass
class EpisodeProvenance:
    model_version: str = ""
    checkpoint: str = ""
    git_commit: str = ""
    physics_config: dict[str, Any] = field(default_factory=dict)
    host: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeRecord:
    episode_id: str
    task: str
    seed: int
    checkpoint: str
    started_at: float
    outcome: EpisodeOutcome = EpisodeOutcome.RUNNING
    success: bool = False
    official_score: float = 0.0
    finished_at: Optional[float] = None
    provenance: EpisodeProvenance = field(default_factory=EpisodeProvenance)
    num_steps: int = 0
    total_reward: float = 0.0
    notes: str = ""


def _git_commit(cwd: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ""


def _as_numpy(value: Any, dtype=None) -> np.ndarray:
    arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _encode_image_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    """Compress RGB uint8 image to JPEG bytes (keeps HDF5 small)."""
    try:
        from PIL import Image
        import io

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
    except ImportError:
        # Fallback: raw bytes (larger). Prefer installing pillow on the pod.
        return np.ascontiguousarray(image).tobytes()


class RolloutLogger:
    """In-memory episode buffer + atomic HDF5/JSON persistence."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        jpeg_quality: int = 90,
        store_raw_images: bool = False,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        if h5py is None:
            raise ImportError(
                "h5py is required for RolloutLogger. Install with: pip install h5py"
            )
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = jpeg_quality
        self.store_raw_images = store_raw_images
        self.schema_version = schema_version

        self._record: Optional[EpisodeRecord] = None
        self._steps: list[dict[str, Any]] = []
        self._closed = False

    # ------------------------------------------------------------------ API

    def abandon_episode(self) -> None:
        """Drop an unfinished in-memory episode without writing it to disk."""
        self._record = None
        self._steps = []

    def start_episode(
        self,
        *,
        episode_id: Optional[str] = None,
        task: str = "push_T",
        seed: int = 0,
        checkpoint: str = "",
        provenance: Optional[EpisodeProvenance | Mapping[str, Any]] = None,
        abandon_running: bool = True,
    ) -> EpisodeRecord:
        self._ensure_open()
        if self._record is not None and self._record.outcome == EpisodeOutcome.RUNNING:
            if abandon_running:
                # Incomplete trajectories must not look like valid demos.
                self.abandon_episode()
            else:
                raise RuntimeError(
                    f"Episode {self._record.episode_id} still running; "
                    "call finish_episode/save_episode first."
                )

        if provenance is None:
            prov = EpisodeProvenance(checkpoint=checkpoint, git_commit=_git_commit())
        elif isinstance(provenance, EpisodeProvenance):
            prov = provenance
            if not prov.checkpoint and checkpoint:
                prov.checkpoint = checkpoint
            if not prov.git_commit:
                prov.git_commit = _git_commit()
        else:
            prov = EpisodeProvenance(**dict(provenance))
            if not prov.checkpoint and checkpoint:
                prov.checkpoint = checkpoint

        eid = episode_id or f"{task}_{seed:04d}_{uuid.uuid4().hex[:8]}"
        self._record = EpisodeRecord(
            episode_id=eid,
            task=task,
            seed=int(seed),
            checkpoint=checkpoint or prov.checkpoint,
            started_at=time.time(),
            provenance=prov,
        )
        self._steps = []
        return self._record

    def append_step(
        self,
        *,
        observation: Mapping[str, Any],
        action_commanded: Any,
        reward: float,
        sim_state: Mapping[str, Any],
        action_executed: Any = None,
        reward_components: Optional[Mapping[str, float]] = None,
        info: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Record one RL transition (typically one policy action chunk).

        ``observation`` is the pre-action obs. ``sim_state`` is post-action
        ground truth (T-block pose, target pose, robot joints, …).
        """
        self._ensure_active()
        step = {
            "t": len(self._steps),
            "timestamp": float(timestamp if timestamp is not None else time.time()),
            "observation": dict(observation),
            "action_commanded": action_commanded,
            "action_executed": action_executed
            if action_executed is not None
            else action_commanded,
            "reward": float(reward),
            "reward_components": dict(reward_components or {}),
            "sim_state": dict(sim_state),
            "info": dict(info or {}),
        }
        self._steps.append(step)
        assert self._record is not None
        self._record.num_steps = len(self._steps)
        self._record.total_reward += float(reward)

    def finish_episode(
        self,
        outcome: EpisodeOutcome | str,
        *,
        success: Optional[bool] = None,
        official_score: float = 0.0,
        notes: str = "",
    ) -> EpisodeRecord:
        self._ensure_active()
        assert self._record is not None
        if isinstance(outcome, str):
            outcome = EpisodeOutcome(outcome)
        self._record.outcome = outcome
        if success is None:
            self._record.success = outcome == EpisodeOutcome.SUCCESS
        else:
            self._record.success = bool(success)
        self._record.official_score = float(official_score)
        self._record.notes = notes
        self._record.finished_at = time.time()
        return self._record

    def save_episode(self, *, flush: bool = True) -> Path:
        """Persist current episode atomically. Returns episode directory."""
        self._ensure_active()
        assert self._record is not None
        if self._record.outcome == EpisodeOutcome.RUNNING:
            raise RuntimeError("Call finish_episode() before save_episode().")

        ep_dir = self.out_dir / self._record.episode_id
        ep_dir.mkdir(parents=True, exist_ok=True)

        h5_final = ep_dir / "trajectory.h5"
        h5_tmp = ep_dir / "trajectory.h5.tmp"
        meta_final = ep_dir / "meta.json"
        meta_tmp = ep_dir / "meta.json.tmp"

        if h5_tmp.exists():
            h5_tmp.unlink()

        self._write_h5(h5_tmp)
        self._fsync_path(h5_tmp)
        os.replace(h5_tmp, h5_final)

        meta = self._build_meta()
        with open(meta_tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(meta_tmp, meta_final)

        if flush:
            # Drop in-memory buffers after a successful save so the next
            # start_episode can begin cleanly.
            saved_id = self._record.episode_id
            self._record = None
            self._steps = []
            return self.out_dir / saved_id
        return ep_dir

    def close(self) -> None:
        """Flush a finished unsaved episode, then mark logger closed."""
        if self._closed:
            return
        if (
            self._record is not None
            and self._record.outcome != EpisodeOutcome.RUNNING
            and self._steps
        ):
            # Best-effort: save if finished but not yet persisted.
            try:
                self.save_episode()
            except Exception:
                pass
        self._record = None
        self._steps = []
        self._closed = True

    # -------------------------------------------------------------- helpers

    @property
    def current_episode(self) -> Optional[EpisodeRecord]:
        return self._record

    @property
    def num_steps(self) -> int:
        return len(self._steps)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RolloutLogger is closed.")

    def _ensure_active(self) -> None:
        self._ensure_open()
        if self._record is None:
            raise RuntimeError("No active episode; call start_episode() first.")

    def _build_meta(self) -> dict[str, Any]:
        assert self._record is not None
        rec = self._record
        return {
            "schema_version": self.schema_version,
            "episode_id": rec.episode_id,
            "task": rec.task,
            "seed": rec.seed,
            "checkpoint": rec.checkpoint,
            "started_at": rec.started_at,
            "finished_at": rec.finished_at,
            "outcome": rec.outcome.value,
            "success": rec.success,
            "official_score": rec.official_score,
            "num_steps": rec.num_steps,
            "total_reward": rec.total_reward,
            "notes": rec.notes,
            "provenance": asdict(rec.provenance),
            "format": {
                "numeric": "trajectory.h5",
                "images": "jpeg_bytes_in_h5" if not self.store_raw_images else "raw_uint8",
                "transition_grain": "action_chunk",
            },
        }

    def _write_h5(self, path: Path) -> None:
        assert self._record is not None
        with h5py.File(path, "w") as f:
            f.attrs["schema_version"] = self.schema_version
            f.attrs["episode_id"] = self._record.episode_id
            f.attrs["task"] = self._record.task
            f.attrs["seed"] = self._record.seed

            n = len(self._steps)
            rewards = np.zeros(n, dtype=np.float32)
            timestamps = np.zeros(n, dtype=np.float64)

            # JSON sidecars as UTF-8 vlen strings (no embedded NULs).
            # JPEG blobs as vlen uint8 — binary-safe (JPEG contains NULs).
            str_dt = h5py.string_dtype(encoding="utf-8")
            bin_dt = h5py.vlen_dtype(np.uint8)
            actions_cmd = f.create_dataset("action_commanded", (n,), dtype=str_dt)
            actions_exe = f.create_dataset("action_executed", (n,), dtype=str_dt)
            reward_comp = f.create_dataset("reward_components_json", (n,), dtype=str_dt)
            sim_state = f.create_dataset("sim_state_json", (n,), dtype=str_dt)
            info_ds = f.create_dataset("info_json", (n,), dtype=str_dt)
            obs_json = f.create_dataset("observation_json", (n,), dtype=str_dt)

            images_grp = f.create_group("images")
            image_keys: dict[str, list[bytes | np.ndarray]] = {}
            joint_series: dict[str, list[np.ndarray]] = {}

            for i, step in enumerate(self._steps):
                rewards[i] = step["reward"]
                timestamps[i] = step["timestamp"]
                actions_cmd[i] = _json_str(step["action_commanded"])
                actions_exe[i] = _json_str(step["action_executed"])
                reward_comp[i] = _json_str(step["reward_components"])
                sim_state[i] = _json_str(step["sim_state"])
                info_ds[i] = _json_str(step["info"])

                obs = step["observation"]
                obs_without_images, imgs = _split_images(obs)
                obs_json[i] = _json_str(obs_without_images)

                for cam, img in imgs.items():
                    image_keys.setdefault(cam, []).append(
                        img
                        if self.store_raw_images
                        else _encode_image_jpeg(img, self.jpeg_quality)
                    )

                for key in (
                    "block_xy",
                    "block_yaw",
                    "target_xy",
                    "target_yaw",
                    "robot_joint_pos",
                    "xy_error",
                    "yaw_error",
                ):
                    if key in step["sim_state"] and step["sim_state"][key] is not None:
                        joint_series.setdefault(key, []).append(
                            _as_numpy(step["sim_state"][key], dtype=np.float32)
                        )

            f.create_dataset("reward", data=rewards, compression="gzip")
            f.create_dataset("timestamp", data=timestamps, compression="gzip")

            for cam, frames in image_keys.items():
                if self.store_raw_images and frames:
                    stacked = np.stack([np.asarray(x) for x in frames], axis=0)
                    images_grp.create_dataset(
                        cam, data=stacked, compression="gzip", chunks=True
                    )
                else:
                    ds = images_grp.create_dataset(cam, (n,), dtype=bin_dt)
                    for i, blob in enumerate(frames):
                        raw = blob if isinstance(blob, (bytes, bytearray)) else bytes(blob)
                        ds[i] = np.frombuffer(raw, dtype=np.uint8)

            state_grp = f.create_group("state")
            for key, series in joint_series.items():
                if len(series) != n:
                    continue
                try:
                    stacked = np.stack(series, axis=0)
                except ValueError:
                    continue
                state_grp.create_dataset(key, data=stacked, compression="gzip")

    @staticmethod
    def _fsync_path(path: Path) -> None:
        # Windows rejects fsync on O_RDONLY handles (EBADF). Prefer O_RDWR;
        # fall back silently if the platform still refuses.
        flags = os.O_RDWR if hasattr(os, "O_RDWR") else os.O_RDONLY
        try:
            fd = os.open(str(path), flags)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    @staticmethod
    def load_meta(episode_dir: str | Path) -> dict[str, Any]:
        path = Path(episode_dir) / "meta.json"
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def load_rewards(episode_dir: str | Path) -> np.ndarray:
        path = Path(episode_dir) / "trajectory.h5"
        with h5py.File(path, "r") as f:
            return np.array(f["reward"])


def _json_str(obj: Any) -> str:
    return json.dumps(_to_jsonable(obj), separators=(",", ":"), sort_keys=True)


def _json_bytes(obj: Any) -> bytes:
    return _json_str(obj).encode("utf-8")


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, bytes):
        return {"__bytes_b64__": True, "n": len(obj)}  # omit payload in JSON side
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    return obj


def _split_images(
    observation: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Pull RGB arrays out of RoboDojo-style obs dicts for HDF5 image storage."""
    obs = dict(observation)
    images: dict[str, np.ndarray] = {}

    vision = obs.get("vision")
    if isinstance(vision, Mapping):
        vision_out = {}
        for cam, payload in vision.items():
            if isinstance(payload, Mapping) and "color" in payload:
                color = payload["color"]
                if isinstance(color, np.ndarray) and color.ndim >= 2:
                    images[str(cam)] = color
                    rest = {k: v for k, v in payload.items() if k != "color"}
                    rest["color_shape"] = list(color.shape)
                    rest["color_stored_in"] = f"images/{cam}"
                    vision_out[cam] = rest
                else:
                    vision_out[cam] = payload
            elif isinstance(payload, np.ndarray) and payload.ndim >= 2:
                images[str(cam)] = payload
                vision_out[cam] = {
                    "color_shape": list(payload.shape),
                    "color_stored_in": f"images/{cam}",
                }
            else:
                vision_out[cam] = payload
        obs["vision"] = vision_out

    # Flat keys like rgb / image / camera_0
    for key in list(obs.keys()):
        val = obs[key]
        if isinstance(val, np.ndarray) and val.ndim >= 2 and val.shape[-1] in (1, 3, 4):
            images[str(key)] = val
            obs[key] = {
                "color_shape": list(val.shape),
                "color_stored_in": f"images/{key}",
            }

    return obs, images
