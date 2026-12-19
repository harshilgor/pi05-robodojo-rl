"""Demonstration loading and dataset inspection."""

import argparse
import json
import math
import os
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch import from_numpy
from torch.utils.data import Dataset

from rl_training.demonstration_dataset import DemoSample, DemonstrationDataset
from rl_training.lerobot_export import discover_episodes

from .preprocessing import rgb_tensor
from .utils import print_json

ROBODOJO_REPO = "se3labs/real-robodojo-teleop-500"
ROBODOJO_REVISION = "648c6ea4ef64a3434be402fd9b149199053c3270"
RGB_CAMERAS = {
    "top": "observation.images.topdown_left",
    "left_wrist": "observation.images.wrist_left_left",
    "right_wrist": "observation.images.wrist_right_left",
}

__all__ = [
    "ActionChunkDataset",
    "DemoSample",
    "DemonstrationDataset",
    "RoboDojoDataset",
    "download_robodojo",
    "inspect_dataset",
    "read_robodojo_episodes",
    "split_robodojo_episodes",
]


def download_robodojo(
    directory: Path, *, revision: str = ROBODOJO_REVISION, metadata_only: bool = True
) -> Path:
    """Download metadata or the data and three RGB streams required by the loader."""
    from huggingface_hub import snapshot_download

    patterns = ["meta/info.json", "meta/episodes/**/*.parquet"]
    if not metadata_only:
        patterns += ["data/**/*.parquet", *(f"videos/{key}/**/*.mp4" for key in RGB_CAMERAS.values())]
    return Path(snapshot_download(
        repo_id=ROBODOJO_REPO, repo_type="dataset", revision=revision,
        local_dir=directory, allow_patterns=patterns,
    ))


def read_robodojo_episodes(root: Path) -> list[dict]:
    from pyarrow import parquet

    paths = sorted(root.glob("meta/episodes/chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata under {root / 'meta/episodes'}")
    columns = [
        "episode_index", "length", "instruction", "task_family",
        "data/chunk_index", "data/file_index", "dataset_from_index", "dataset_to_index",
        *(f"videos/{key}/{field}" for key in RGB_CAMERAS.values()
          for field in ("chunk_index", "file_index", "from_timestamp")),
    ]
    episodes = [
        row for path in paths for row in parquet.read_table(path, columns=columns).to_pylist()
    ]
    episodes.sort(key=lambda row: row["episode_index"])
    if len({row["episode_index"] for row in episodes}) != len(episodes):
        raise ValueError("Duplicate episode IDs in RoboDojo metadata")
    return episodes


def split_robodojo_episodes(
    episodes: Sequence[dict], *, seed: int = 42, validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> dict[str, list[dict]]:
    """Shuffle whole episodes within each task family for reproducible splits."""
    if not (0 <= validation_fraction and 0 <= test_fraction and validation_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be nonnegative and sum to less than 1")
    families = defaultdict(list)
    seen = set()
    for episode in sorted(episodes, key=lambda row: row["episode_index"]):
        episode_id = episode["episode_index"]
        if episode_id in seen:
            raise ValueError(f"Duplicate RoboDojo episode {episode_id}")
        seen.add(episode_id)
        families[episode["task_family"]].append(episode)
    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for family in sorted(families):
        group = families[family]
        rng.shuffle(group)
        num_val = int(len(group) * validation_fraction)
        num_test = int(len(group) * test_fraction)
        splits["validation"].extend(group[:num_val])
        splits["test"].extend(group[num_val:num_val + num_test])
        splits["train"].extend(group[num_val + num_test:])
    return splits


class RoboDojoDataset(Dataset):
    """PyTorch dataset for the SE3 Labs bimanual YAM teleoperation recordings."""

    def __init__(
        self, episodes: Sequence[dict], action_horizon: int = 50, *,
        root: Path, revision: str | None = None, terminal_windows: bool = False,
    ) -> None:
        if action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        self.episodes = {row["episode_index"]: row for row in episodes}
        if len(self.episodes) != len(episodes):
            raise ValueError("Duplicate RoboDojo episode IDs")
        self.root = Path(root)
        self.revision = revision
        self.action_horizon = action_horizon
        info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        self.fps = float(info["fps"])
        self.data_path = info["data_path"]
        self.video_path = info["video_path"]
        self.samples = self.build_sample_index()
        self.full_windows = len(self.samples)
        if terminal_windows:
            self.samples += self.build_terminal_index()
        self._table_file = None
        self._table = None
        self._videos = {}
        self._pid = os.getpid()

    @classmethod
    def from_hugging_face(
        cls, directory: Path, *, split: str = "train", action_horizon: int = 50,
        revision: str = ROBODOJO_REVISION, seed: int = 42,
        validation_fraction: float = 0.1, test_fraction: float = 0.1, terminal_windows: bool = False,
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown RoboDojo split: {split}")
        root = download_robodojo(directory, revision=revision)
        splits = split_robodojo_episodes(
            read_robodojo_episodes(root), seed=seed, validation_fraction=validation_fraction,
            test_fraction=test_fraction,
        )
        return cls(
            splits[split], action_horizon, root=root, revision=revision, terminal_windows=terminal_windows,
        )

    def build_sample_index(self) -> list[tuple[int, int]]:
        return [
            (episode_id, timestep)
            for episode_id, row in self.episodes.items()
            for timestep in range(row["length"] - self.action_horizon + 1)
        ]

    def build_terminal_index(self) -> list[tuple[int, int]]:
        """Windows that start too late for a full action chunk. Their missing actions must not be trained on."""
        return [
            (episode_id, timestep)
            for episode_id, row in self.episodes.items()
            for timestep in range(max(row["length"] - self.action_horizon + 1, 0), row["length"])
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getstate__(self):
        # Spawned PyTorch workers open their own codecs and parquet shards.
        return {**vars(self), "_videos": {}, "_table": None, "_table_file": None}

    def close(self) -> None:
        for _, container in self._videos.values():
            container.close()
        self._videos.clear()

    def _file(self, relative: str) -> Path:
        path = self.root / relative
        if self.revision is not None:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(
                ROBODOJO_REPO, relative, repo_type="dataset", revision=self.revision,
                local_dir=self.root,
            ))
        return path

    def _data_file(self, episode: dict) -> str:
        return self.data_path.format(
            chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"]
        )

    def _read_table(self, relative: str):
        from pyarrow import parquet

        if relative != self._table_file:
            self._table = parquet.read_table(
                self._file(relative), columns=["index", "episode_index", "frame_index", "observation.state", "observation.velocity", "action"],
            )
            self._table_file = relative
        return self._table

    def vectors(self) -> dict[str, np.ndarray]:
        """Read raw vectors and their episode IDs without decoding video or repeating action chunks."""
        groups = defaultdict(list)
        for episode_id, episode in self.episodes.items():
            groups[self._data_file(episode)].append(episode_id)
        vectors = defaultdict(list)
        for relative, episode_ids in groups.items():
            table = self._read_table(relative)
            rows = table.filter(np.isin(table["episode_index"].to_numpy(), episode_ids))
            if len(rows) != sum(self.episodes[episode_id]["length"] for episode_id in episode_ids):
                raise ValueError(f"Robot-vector row count does not match the episode metadata in {relative}")
            for field, column in (("state", "observation.state"), ("actions", "action"), ("velocity", "observation.velocity")):
                array = rows[column].combine_chunks()
                values = array.flatten().to_numpy().astype(np.float32, copy=False)
                if values.size != len(rows) * 14:
                    raise ValueError(f"Expected 14-D RoboDojo vectors in {relative}")
                vectors[field].append(values.reshape(len(rows), 14))
            vectors["episode_index"].append(rows["episode_index"].to_numpy())
        if not groups:
            raise ValueError("No RoboDojo episodes available to fit normalization")
        vectors = {field: np.concatenate(parts) for field, parts in vectors.items()}
        # The command sent one frame earlier. At an episode's first frame there is none, so use the measured state.
        episodes = vectors["episode_index"]
        previous = np.concatenate([vectors["state"][:1], vectors["actions"][:-1]])
        first = np.concatenate([[True], episodes[1:] != episodes[:-1]])
        previous[first] = vectors["state"][first]
        vectors["previous_actions"] = previous
        return vectors

    def _load_window(self, episode: dict, timestep: int):
        table = self._read_table(self._data_file(episode))
        start = episode["dataset_from_index"] + timestep
        steps = min(self.action_horizon, episode["length"] - timestep)
        end = start + steps
        offset = start - table["index"][0].as_py()
        if offset < 0:
            raise ValueError(f"Parquet shard starts after episode {episode['episode_index']}, frame {timestep}")
        previous_row = table.slice(offset - 1, 1) if timestep > 0 and offset > 0 else None
        if timestep > 0 and (
            previous_row is None or previous_row["frame_index"][0].as_py() != timestep - 1
            or previous_row["episode_index"][0].as_py() != episode["episode_index"]
        ):
            raise ValueError(f"Missing previous frame at episode {episode['episode_index']}, frame {timestep}")
        table = table.slice(offset, steps)
        if (
            end > episode["dataset_to_index"]
            or table["index"].to_pylist() != list(range(start, end))
            or table["frame_index"].to_pylist() != list(range(timestep, timestep + steps))
            or table["episode_index"].to_pylist() != [episode["episode_index"]] * steps
        ):
            raise ValueError(f"Misaligned data at episode {episode['episode_index']}, frame {timestep}")
        state = np.asarray(table["observation.state"][0].as_py(), dtype=np.float32)
        # Measured at this frame (rad/s), so it is causal. The previous command was sent one frame earlier.
        velocity = np.asarray(table["observation.velocity"][0].as_py(), dtype=np.float32)
        previous = state if previous_row is None else np.asarray(previous_row["action"][0].as_py(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if state.shape != (14,) or actions.shape != (steps, 14):
            raise ValueError("Expected 14-D RoboDojo state and action vectors")
        if steps < self.action_horizon:
            # Filler only. action_steps tells the loss to ignore it.
            actions = np.concatenate([actions, np.repeat(actions[-1:], self.action_horizon - steps, axis=0)])
        return from_numpy(state), from_numpy(actions), from_numpy(velocity), from_numpy(previous)

    def load_images(self, episode_id: int, timestep: int):
        import av

        episode = self.episodes[episode_id]
        images = {}
        for camera, key in RGB_CAMERAS.items():
            prefix = f"videos/{key}/"
            relative = self.video_path.format(
                video_key=key, chunk_index=episode[prefix + "chunk_index"],
                file_index=episode[prefix + "file_index"],
            )
            current = self._videos.get(camera)
            if current is None or current[0] != relative:
                if current is not None:
                    self._videos.pop(camera)[1].close()
                self._videos[camera] = (relative, av.open(str(self._file(relative))))
            container = self._videos[camera][1]
            stream = container.streams.video[0]
            timestamp = episode[prefix + "from_timestamp"] + timestep / self.fps
            tolerance = 0.5 / self.fps
            container.seek(math.floor(timestamp / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.time is None or frame.time < timestamp - tolerance:
                    continue
                if frame.time > timestamp + tolerance:
                    break
                images[camera] = rgb_tensor(frame.to_image())
                break
            if camera not in images:
                raise ValueError(f"No {camera} frame at {timestamp:.6f}s for episode {episode_id}")
        return images

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        episode_id, timestep = self.samples[index]
        episode = self.episodes[episode_id]
        state, actions, velocity, previous_action = self._load_window(episode, timestep)
        return {
            "images": self.load_images(episode_id, timestep),
            "state": state,
            "actions": actions,
            "velocity": velocity,
            "previous_action": previous_action,
            "action_steps": min(self.action_horizon, episode["length"] - timestep),
            "instruction": episode["instruction"],
        }


class ActionChunkDataset:
    """Read the JSONL shards written by the project's LeRobot exporter."""

    def __init__(
        self, root: Path, horizon: int, held_out_seeds: list[int], *, held_out: bool = False
    ) -> None:
        if horizon < 1:
            raise ValueError("action_horizon must be positive")
        self.root = root.resolve()
        self.horizon = horizon
        held_out_seeds = set(held_out_seeds)
        episodes = defaultdict(list)
        for shard in sorted(root.glob("data/chunk-*/*.jsonl")):
            with shard.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if (int(row["seed"]) in held_out_seeds) == held_out:
                        episodes[row["episode_index"]].append(row)
        if not episodes:
            split = "held-out" if held_out else "training"
            raise ValueError(f"No {split} frames found in {root}/data/chunk-*/*.jsonl")

        self.episodes = [sorted(rows, key=lambda row: row["frame_index"]) for rows in episodes.values()]
        for rows in self.episodes:
            if [row["frame_index"] for row in rows] != list(range(len(rows))):
                raise ValueError(f"Missing or duplicate frames in episode {rows[0]['episode_id']}")
            if len({(row["episode_id"], row["seed"]) for row in rows}) != 1:
                raise ValueError(f"Mixed trajectories in episode index {rows[0]['episode_index']}")
        self.frames = [
            (episode, frame)
            for episode, rows in enumerate(self.episodes)
            for frame in range(len(rows))
        ]

    def __len__(self) -> int:
        return len(self.frames)

    def vectors(self) -> dict[str, np.ndarray]:
        return {
            **{
                target: np.array([row[source] for rows in self.episodes for row in rows], dtype=np.float32)
                for target, source in (("state", "observation.state"), ("actions", "action"))
            },
            "episode_index": np.repeat(np.arange(len(self.episodes)), [len(rows) for rows in self.episodes]),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame = self.frames[index]
        rows = self.episodes[episode]
        row = rows[frame]
        chunk = rows[frame : frame + self.horizon]
        valid_steps = len(chunk)
        actions = [item["action"] for item in chunk]
        actions.extend([actions[-1]] * (self.horizon - valid_steps))
        images = {}
        for key, filename in row.items():
            if key.startswith("observation.images.") and filename:
                path = (self.root / filename).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError(f"Image path leaves the dataset directory: {filename}")
                with Image.open(path) as image:
                    images[key.removeprefix("observation.images.")] = np.array(image.convert("RGB"))
        return {
            "state": np.asarray(row["observation.state"], dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "images": images,
            "prompt": row["task"],
            "valid_steps": valid_steps,
        }


def load_pi05_dataset(config, *, split: str, dataset_path: Path | None = None):
    settings = config["pi05"]
    root = dataset_path or Path(settings["dataset"])
    horizon = settings["model"]["action_horizon"]
    source = settings.get("dataset_source", "local_export")
    if source == "real_robodojo":
        return RoboDojoDataset.from_hugging_face(
            root, split=split, action_horizon=horizon, **settings.get("dataset_split", {}),
            # Validation keeps full windows only, so its loss stays comparable between runs.
            terminal_windows=split == "train" and settings.get("terminal_windows", False),
        )
    if source == "local_export":
        test_seeds = set(config["held_out_seeds"])
        validation_seeds = set(settings.get("validation_seeds", ()))
        if validation_seeds & test_seeds:
            raise ValueError("Local validation and test seeds must be disjoint")
        if split == "validation":
            if not validation_seeds:
                raise ValueError("Set pi05.validation_seeds for local-export validation")
            return ActionChunkDataset(root, horizon, sorted(validation_seeds), held_out=True)
        if split == "test":
            return ActionChunkDataset(root, horizon, sorted(test_seeds), held_out=True)
        if split == "train":
            return ActionChunkDataset(root, horizon, sorted(test_seeds | validation_seeds))
    raise ValueError(f"Unsupported Pi 0.5 dataset source or split: {source}, {split}")


def inspect_dataset(path: Path, *, success_only: bool = False) -> dict[str, Any]:
    info_path = path / "meta" / "info.json"
    if info_path.is_file():
        if success_only:
            raise ValueError("--success-only applies to rollout directories")
        stats_path = path / "meta" / "stats.json"
        return {
            "format": "lerobot",
            "path": str(path),
            "info": json.loads(info_path.read_text(encoding="utf-8")),
            "stats": json.loads(stats_path.read_text(encoding="utf-8")),
        }

    if not discover_episodes(path):
        raise ValueError(f"No rollout episodes or LeRobot metadata found at {path}")

    dataset = DemonstrationDataset.from_rollout_dir(path, success_only=success_only)
    return {"format": "rollouts", "path": str(path), **dataset.dataset_stats()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Rollout directory or LeRobot export")
    parser.add_argument("--success-only", action="store_true", help="Count only successful rollouts")
    args = parser.parse_args()
    try:
        summary = inspect_dataset(args.path, success_only=args.success_only)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print_json(summary)
