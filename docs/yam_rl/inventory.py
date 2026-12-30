"""Build the YAM environment inventory from local LeRobot metadata only."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import json
from statistics import median

import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "data/real-robodojo-teleop-500"
CAMERAS = ["observation.images." + c for c in
           ("topdown_left", "wrist_left_left", "wrist_right_left")]


def present(key, row, suffix):
    path = ROOT / key / f"chunk-{row[key+'/chunk_index']:03d}" / f"file-{row[key+'/file_index']:03d}.{suffix}"
    return path.is_file()


def main():
    info = json.loads((ROOT / "meta/info.json").read_text())
    keys = ["videos/" + c for c in CAMERAS]
    columns = ["episode_index", "task_family", "instruction", "length"]
    columns += [k + "/" + f for k in ["data", *keys] for f in ("chunk_index", "file_index")]
    rows = pq.read_table(ROOT / "meta/episodes", columns=columns).to_pylist()
    assert len(rows) == info["total_episodes"] == len({r["episode_index"] for r in rows})
    assert sum(r["length"] for r in rows) == info["total_frames"]
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda x: x["episode_index"]):
        assert r["instruction"].strip() and r["length"] > 0
        groups[r["task_family"]].append(r)
    with (OUT / "inventory.csv").open("w", newline="", encoding="utf-8") as f, (
        OUT / "instructions.csv"
    ).open("w", newline="", encoding="utf-8") as g:
        summary, prompts = csv.writer(f), csv.writer(g)
        summary.writerow("family episodes variants frames min_frames median_frames max_frames data_file_present all_rgb_files_present".split())
        prompts.writerow(["family", "instruction", "count", "episode_ids"])
        for family, episodes in sorted(groups.items()):
            lengths = [r["length"] for r in episodes]
            counts = Counter(r["instruction"] for r in episodes)
            summary.writerow([family, len(episodes), len(counts), sum(lengths), min(lengths),
                              median(lengths), max(lengths), sum(present("data", r, "parquet") for r in episodes),
                              sum(all(present(k, r, "mp4") for k in keys) for r in episodes)])
            for text, count in sorted(counts.items()):
                ids = [str(r["episode_index"]) for r in episodes if r["instruction"] == text]
                prompts.writerow([family, text, count, " ".join(ids)])


if __name__ == "__main__":
    main()
