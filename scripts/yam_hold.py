"""Episode-level evaluation, raw follower positions versus leader commands."""

import csv
import json
import time
import os
import subprocess
from pathlib import Path
import numpy as np
import torch
from src.dataset import (
    RoboDojoDataset,
    read_robodojo_episodes,
    split_robodojo_episodes,
    ROBODOJO_REVISION,
    RGB_CAMERAS,
    ROBODOJO_REPO,
)
from src.utils import read_config

root = Path("data")
out = Path(os.environ["OUT"])
out.mkdir(parents=True, exist_ok=True)


def save(name, data):
    p = out / (name + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(p)


def setup():
    cfg = read_config(Path("configs/train.yaml"))["pi05"]["dataset_split"]
    eps = read_robodojo_episodes(root)
    splits = split_robodojo_episodes(eps, **cfg)
    ids = {k: [e["episode_index"] for e in v] for k, v in splits.items()}
    assert len(set(sum(ids.values(), []))) == len(eps) == 500
    assert all(
        a["dataset_to_index"] == b["dataset_from_index"] for a, b in zip(eps, eps[1:])
    )
    save(
        "evaluation_seeds",
        dict(
            split=cfg,
            ids=ids,
            revision=ROBODOJO_REVISION,
            frames=sum(e["length"] for e in eps),
            sampling="42 + frame index",
            bootstrap=42,
            planned_simulator=list(range(100)),
        ),
    )
    return splits


def videos(ds):
    from concurrent.futures import ThreadPoolExecutor

    e = next(iter(ds.episodes.values()))

    def fetch(key):
        prefix = "videos/" + key + "/"
        rel = ds.video_path.format(
            video_key=key,
            chunk_index=e[prefix + "chunk_index"],
            file_index=e[prefix + "file_index"],
        )
        path = root / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "-o",
                    str(path) + ".part",
                    f"https://huggingface.co/datasets/{ROBODOJO_REPO}/resolve/{ROBODOJO_REVISION}/{rel}",
                ],
                check=True,
            )
            Path(str(path) + ".part").replace(path)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, RGB_CAMERAS.values()))


joints = [*range(6), *range(7, 13)]


def metrics(a, s, n):
    mae = a.sum(0) / (50 * n)
    mse = s.sum(0) / (50 * n)
    return {
        **{
            k + "_" + m: float(f(v[idx].mean()))
            for k, idx in [("joint", joints), ("gripper", [6, 13])]
            for m, v, f in [("mae", mae, float), ("rmse", mse, np.sqrt)]
        },
        "action_mse": float(mse.mean()),
        "per_axis_mae": mae.tolist(),
        "per_axis_rmse": np.sqrt(mse).tolist(),
        "horizon_mse": (s.mean(1) / n).tolist(),
    }


def main():
    splits = setup()
    ds = RoboDojoDataset(splits["validation"], root=root)
    from src.preprocessing import fit_normalization
    from openpi.shared.normalize import save as write_stats

    write_stats(
        out, fit_normalization(RoboDojoDataset(splits["train"], root=root).vectors())
    )
    start = time.perf_counter()
    rows, parts = [], []
    for i, e in sorted(ds.episodes.items()):
        p = out / f"episode-{i}.npz"
        if not p.exists():
            table = ds._read_table(ds._data_file(e))
            t = table.slice(
                e["dataset_from_index"] - table["index"][0].as_py(), e["length"]
            )
            assert np.all(t["episode_index"].to_numpy() == i)
            assert np.array_equal(t["frame_index"].to_numpy(), np.arange(e["length"]))
            assert np.array_equal(
                t["index"].to_numpy(),
                np.arange(e["dataset_from_index"], e["dataset_to_index"]),
            )
            x, y = [
                torch.tensor(
                    t[k].combine_chunks().flatten().to_numpy().reshape(-1, 14),
                    device="cuda",
                    dtype=torch.float64,
                )
                for k in ("observation.state", "action")
            ]
            err = x[:-49, None, :] - y.unfold(0, 50, 1).transpose(1, 2)
            valid = err.isfinite().all((1, 2))
            err = err[valid]
            assert len(err)
            tmp = p.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                a=err.abs().sum(0).cpu().numpy(),
                s=err.square().sum(0).cpu().numpy(),
                n=len(err),
            )
            tmp.replace(p)
        with np.load(p) as z:
            a, s, n = z["a"], z["s"], int(z["n"])
        parts.append((a, s, n))
        rows.append(
            dict(
                episode=i,
                task=e["task_family"],
                frames=e["length"],
                windows=n,
                **{k: v for k, v in metrics(a, s, n).items() if isinstance(v, float)},
            )
        )
    seconds = time.perf_counter() - start
    with open(out / "episode_results.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    a, s, n = map(np.stack, zip(*parts))
    result = metrics(a.sum(0), s.sum(0), n.sum())
    rng = np.random.default_rng(42)
    counts = rng.multinomial(len(n), np.ones(len(n)) / len(n), 2000)
    summaries = {}
    for k in (
        "joint_mae",
        "joint_rmse",
        "gripper_mae",
        "gripper_rmse",
        "action_mse",
        "frames",
    ):
        v = np.array([r[k] for r in rows])
        if k == "frames":
            boot = counts @ v / len(n)
        elif k.endswith("rmse"):
            boot = np.sqrt((counts @ (n * v**2)) / (counts @ n))
        else:
            boot = (counts @ (n * v)) / (counts @ n)
        summaries[k] = dict(
            mean=v.mean(),
            std=v.std(ddof=1),
            p5_median_p95=np.percentile(v, [5, 50, 95]).tolist(),
            pooled_ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    save(
        "offline_metrics",
        dict(
            hold=result,
            episode_summary=summaries,
            windows=int(n.sum()),
            excluded=len(ds) - int(n.sum()),
            seconds=seconds,
            pi05=None,
        ),
    )
    print(rows[0], n.sum(), flush=True)
    videos(ds)


if __name__ == "__main__":
    main()
