"""Summarize completed measurements without imputing unobservable outcomes."""

import json
import time
import shutil
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from yam_hold import out, save, Path
from src.utils import wandb_run


def read(key):
    return json.loads((out / (key + ".json")).read_text())


bench = read("benchmark_results")
offline = read("offline_metrics")
hold = offline["hold"]
rows = bench["batches"]
lat = np.array(rows[0]["ms"])
best = max(rows, key=lambda r: r["chunks_per_s"])
speedup = best["chunks_per_s"] / rows[0]["chunks_per_s"]
gpu = np.loadtxt(out / "resource_usage.csv", delimiter=",", skiprows=1, ndmin=2)
config = dict(
    hardware=read("hardware"),
    openpi=subprocess.getoutput("git -C openpi rev-parse HEAD"),
    repository_commit=None,
    split=read("evaluation_seeds"),
    steps=10,
    horizon=50,
    parallel_envs=0,
    dtype=bench["dtype"],
    mode="eager",
    checkpoint=Path("sha").read_text().split()[0],
)
save(
    "checkpoint_info",
    dict(
        source="gs://openpi-assets/checkpoints/pi05_base",
        sha256=config["checkpoint"],
        config=json.load(open("checkpoints/pretrained/pi05/config.json")),
        openpi=config["openpi"],
        assets=sorted(p.name for p in Path("checkpoints/pi05_base/assets").iterdir()),
        verification="GCS CRC32C, strict parameters, unused expert lm_head removed; tied VLM embedding",
        missing=[],
        unexpected=[],
    ),
)
save(
    "closed_loop_metrics",
    dict(
        status="unavailable",
        episodes=0,
        success_rate=None,
        wilson95=None,
        reason="No verified YAM simulator, replay, or native policy action decoder",
    ),
)
(out / "config.yaml").write_text(json.dumps(config, indent=2))
for src in ["manifest2.json", "openpi/uv.lock"]:
    shutil.copy(src, out)
(out / "plots").mkdir(exist_ok=True)


def plot(key, x, y, xlabel, ylabel, style="line"):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    if style == "hist":
        ax.hist(y, bins=12)
    elif style == "bar":
        ax.bar(x, y)
    else:
        ax.plot(x, y, ".-")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    fig.savefig(out / "plots" / (key + ".png"), dpi=130)
    plt.close(fig)


for metric in ["mae", "rmse"]:
    plot(
        "hold_" + metric,
        [side + str(i) for side in "LR" for i in range(1, 7)],
        np.delete(hold["per_axis_" + metric], [6, 13]),
        "Joint",
        "Hold " + metric.upper() + " (rad)",
        "bar",
    )
plot(
    "hold_horizon",
    range(50),
    hold["horizon_mse"],
    "Offset at 30 Hz",
    "Hold MSE (mixed units)",
)
plot(
    "episode_length",
    None,
    np.genfromtxt(out / "episode_results.csv", delimiter=",", skip_header=1, usecols=2),
    "Validation demonstration length (frames)",
    "Episodes",
    "hist",
)
plot("probe_latency", None, lat, "Native batch 1 (ms)", "Calls", "hist")
plot(
    "probe_rate",
    [r["batch"] for r in rows],
    [r["chunks_per_s"] for r in rows],
    "Batch",
    "Native chunks/s",
)
for col, key, label in [(1, "gpu", "GPU use (%)"), (2, "vram", "Device memory (MiB)")]:
    plot(key, gpu[:, 0] - gpu[0, 0], gpu[:, col], "Probe elapsed (s)", label)
stats = dict(
    single_mean_ms=lat.mean(),
    single_std_ms=lat.std(ddof=1),
    single_p50_p95_p99_ms=np.percentile(lat, [50, 95, 99]).tolist(),
    best_batch=best["batch"],
    chunks_per_s=best["chunks_per_s"],
    speedup=speedup,
    peak_bytes=max(r["peak_bytes"] for r in rows),
    gpu_pct_mean=gpu[:, 1].mean(),
    gpu_pct_max=gpu[:, 1].max(),
    workers_fps=bench["workers_fps"],
)
runs = {}
for kind, data in [("hardware", stats), ("validation", hold)]:
    settings = dict(
        run=dict(exp_name="pretrained-baseline"),
        wandb=dict(
            project="pi05-robodojo",
            mode="offline",
            name="pi05-base-zero-shot-v1" + ("-hardware" if kind == "hardware" else ""),
            tags="pi05 pretrained baseline zero-shot yam robodojo parallel-evaluation".split(),
        ),
    )
    with wandb_run(settings, config=config, directory=out, job_type=kind) as run:
        if run:
            import wandb

            run.log({k: v for k, v in data.items() if isinstance(v, (float, int))})
            for p in (out / "plots").glob("*.png"):
                if (kind == "validation") == p.stem.startswith(("hold", "episode")):
                    run.log({p.stem: wandb.Image(str(p))})
            if kind == "hardware":
                for row in rows:
                    run.log({k: v for k, v in row.items() if k != "ms"})
                run.log({f"loader_fps/{k}": v for k, v in bench["workers_fps"].items()})
                for line in gpu:
                    run.log(
                        dict(
                            gpu_pct=line[1],
                            allocated_MiB=line[3],
                            reserved_MiB=line[4],
                            cpu_pct=line[5],
                        )
                    )
            runs[kind] = dict(id=run.id, path=Path(run.dir).parent.name)
save(
    "report",
    dict(
        probe=stats,
        offline=offline,
        closed_loop=read("closed_loop_metrics"),
        wandb=runs,
        config=config,
        finished_utc=time.strftime("%FT%TZ", time.gmtime()),
    ),
)
print(stats, runs)
