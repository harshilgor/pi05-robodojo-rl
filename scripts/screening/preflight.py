"""Checks before the screening runs: prompt length with 26 state numbers, velocity bins, clipping, causality."""
import sys; sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from openpi.models.tokenizer import PaligemmaTokenizer
from src.dataset import load_pi05_dataset, read_robodojo_episodes
from src.preprocessing import Normalizer, YAM_JOINTS, extend_normalization
from src.utils import read_config
from openpi.shared.normalize import load
cfg = read_config(Path("configs/screen_velocity_command.yaml")); s = cfg["pi05"]
ds = load_pi05_dataset(cfg, split="train"); v = ds.vectors(); ds.close()
stats = extend_normalization(s, load(Path(s["torch"]["continue_from"]) / "assets/robodojo"), v)
print("statistics:", sorted(stats))
vel = v["velocity"][:, YAM_JOINTS]; vn = Normalizer(stats["velocity"].q01, stats["velocity"].q99)
x = vn.normalize(vel); bins = np.digitize(np.clip(x, -1, 1), np.linspace(-1, 1, 257)[:-1]) - 1
print("velocity range per joint (rad/s):", np.round(stats["velocity"].q01, 3), np.round(stats["velocity"].q99, 3))
print("clipped below / above (%):", np.round(100 * (x < -1).mean(0), 2), np.round(100 * (x > 1).mean(0), 2))
print("occupied bins per joint (of 256):", [len(np.unique(bins[:, j])) for j in range(12)])
print("share of frames in the zero-velocity bin (%):", np.round(100 * (bins == (np.digitize(vn.normalize(np.zeros((1, 12))), np.linspace(-1, 1, 257)[:-1]) - 1)).mean(0), 1))
print("quantization step (rad/s):", np.round((stats["velocity"].q99 - stats["velocity"].q01) / 256, 4))
tok = PaligemmaTokenizer(200); worst = 0; rows = []
eps = read_robodojo_episodes(Path(s["dataset"]))
for inst in sorted({e["instruction"] for e in eps}):
    for state in (np.full(26, 0.999), np.full(26, -0.5), np.full(14, 0.999)):  # 3-digit numbers: longest case
        _, mask = tok.tokenize(inst, state); rows.append((int(mask.sum()), len(state), inst[:50]))
L26 = max(r[0] for r in rows if r[1] == 26); L14 = max(r[0] for r in rows if r[1] == 14)
print(f"longest prompt: {L14} tokens with 14 numbers, {L26} with 26 (limit 200)", "OK" if L26 < 200 else "TOO LONG")
c = v["previous_actions"]; e = v["episode_index"]; same = np.r_[False, e[1:] == e[:-1]]
print("previous command = action one frame earlier:", bool(np.allclose(c[same], v["actions"][np.flatnonzero(same) - 1])))
