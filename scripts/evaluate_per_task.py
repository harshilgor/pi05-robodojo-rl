"""Score a checkpoint on the same validation windows for each task: python per_task.py RUN_DIR lora|action_expert OUT.json [windows per task]"""
import sys; sys.path.insert(0, ".")
import json
from pathlib import Path
import numpy as np, torch
from openpi.shared.normalize import load
from src.dataset import load_pi05_dataset
from src.evaluate import best_torch_checkpoint
from src.model import load_pi05_for_lora
from src.preprocessing import Pi05Preprocessor
from src.trainer import torch_policy_batch
from src.utils import load_torch_checkpoint, read_config
run, mode, dest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); per = int(sys.argv[4]) if len(sys.argv) > 4 else 30
cfg = read_config(Path("configs/train.yaml")); s = cfg["pi05"]; J = [*range(6), *range(7, 13)]; G = [6, 13]
ck = best_torch_checkpoint(run); m = load_pi05_for_lora(s["torch"]["pretrained_checkpoint"], trainable=mode); load_torch_checkpoint(ck, m); m.eval()
pre = Pi05Preprocessor(m.config, load(ck / "assets/robodojo"), s["cameras"], require_all_cameras=True)
ds = load_pi05_dataset(cfg, split="validation"); by = {}
for i, (e, t) in enumerate(ds.samples): by.setdefault(ds.episodes[e]["task_family"], []).append(i)
res = {"checkpoint": str(ck), "windows_per_task": per, "tasks": {}}
for f in sorted(by):
    e = {k: [] for k in ("one", "mean4", "hold", "grip", "grip_hold", "corr", "size", "true")}
    for i in np.random.default_rng(7).choice(by[f], per, replace=False):
        x = ds[int(i)]; o, t = torch_policy_batch([x] * 4, pre, "cuda"); g = torch.Generator("cuda").manual_seed(int(i))
        with torch.no_grad(): a = pre.restore_actions(m.sample_actions("cuda", o, noise=torch.randn(t.shape, device="cuda", generator=g)).float().cpu().numpy(), x["state"])
        y = np.asarray(x["actions"]); q = np.asarray(x["state"]); p = a.mean(0)
        e["one"].append(np.abs(a[0] - y)[:, J].mean()); e["mean4"].append(np.abs(p - y)[:, J].mean()); e["hold"].append(np.abs(q - y)[:, J].mean())
        e["grip"].append(np.abs(a[0] - y)[:, G].mean()); e["grip_hold"].append(np.abs(q - y)[:, G].mean())
        e["corr"].append(np.corrcoef((p - q)[:, J].ravel(), (y - q)[:, J].ravel())[0, 1]); e["size"].append(np.abs(p - q)[:, J].mean()); e["true"].append(np.abs(y - q)[:, J].mean())
    r = {k: float(np.nanmedian(v) if k == "corr" else np.mean(v)) for k, v in e.items()}; res["tasks"][f] = {**r, "instruction": x["instruction"]}
    print(f"{f[-2:]} joints {r['one']:.4f} avg4 {r['mean4']:.4f} still {r['hold']:.4f} | grip {r['grip']:.3f} still {r['grip_hold']:.3f} | corr {r['corr']:.2f} | {x['instruction'][:34]}", flush=True)
res["mean"] = {k: float(np.mean([t[k] for t in res["tasks"].values()])) for k in ("one", "mean4", "hold", "grip", "grip_hold", "corr", "size", "true")}
dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(res, indent=1)); print("ALL", {k: round(v, 4) for k, v in res["mean"].items()}, flush=True)
