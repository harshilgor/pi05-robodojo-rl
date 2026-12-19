"""python eval3.py OUT_DIR name=CKPT[:averaged][:shortcuts] ...
Same 300 validation windows (30 per task, all 10 tasks) and 100 training windows as the earlier evaluations.
8 samples per validation window with the same noise for every model; 4 per training window.
With :shortcuts, also run velocity and previous-command tests on the validation windows (first 4 noise draws)."""
import sys, time; sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, torch
from openpi.shared.normalize import load
from src.dataset import load_pi05_dataset
from src.model import attach_velocity_encoder, load_pi05_for_lora
from src.preprocessing import Pi05Preprocessor, YAM_JOINTS
from src.trainer import torch_policy_batch
from src.utils import load_torch_checkpoint, read_config
cfg = read_config(Path("configs/train.yaml")); s = cfg["pi05"]
m = load_pi05_for_lora(s["torch"]["pretrained_checkpoint"], trainable="action_expert")
attach_velocity_encoder(m)  # switched off (zeroed) for checkpoints trained without it
W = {}
for split, per in (("validation", 30), ("train", 10)):
    ds = load_pi05_dataset(cfg, split=split); by = {}
    for i, (e, t) in enumerate(ds.samples[:ds.full_windows]): by.setdefault(ds.episodes[e]["task_family"], []).append(i)
    W[split] = [(f[-2:], ds.samples[int(i)][0], int(i), ds[int(i)]) for f in sorted(by) for i in np.random.default_rng(7).choice(by[f], per, replace=False)]
    ds.close()
print("windows loaded", {k: len(v) for k, v in W.items()}, flush=True)
J = np.array(YAM_JOINTS)
def run(pre, w, k, change=None):
    P = []
    for n, (f, e, i, x) in enumerate(w):
        x = dict(x) if change is None else change(dict(x), n)
        o, _ = torch_policy_batch([x] * k, pre, "cuda")
        z = torch.randn((8, 50, 32), device="cuda", generator=torch.Generator("cuda").manual_seed(i))[:k]
        with torch.no_grad(): a = m.sample_actions("cuda", o, noise=z).float().cpu().numpy()
        P.append(np.stack([pre.restore_actions(v, x["state"], x["previous_action"]) for v in a]))
    return np.stack(P)
rng = np.random.default_rng(3); nv = len(W["validation"]); perm = rng.permutation(nv)
vel = np.stack([np.asarray(x[3]["velocity"]) for x in W["validation"]])
sign = rng.choice([-1.0, 1.0], size=(nv, 14))
def with_velocity(v): return lambda x, n: {**x, "velocity": torch.as_tensor(v[n], dtype=torch.float32)}
def shifted_command(d): return lambda x, n: {**x, "previous_action": torch.as_tensor(np.asarray(x["previous_action"]) + d * sign[n] * np.isin(np.arange(14), J), dtype=torch.float32)}
spread = np.quantile(vel, .99, axis=0) - np.quantile(vel, .01, axis=0)
TESTS = {"velocity_zero": with_velocity(np.zeros_like(vel)), "velocity_shuffled": with_velocity(vel[perm]),
         "velocity_noisy": with_velocity(vel + np.random.default_rng(4).normal(size=vel.shape) * 0.1 * spread),
         "velocity_reversed": with_velocity(-vel)}
CMD = {"command_off_0.01": shifted_command(.01), "command_off_0.03": shifted_command(.03), "command_off_0.05": shifted_command(.05)}
for arg in sys.argv[2:]:
    t0 = time.time(); name, spec = arg.split("="); path, *flags = spec.split(":"); ck = Path(path); load_torch_checkpoint(ck, m, reset_missing=True)
    if "averaged" in flags:
        w = torch.load(ck / "averaged.pt", map_location="cpu", weights_only=True)
        with torch.no_grad(): [p.copy_(w[n]) for n, p in m.named_parameters() if p.requires_grad and n in w]
    m.eval(); pre = Pi05Preprocessor(m.config, load(ck / "assets/robodojo"), s["cameras"], require_all_cameras=True); out = {}
    for split, w in W.items():
        out[split + "_p"] = run(pre, w, 8 if split == "validation" else 4)
        for key, field in (("y", "actions"), ("q", "state"), ("v", "velocity"), ("a", "previous_action")):
            out[f"{split}_{key}"] = np.stack([np.asarray(x[3][field]) for x in w])
        out[split + "_t"] = np.array([x[0] for x in w]); out[split + "_e"] = np.array([x[1] for x in w])
    if "shortcuts" in flags:
        tests = dict(TESTS) if pre.velocity_normalizer is not None else {}
        pass  # previous-command tests are computed exactly in metrics3.py
        for key, change in tests.items(): out["test_" + key] = run(pre, W["validation"], 4, change)
    if "latency" in flags:   # time per chunk for 1, 2, 4 and 8 samples (after warm-up), on 20 validation windows
        lat = {}
        for k in (1, 2, 4, 8):
            ts = []
            for n_, (f, e, i, x) in enumerate(W["validation"][:22]):
                o, _ = torch_policy_batch([x] * k, pre, "cuda"); torch.cuda.synchronize(); t1 = time.time()
                with torch.no_grad(): m.sample_actions("cuda", o, noise=torch.randn((k, 50, 32), device="cuda"))
                torch.cuda.synchronize()
                if n_ >= 2: ts.append(time.time() - t1)
            lat[k] = float(np.median(ts)); print("LATENCY", name, k, "samples: %.3f s per chunk" % lat[k], flush=True)
        out["latency_samples"] = np.array(list(lat)); out["latency_seconds"] = np.array(list(lat.values()))
    np.savez_compressed(f"{sys.argv[1]}/{name}.npz", **out); print("SAVED", name, "%.0fs" % (time.time() - t0), flush=True)
