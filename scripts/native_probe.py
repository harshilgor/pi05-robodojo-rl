"""Native model diagnostics only. No YAM output slicing or robot commands."""

import time
import subprocess
import shutil
import threading
import csv
import psutil
from torch.utils.data import DataLoader, Subset, default_collate
from torch.utils._pytree import tree_map
from yam_hold import setup, root, out, save, RoboDojoDataset, torch, np
from src.preprocessing import Pi05Preprocessor
from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.shared.normalize import load
from safetensors.torch import load_model
from pathlib import Path


def monitor():
    with open(out / "resource_usage.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "unix",
                "gpu_pct",
                "gpu_MiB",
                "allocated_MiB",
                "reserved_MiB",
                "cpu_pct",
                "available_GiB",
            ]
        )
        while True:
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            w.writerow(
                [
                    time.time(),
                    *gpu.strip().split(","),
                    torch.cuda.memory_allocated() / 2**20,
                    torch.cuda.memory_reserved() / 2**20,
                    psutil.cpu_percent(),
                    psutil.virtual_memory().available / 2**30,
                ]
            )
            f.flush()
            time.sleep(1)


def frames(ds):
    rates = {}
    for n in [0, 2, 4]:
        loader = DataLoader(
            Subset(ds, range(32)),
            batch_size=4,
            num_workers=n,
            pin_memory=True,
            persistent_workers=bool(n),
            prefetch_factor=2 if n else None,
            multiprocessing_context="spawn" if n else None,
            timeout=90 if n else 0,
        )
        for _ in loader:
            pass
        start = time.perf_counter()
        for _ in loader:
            pass
        rates[n] = 32 / (time.perf_counter() - start)
        del loader
        ds.close()
    print(rates)
    return rates


@torch.inference_mode()
def main():
    free, total = torch.cuda.mem_get_info()
    save(
        "hardware",
        dict(
            name=torch.cuda.get_device_name(),
            count=torch.cuda.device_count(),
            free=free,
            total=total,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            available=torch.cuda.is_available(),
            driver=subprocess.getoutput(
                "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
            ),
            cpu=psutil.cpu_count(),
            cores=psutil.cpu_count(False),
            ram=psutil.virtual_memory()._asdict(),
            disk=shutil.disk_usage(".")._asdict(),
            bf16=torch.cuda.is_bf16_supported(),
            fp16=bool(torch.ones(2, device="cuda", dtype=torch.float16).sum() == 2),
        ),
    )
    ds = RoboDojoDataset(setup()["validation"][:1], root=root)
    rates = frames(ds)
    threading.Thread(target=monitor, daemon=True).start()
    cfg = Pi0Config(pi05=True, dtype="float32", pytorch_compile_mode=None)
    prep = Pi05Preprocessor(cfg, load(out), require_all_cameras=True)
    inputs = []
    for i in range(128):
        raw = ds[i]
        x = prep(raw)
        assert np.allclose(
            prep.restore_actions(x.pop("actions")), raw["actions"].numpy(), atol=1e-5
        )
        assert x["tokenized_prompt_mask"].any()
        inputs.append(x)
    ds.close()
    print("inputs ready", ds.samples[0])
    model = PI0Pytorch(cfg)
    model.paligemma_with_expert.gemma_expert.lm_head = None
    path = Path("checkpoints/pretrained/pi05/model.safetensors")
    missing, extra = load_model(model, str(path), strict=True)
    print("strict", missing, extra)
    model.requires_grad_(False).eval().cuda()
    torch.set_float32_matmul_precision("highest")
    noise = torch.stack(
        [
            torch.randn(50, 32, generator=torch.Generator().manual_seed(42 + i))
            for i in range(128)
        ]
    ).cuda()

    def batch(b, offset=0):
        return Observation.from_dict(
            tree_map(
                lambda x: x.pin_memory().cuda(non_blocking=True),
                default_collate(inputs[offset : offset + b]),
            )
        )

    def run(obs, seed):
        return model.sample_actions("cuda", obs, noise=seed, num_steps=10)

    one = batch(1)
    ref = run(one, noise[:1])
    assert ref.shape == (1, 50, 32) and ref.isfinite().all()
    print("FP32 ready")
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    torch.cuda.empty_cache()
    reduced = run(one, noise[:1])
    delta = float((ref - reduced).square().mean().sqrt())
    print("BF16 RMS", delta)
    if not np.isfinite(delta) or delta > 0.05:
        model.float()
        load_model(model, str(path), strict=True)
        reduced = ref
    reference = torch.cat([reduced, run(batch(1, 1), noise[1:2])])
    result = dict(
        workers_fps=rates,
        episode=ds.samples[0][0],
        bf16_rms=delta,
        dtype=str(next(model.paligemma_with_expert.gemma_expert.parameters()).dtype),
        batches=[],
        parameters=sum(p.numel() for p in model.parameters()),
    )
    best = 0
    for b in [1, 2, 4, 8, 16, 32, 64, 128]:
        try:
            torch.cuda.reset_peak_memory_stats()
            obs = batch(b)
            for _ in range(2):
                y = run(obs, noise[:b])
            assert y.isfinite().all()
            rms = float((y[:2] - reference[: min(b, 2)]).square().mean().sqrt())
            if rms > 0.05:
                result["stop"] = f"batch {b} parity RMS {rms}"
                break
            times = []
            for _ in range(32 if b == 1 else 5):
                a, z = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                y = run(obs, noise[:b])
                z.record()
                z.synchronize()
                times.append(a.elapsed_time(z))
            rate = b * 1000 / np.mean(times)
            row = dict(
                batch=b,
                ms=times,
                chunks_per_s=rate,
                parity_rms=rms,
                peak_bytes=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
            print(b, rate, rms, row["peak_bytes"])
            result["batches"].append(row)
            save("benchmark_results", result)
            if row["peak_bytes"] > total * 0.85 or rate < best * 0.97:
                result["stop"] = "memory or throughput limit"
                break
            best = max(best, rate)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            result["stop"] = f"OOM at {b}"
            break
    save("benchmark_results", result)


if __name__ == "__main__":
    main()
