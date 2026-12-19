# Real RoboDojo YAM | pretrained readiness and hold baseline

16 December 2026, UTC. First VM inspection 09:04:51, W&B completion about 09:21:50. Approximately 17 minutes through measurement and reporting, including recovery. Local archive transfer and VM shutdown followed.

**Decision** Use the hold errors for future paired comparisons. Use the native probe to budget inference time only. Pretrained YAM physical errors and task success are unmeasured.

## Compatibility

[SE3 Labs recordings](https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500) contain 500 successful demonstrations across 10 tasks, 677,777 frames, at 30 Hz. Each 14-vector holds six left joint angles in radians, left opening (1 open), six right angles and right opening. States measure follower positions. Targets are absolute leader joint-space commands. The probe used left RGB views from topdown, wrist_left and wrist_right in base, left wrist and right wrist slots. Frames go from 640 by 360 through aspect-preserving 224 square padding to [-1,1]. OpenPI's PaliGemma tokenizer encodes the instruction and discretized train-normalized state before the Action prefix. Raw action normalization and inversion matched all 128 prepared windows within tolerance. The probe never supplies target actions to the model.

[OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) supplies a base for fine-tuning. The nine assets in checkpoint_info.json contain no YAM statistics. No verified mapping from the 32 channels to YAM, joint signs, gripper coding, or delta versus absolute decoding was found. Fitting train quantiles alone cannot resolve these choices. The local training wrapper slices projections, so it was bypassed. Native output coordinates have no confirmed physical interpretation for this robot.

[RoboDojo robot configs](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/1c1755931445fa74c4ccf3a6dcd240fc9bf2f85e/env_cfg/robot) cover dual X5 and X5/Franka. The local Push-T adapter and Isaac Lab installation supply no equivalent YAM task. No expert replay was possible. Simulator timestep, replanning interval, reset distribution, episode horizon and success conditions are unverified. Zero simulator environments and zero rollouts. Seeds 0-99 are reserved. Success, Wilson interval, failures, timeouts, returns, completion times, geometry, safety, environment rates and rollout videos are unavailable. Demonstrator successes are not policy outcomes.

## Hold reference

Split by episode within each family with seed 42. Train 400, validation 50, test 50. No overlapping IDs or duplicate full command sequences. No test predictions or test-derived statistics. The CPU duplicate audit hashed all trajectories. All 64,883 complete validation windows scored. No invalid windows. The GPU reduction used raw follower position at t against commands t through t+49. An independent CPU implementation reproduced per-axis and horizon metrics. Average validation demonstration length 1,346.66 frames. See episode_results.csv and offline_metrics.json for unweighted summaries, per-axis and horizon arrays.

| Pooled metric | Estimate | 95% episode bootstrap |
|---|---:|---:|
| Joint MAE, rad | 0.10471 | 0.09803-0.11168 |
| Joint RMSE, rad | 0.20773 | 0.19740-0.21768 |
| Gripper MAE, fraction | 0.16390 | 0.14577-0.17996 |
| Gripper RMSE, fraction | 0.30383 | 0.28407-0.32073 |
| Combined MSE, mixed units | 0.05018 | 0.04563-0.05487 |

![Joint MAE](plots/hold_mae.png)
![Horizon](plots/hold_horizon.png)

## Model and hardware

One Singapore L4, 23,034 MiB reported by nvidia-smi. CUDA reported 21.84 GiB free of 22.03 GiB usable at probe start. 4 cores, 8 vCPUs, 31.34 GiB RAM, 29.51 GiB available. Disk free 115 GiB initially and 82.1 GiB at probe start. Driver 580.196.07 supports CUDA 13.0. Isolated Torch 2.7.1+cu126 uses CUDA 12.6. FP16 and BF16 supported. Isaac environment unchanged. No existing base weights found in inspected project and caches.

Verified GCS objects against CRC32C. Used upstream Orbax mappings and pi05_aloha architecture only. The first save stalled and required a VM reset. The successful converter used meta allocation, strict assignment and streamed FP32 serialization to avoid a second copy. The unused Gemma expert vocabulary head has no source weights and was omitted. PaliGemma embeddings remain tied. Strict inference load matched every key and shape. 3,353,433,872 parameters. SHA-256 8f8db0ab110c5d2b1c41529ddf246c672efe5b9a5b14c25a0aeb62416472b6c1. File on persistent disk at ~/base/checkpoints/pretrained/pi05/model.safetensors.

## Native model microbenchmark

Real validation episode 25. Eager eval under inference_mode, 10 denoising steps, 50 by 32 output. BF16 mixed precision RMS difference from FP32 on frame 0 was 0.00403. Matched per-frame noise. Parallel comparison used first two samples only. Numerical agreement is approximate. No claim of equivalent robot behavior.

| Batch | Chunks/s | RMS difference | Peak allocated GB |
|---:|---:|---:|---:|
| 1 | 2.365 | 0 | 7.15 |
| 2 | 3.684 | 0.00561 | 7.30 |
| 4 | 5.108 | 0.00475 | 7.62 |
| 8 | 5.846 | 0.00493 | 8.21 |
| 16 | 5.813 | 0.00652 | 9.43 |
| 32 | 5.631 | 0.00531 | 11.85 |

Select 8 for 2.47x sequential throughput. The gap to 16 is small. Stopped when throughput dropped over 3%, before 64 and 128. CUDA-event latency across 32 single calls averaged 422.8 ms, SD 8.0, median 421.4, p95 439.3 and p99 447.1 ms. Tail estimates are preliminary. Larger batches used five timed repeats. Two warmups per batch. Inputs already on GPU. Peak reserved 14.06 GB. GPU utilization averaged 43.76% across sampled preparation, loading and inference, peaking at 100%. Resource monitoring excludes hold scoring. No simulator queue. Loader-only rates were 40.06, 61.82 and 83.27 samples/s for 0, 2 and 4 workers. Fork stalled after CUDA initialization. Spawn with four persistent workers performed best. This is not an end-to-end policy benchmark.

![Throughput](plots/probe_rate.png)
![Latency](plots/probe_latency.png)
![Utilization](plots/gpu.png)
![VRAM](plots/vram.png)

## Execution record

Offline W&B project pi05-robodojo, group pretrained-baseline. Hardware 59op4roj and validation ht217xeo are under wandb/. No training, extra cloud resources or firewall edits. No local Git commit was available. source.tar.gz captures the executed sources. Added scripts/convert_base.py, yam_hold.py, native_probe.py, native_report.py and run_native.sh. Updated src/utils.py for W&B names and tags. Local scripts were formatted after transfer. See stage00_baseline/NATIVE.md for dependencies, environment and resume instructions. Reproduce in a dedicated Linux workspace with `bash scripts/run_native.sh`. The combined script was syntax checked. Its stages were executed individually.

Principal VM commands, with tmux wrappers and output redirects omitted. The source archive includes fetch and data.sh. manifest2.json records GCS object versions. The CPU audit is crosscheck.py.

```bash
cd ~/base
git clone --depth 1 https://github.com/Physical-Intelligence/openpi
(cd openpi && GIT_LFS_SKIP_SMUDGE=1 ~/.local/bin/uv sync --frozen --python 3.11)
cp -r --remove-destination openpi/src/openpi/models_pytorch/transformers_replace/* openpi/.venv/lib/python3.11/site-packages/transformers/
curl -s 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/pi05_base/&fields=items(name,size,md5Hash)' > manifest.json
bash fetch
curl -fsSL 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/pi05_base/&fields=items(name,size,crc32c,generation)' > manifest2.json
bash data.sh
export OUT=results/baseline/pi05_base/l4-20261216T0904 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
openpi/.venv/bin/python -u scripts/yam_hold.py
openpi/.venv/bin/python -u scripts/convert_base.py
sha256sum checkpoints/pretrained/pi05/model.safetensors > sha
openpi/.venv/bin/python -u scripts/native_probe.py
openpi/.venv/bin/python "$OUT/crosscheck.py"
openpi/.venv/bin/python -u scripts/native_report.py
```
