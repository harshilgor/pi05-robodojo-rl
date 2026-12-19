# Pretrained diagnostics and YAM hold reference

From a dedicated Linux working directory containing this project's scripts, src, rl_training and configs, run

```bash
bash scripts/run_native.sh
```

Use Ubuntu 22.04 x86-64, NVIDIA driver 580, one L4, 32 GiB host RAM, 80 GB free, git, curl, GNU coreutils, Python 3.10+ and uv with Python 3.11 support. The script uses a dedicated openpi checkout and its frozen uv.lock, applies upstream Transformers 4.53.2 patches with fresh inodes, and uses CPU JAX and CUDA PyTorch. Avoid sharing this checkout with other projects. On Windows check out shell scripts with LF endings. Run in tmux for long jobs.

OUT defaults to a unique directory under results/baseline/pi05_base. Set OUT to an interrupted run's path only for identical code, configuration and dataset. Completed validation episodes are reused. Hardware timings restart. For independent runs use a fresh OUT. Keep the supplied manifest2.json at the working root for generation-pinned GCS downloads. If absent the script reads the live manifest. Keep sha alongside the converted file. Compare its hash with checkpoint_info.json before using another conversion. The raw inputs and checkpoint stay on the VM. Offline logging is the default. Set WANDB_MODE=online only with configured credentials. Use wandb sync on each downloaded offline run folder to publish later. No secret is required for public inputs.

The script expects data/ as the dedicated dataset cache. Its environment sets PYTHONPATH=., JAX_PLATFORMS=cpu, OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. Exact Python dependencies are in the run's uv.lock. The original project had no Git metadata. Use the source archive with the result for the actual measured version.

## Scope

The 50-step hold reference compares raw positions with raw leader commands at offsets 0 through 49 within one episode. The final 49 frames are targets only. No padded windows enter the score. A complete final partial batch is unnecessary because each episode is reduced in one GPU operation. Bootstrapping resamples 50 episodes with replacement 2,000 times and recomputes pooled metrics. Episode summaries are unweighted. Combined MSE mixes radians and gripper fractions.

The native probe preserves 32 channels and does not use the training wrapper that changes projection widths. It uses the pi05_aloha architecture defaults only, no ALOHA data transforms. The strict model excludes the unused expert vocabulary projection, so the resulting file requires the same inference wrapper. No action mapping follows from the normalization round trip. Do not use the results to command a robot.

The hardware probe times repeated fixed batches, including ten denoising steps, after two warmups per size. CUDA events exclude input decoding and transfer. The first two samples are compared with single runs using matching noise. RMS 0.05 in native output coordinates is a diagnostic stop threshold, not physical validation. Loader rates use a separate warmed pass over 32 frames. Task metrics require an independently verified YAM decoder, an equivalent simulator task with reset and success definitions, and successful expert replay.
