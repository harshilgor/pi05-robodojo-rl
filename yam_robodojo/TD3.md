# Residual TD3 for the dual YAM charger task

Keep the verified step 11000 EMA server running with four samples. The server takes the last applied command as its reference. It never receives simulator object poses. The CPU trainer observes measured joint and gripper state, previous applied command, current base command and a target five frames ahead within the 50-frame plan. Language and images affect the residual indirectly through that plan. Replan every 25 actions. The actor has no direct visual feedback between replans.

The final layer starts at zero. Exploration adds independent Gaussian noise in normalized correction units. Bounds are 0.015 radians per joint and 0.04 per normalized gripper command relative to the clipped proposal. Saturation is included in the replayed correction. These bounds are per command and do not limit cumulative drift.

Each critic regresses the discounted one-step target using the lower of two smoothed target values. The actor maximizes Q1 every second critic update. Target networks interpolate by 0.005. A true ending suppresses the next value. A timeout bootstraps from the last observation. The same per-action discount of 0.997 is used for shaping and learning. Positive shaped progress alone cannot establish completion.

## Run

On the prepared L4, use the files in the same directory as train_td3.py. The smoke launcher expects official charger layouts 0 through 20 alongside it, the prepared RoboDojo installation and the existing smoke environment. Use a fresh directory for each smoke run. The launcher starts the verified server and ends that process on exit. VM shutdown must be managed separately.

    bash td3_smoke.sh
    python verify_td3.py report

The smoke preset uses 128 actions, a 64-action warmup, batch 32 and a small replay. It is disposable. For the actual pilot, start the same baseline_server.py as in td3_smoke.sh and wait for READY. From the RoboDojo root with YAM pointing at the scripts, run the following under an approved compute budget.

    TD3_STEPS=10000 TD3_PAIRS=2 bash "$YAM/td3_pilot.sh"

The launcher uses a fresh Isaac process per comparison mode to avoid consecutive resets of the same scene. The runner retries an unstable reset twice with the same layout and seed. It never silently replaces the layout. Set TD3_OUT to select a fresh output directory. The launcher does not start the GPU, launch the inference server or stop the VM.

TD3_STEPS counts all training actions including warmup. Each episode ends at native completion, timeout or the remaining budget. The last partial episode is bootstrapped. Full defaults use 1000 warmup actions, 256 samples per update and a 100000-transition ring. Training cycles over installed IDs from 20 onward. With only ID 20 installed this tests one layout and can overfit it. Validation uses IDs 0 through 9 only. IDs 10 through 19 remain reserved. Compare native successes, steps, progress and correction size across matched seeds. Confirm physical completion separately before claiming efficacy.

Each training episode saves latest.pt atomically with replay, model, targets, optimizers, counters, protocol and CPU Torch RNG. Set TD3_RESUME=1 with the same protocol and a cumulative budget to resume at that boundary. Isaac physics is reset. Logs append, so incomplete attempts after the last checkpoint may have duplicate rows on retry. steps.jsonl contains progress components, normalized deltas and losses. episodes.jsonl contains summaries. A paired comparison freezes learning and exploration. No cloud service is launched by the Python trainer.

