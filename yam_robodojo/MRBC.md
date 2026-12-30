# Multitask residual behavior cloning

## What was trained

The base is frozen π0.5 final_command_torch/11000 with EMA weights. No policy weights are overwritten. All neural heads predict 25 by 14 normalized corrections to a clipped 50-action base prediction. Inputs are the current joint and gripper state, the previous command, and the predicted trajectory including a five-action lookahead. V1 uses those inputs alone. V2 and V3 also receive the three frozen image embeddings, pooled over tokens then compressed to 512 channels each. V3 uses a three-layer transformer with learned position embeddings. All heads are shared across tasks. The instruction conditions the base model.

The cache represents expert states with the human's previous command. These are teacher-forced predictions. Deployment encounters different states and previous commands, so action error alone cannot establish physical success.

## Data and evaluation

The original seed 42 episode split uses 400 training, 50 validation and 50 reserved test episodes. Never train on validation or test. Existing validation data was used during base development. Historical exposure of the base to every test recording was not independently established. The test file was prepared and checked structurally, without computing test scores or tuning against it.

For each episode, visit frames 0, 25, 50 and so on. Use four deterministic noise samples seeded by episode index times 100000 plus frame. The final short chunk contributes only its valid actions. Each cache record includes measured state, previous command, expert actions, frozen predictions, pooled embeddings, within-window prediction dispersion, offset and valid length. For the per-channel residual target subtract the clipped prediction from the expert command. Commands have 6 arm joints and one gripper per side. Joint units are radians. Gripper units are normalized to 0–1.

The frozen policy baseline uses identical clipping. Training bounds are the 75th percentile of absolute training residuals clamped to 0.015–0.10 rad for joints and 0.04–0.25 for grippers. These are offline candidate limits, not validated physical controller settings. Earlier TD3 used smaller limits and on-policy states. Its saturation fraction is not directly comparable.

Each 100-window batch draws ten examples per family, sampling episodes uniformly within each family and windows uniformly within their episode. Training uses AdamW with learning rate 0.0003, weight decay 0.0001, gradient clipping at 1, up to 30 epochs and five epochs of patience. The normalized joint and gripper Huber losses get equal weight. Normalized correction magnitude and joint correction differences receive squared penalties of 0.025 and 0.01. No simulator rewards are used. The selection score weights the two relative MAE changes equally within task, then averages tasks equally. Baseline, constant and ridge corrections are recorded alongside the neural runs. Scores are validation estimates after selection. Bootstrap intervals resample whole episodes within task and do not account for model selection.

## Reproduce from the saved cache

Run in yam_robodojo with the local training Python. Use a separate results directory if preserving the existing checkpoints.

    python -B mrbc_data.py
    python -B mrbc_train.py --seed 42
    python -B mrbc_train.py --seed 43
    python -B mrbc_train.py --seed 44
    python -B mrbc_paired.py
    python -B mrbc_report.py
    python -B mrbc_infer.py

The input cache lives in results/mrbc_final/cache, the split arrays in data/residual_learning and the report in results/mrbc_final/index.html. Each seed directory includes model checkpoints, normalization, loss curves, task metrics, per-episode results, inference times and validation predictions. Latency measures the residual forward pass only. mrbc_infer.Correction.predict takes batched state, previous command, frozen plan and optional embeddings, returning bounded corrected commands and normalized corrections. The loader alone does not change the simulator.

To regenerate the cache, use cache_mrbc.sh on the prepared L4 in a fresh folder alongside cache_mrbc.py, baseline_server.py and serve_pi05.py. The script assumes the existing OpenPI environment and verified dataset. It does not manage cloud power. Do not mix different checkpoints or dataset revisions in one cache folder.

