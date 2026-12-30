# Choosing the first RL experiment for dual YAM

## Decision

Use a single bounded residual actor on frozen final_command_torch/11000 EMA, with twin critics and delayed actor updates (TD3) as the first online experiment. Start in the existing plug_in_charger task. Retain mugs and tubes for transfer checks. Keep the same weights across tasks. This is a design recommendation based on fit, not a measured winner. No policy training or GPU use was needed for this comparison.

The first diagnostic question is whether correction of grasp retention and goal-directed carry improves actual insertion. The policy already moved the charger 17.6 cm horizontally in one rollout. In the other it stayed over 11 cm away. Small corrections can plausibly help the first case. The second may require better perception or a different base plan. Track both separately.

## Four candidates

| Method | What changes | Reuse and cost on our project | Reason to change priority |
|---|---|---|---|
| [Residual RL](https://arxiv.org/abs/1812.03201) with [TD3](https://arxiv.org/abs/1802.09477) | One shared actor adds local corrections to the frozen action plan. Twin critics train on replay. | Small head, no base gradients. Still pays for Isaac and every frozen plan. Must collect exploratory actions and transitions. | Start here for timing and small errors. If corrections saturate or the base never approaches the right target, reconsider. |
| [RL Token](https://arxiv.org/abs/2604.23073) | Learn a compact readout of the VLA, freeze that representation and learn an anchored actor-critic. | Additional token training, hidden-state access and paired features. Cached readouts can reduce update cost. Our inference RPC currently supplies actions only. | Prefer if visually different states require different corrections despite similar states and plans. Test on held-out appearances. |
| [Advantage-weighted regression](https://arxiv.org/abs/1910.00177) | Fit values and emphasize better actions. A weighted flow loss here is an adaptation of AWR, not its original likelihood objective. | Useful with diverse, successful logged trajectories. Updating the expert incurs backward passes. All 16 task outcomes were unsuccessful and traces lack per-step RGB, so they cannot directly supervise a visual learner. | Revisit once demonstrator or policy data cover both good and poor completions under a common scorer. |
| [Flow Policy Optimization](https://arxiv.org/abs/2507.21053) | Update the base flow policy using a flow-matching surrogate for policy optimization. | Can reshape entire trajectories. Requires a new training path, fresh rollouts and recomputation through the action model. The offline Gaussian PPO implementation does not evaluate this flow objective. | Test if larger plan changes are needed and the extra compute is justified. |

These choices overlap. Residual describes the action parameterization, TD3 the optimizer, RLT the representation plus a training recipe, and advantage weighting can also be applied to flow training. For a fair comparison change one component at a time.

## Prototype contracts

- residual_pilot.py defines an actor and independent critics, without a learner, target networks or simulator exploration. Its 56 inputs are measured 14-D state, previous applied command, current base command and a future target within the same frozen chunk. It initially has no direct visual input or object pose. The plan carries scene and language information indirectly. The candidate is unsuitable for perception-heavy decisions if the plan hides the required cues.
- Predict a normalized residual each control tick, scaled to ±0.015 rad per joint and ±0.04 normalized aperture per gripper, then clip to simulator limits. These are provisional simulation bounds. The previous command for the next replan must be the applied corrected target. Log the base command before clipping, the effective correction, next inputs, termination, truncation and policy version. The historical traces omit unused future targets and exploratory corrections. Never use future observed actions as look-ahead during training.
- Actor 25,614 parameters. Actor and critics 77,072 total before target copies. The CPU-only synthetic batch-one actor path measured 0.197 ms median and 0.402 ms p95 over 1,000 calls, one thread. This excludes the base VLA, IPC, simulation and learning. Archived VLA latency was 0.849 s per 25 executed actions. The small head does not remove that bottleneck.
- All 13,227 already applied baseline commands passed a zero-correction identity check with the logged states, applied targets and a placeholder look-ahead. This is an arithmetic check, not a closed-loop test. No pre-existing evaluation runner is changed.

## Reward contract

Explicitly wrap YamTaskEnv with ShapedYam(env, gamma=1.0) from yam_rewards.py. Run with the learner's per-tick discount in place of the audit value. Preserve state across steps and reset it on every new layout. Do not chain this wrapper with the old alignment reward. Never include reward telemetry in actor inputs.

    reward = native_outcome + gamma * Phi(next) - Phi(current)

Native success contributes +1, early native failure -1 and ordinary transitions 0. Infrastructure errors must be excluded. The potential is zero on true terminal states. A time limit retains the next potential and requires bootstrapping from the final observation, never the reset observation. For a nonbootstrapped finite-horizon objective, zero terminal potential at the horizon too. A cycle cannot provide net positive discounted shaping from returning to the same potential. With a non-unit discount a static state can have a small negative shaping term. Full-episode returns can be identical on failed terminals. This is a credit-assignment method, not a way to create successful examples.

| Component | Cap per object before averaging | Measurement |
|---|---:|---|
| Reach | 0.04 | Nearest hand within 25 cm of object origin |
| Lift | 0.10 | Height change 12–60 mm with the same hand nearby and partly closed |
| Carry | 0.16 | Fraction of initial horizontal goal distance closed, weighted by lift and hand proximity |
| Insert | 0.15 | Native per-object depth, containment and orientation checks for charger and tubes |

A correctly seated object retains lift and carry credit during release. The mug rack center is only a coarse destination. Handle engagement is scored by native completion. Mugs and tubes use the mean over three objects. The other seven tasks get outcome only through this opt-in wrapper. Avoid comparing raw returns between families. Object elevations may be caused by incidental contact. Verify with fingertip contact, relative motion and a scripted successful trajectory before training. Height dips can remove credit while a grasp remains stable. Avoid rewarding motion of the target fixture in a future movable scene.

## Replay findings and experimental gates

Run from yam_robodojo with Python, NumPy, PyTorch and Gymnasium installed.

    python -B yam_rewards.py ../results/skills_11000
    python -B residual_pilot.py
    python -B -m unittest test_reward_pilot test_skill_score test_yam_tasks test_align_env test_domains

[Replay summary](../results/skills_11000/reward_audit/summary.csv) covers 16 validation episodes and 13,227 steps. Six episodes have intermediate signals. At gamma 1, charger layout 0 peaked at +0.1813 versus +0.00043 for layout 1. Mug layout 1 fell from +0.0436 at step 525 to −0.0038 at step 540 as the mug fell. No real success was present. Synthetic transition tests exercise ranking and termination. No GPU reward run has been performed.

1. Check the terminal bonus, false positives, goal proximity and approach-only behavior on successful, near-miss, drop, idle and repeated-cycle clips. Verify that released insertion outranks an unseated hover and the score does not prefer knocking an object over. Use native success independently of shaped reward.
2. Install distinct training layouts and ensure storage is adequate. Previously viewed layouts are validation only. Keep training seeds 20+, validation 0–9 and untouched tests 10–19, subject to checking prior use. No evaluation logs enter the training buffer.
3. Compare frozen π0.5 against the zero residual with identical noise, command cadence and layouts. Then add bounded exploration and off-policy TD3 updates. Maintain an untouched checkpoint. Start with a small fixed budget, log simulator steps, wall time, success, object loss, insertion, timeout, clipping and correction saturation. Compare progress per GPU hour including feature preparation and data generation.
4. Only expand if independent performance improves and held-out tasks do not regress. If reward rises without better outcomes, audit the reward before changing the optimizer. If similar plan inputs hide different visual situations, compare frozen image features or RLT. If intended trajectories lie outside the residual range, compare weighted flow training and FPO.

