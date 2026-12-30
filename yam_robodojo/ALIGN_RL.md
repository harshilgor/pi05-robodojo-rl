# Task 35 | Dual YAM block alignment

This is a simulator-only Gymnasium wrapper. The first pilot keeps the native set square, contact rules and return-home requirement. A clear ruler would require a different collision asset and new validation. The default instruction describes the simulated tool. Use --instruction to compare the real demonstration wording. No weights are changed.

## CPU checks

Use Gymnasium 1.2.1 and NumPy. From the fine-tuning project run:

    python yam_robodojo/test_align_env.py -v

The fixture tests contracts, not physics. The Isaac environment also needs Gymnasium. Copy the yam_robodojo directory to the VM alongside the installed RoboDojo checkout. Follow README.md in this directory for overlay setup and the model server. Run from the RoboDojo root in its Isaac environment, substituting the actual project path:

    YAM="/path/to/Pi 0.5 fine tuning/yam_robodojo"
    python "$YAM/run_align_rl.py" --policy hold --layouts 2 --max_steps 30 --headless --enable_cameras
    python "$YAM/run_align_rl.py" --policy pi05_finetuned --layouts 2 --max_steps 2554 --execute 1 --headless --enable_cameras

Only run the second command after checking the hold logs and starting serve_pi05.py with the correct checkpoint. One inference per action is slow. Use --execute 25 to reproduce the existing runner's chunk cadence. The inherited CLI defaults to 900 actions. The suggested 2554 is a provisional cap based on the longest real demonstration plus 25%. Both runs use the first available layouts for evaluation. For training supply a separate list of non-held-out layouts and select explicitly. No automatic training split is applied.

## API

After Isaac starts, construct AlignBlocksEnv(sim, yam, max_steps=2554) with the live single-slot simulator and run_yam module. reset(seed=...) samples reproducibly from the installed list. reset(options={"layout": id}) selects a specific scene. step(action) returns observation, reward, terminated, truncated, info. Reset after either flag. No hidden auto-reset. The caller owns the simulator and closes the Isaac application.

Observations are three 360 by 640 RGB arrays, measured 14-value state and instruction. Actions are absolute targets ordered left six joints in radians, left gripper, right six joints, right gripper. The server restores relative predictions already. Values outside URDF limits or gripper range [0,1] are clipped and flagged. No velocity or physical robot safety controller is provided.

Reward is change in potential plus 1 for native success or minus 1 for failure. The potential gives up to 0.10 for historical tool contact, 0.15 for contacted cubes displaced at least 5 mm horizontally, 0.20 for row quality weighted by pushed fraction, and 0.10 for achieving the manipulation goal. It gives no approach signal before contact. A repeated unchanged state earns zero. A timeout truncates without terminal bonus. Coefficients are provisional. Check reward distributions before training.

Inspect eval_result/yam/align_*/ for JSONL per layout. Row zero records reset. Later rows include action, state, contacts, displacements as pushed flags, lift flags, line error, return-home check, reward components and termination reason. RGB frames are returned in memory, not archived in JSONL. A simulator exception invalidates the episode.

## GPU acceptance checks

- Hold should time out with no pushes or success. Check that the second reset has clean contacts and zero progress. Inspect any clipping.
- Repeat a layout and compare starting poses and camera views. Verify the tool is reachable by YAM.
- Test an actual lift, a hand-only alignment and a scripted tool push followed by returning home. Require failure, no success and success respectively.
- Report manipulation completion separately from full success. Inspect native failures and any disagreements before collecting training data.


## L4 hold test, 2026-12-20

The two 30-action Isaac Sim runs in results/align_20261220_061001_049555 each produced a reset record and 30 step records. Both timed out with zero reward, no clipping, no tool contact, no pushes and no lifts. Initial row errors were 24.06 and 30.41 mm. This validates the idle baseline only. The standalone launcher was subsequently changed to exit like run_yam.py because Kit stalled on shutdown after the files closed. Retest process exit on the next GPU run.

## Record and render an episode

Set YAM_RECORD=1 on the simulator command to capture a ZIP beside each JSONL file. Each JPEG stacks three unmodified views vertically before JPEG compression. Frame zero is the reset. Frame n shows the observation after command n. The renderer reads recorded data offline and leaves policy inference untouched. Budget about 210 KB per frame for this scene.

    YAM_RECORD=1 python "$YAM/run_align_rl.py" --policy pi05_finetuned --layouts 1 --max_steps 1200 --execute 25 --headless --enable_cameras

Use the server config corresponding to the training run. The relative-action checkpoint 2500 requires pi05.torch.trainable set to lora and relative_joint_actions enabled. Verify READY before launching. Copy the ZIP and JSONL together. From the local project root use Python with Pillow, NumPy and FFmpeg with libx264 on PATH.

    python yam_robodojo/render_episode.py results/align_20261220_063237_043559/0_0.jsonl

Video playback uses the configured 30 Hz control rate. Contact markers persist after first contact. Row error is the maximum perpendicular distance to a fitted line. The 8 mm guide is only one condition, since orientation is also scored. Target clipped means at least one requested value crossed a joint or gripper limit. A lift event indicates a height change above threshold, not proof that the robot grasped the cube.
