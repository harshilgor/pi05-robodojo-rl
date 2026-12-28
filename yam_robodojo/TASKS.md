# Dual YAM native task suite

Use run_tasks.py for a common Gymnasium interface across ten native RoboDojo scenes. Each task starts its own Isaac process. Layouts reset within that process. The original run_align_rl.py remains available for reproducing the earlier shaped alignment experiment. The new path returns 0.0 for every transition, including success, and sets info["reward_enabled"] to False. No trainer or optimizer runs.

## Task selection and boundaries

Pass the exact native name to --task_name. Numbers identify related demonstration families. Native objects and instructions may differ from the real recordings. See ../docs/yam_rl/simulator_audit.md for the detailed comparison.

| ID | Native name | Current goal and remaining gap |
|---|---|---|
|03|pack_objects_into_box|Pack four items facing left. Right-facing variation remains separate.|
|05|hang_mugs|Hang three mugs. The recorded two-mug peg assignments are absent.|
|13|cover_blocks|Use spatial order and the native color sequence. Recorded order permutations are absent.|
|17|press_by_number|Use the number cards and left-first order. Prompt-selected counts and order remain separate.|
|20|plug_in_charger|Use the native socket. No numbered outlet selector.|
|21|insert_tubes|Place three tubes. The recorded two named wells are absent.|
|28|classify_objects|Group by category. Native object pool.|
|34|play_stacking_toy|Use native pegs and pieces. Reference-piece equivalence needs review.|
|35|align_blocks|Use native tool contact, alignment, lift and return-home checks.|
|39|classify_objects_by_language|Generate the assignment from each scene's categories. Native bins and assets.|

## Run

Use the installed YAM overlay, Gymnasium and the Isaac environment described in README.md. Run from the RoboDojo root. Use the full project path for YAM.

    YAM="/path/to/Pi 0.5 fine tuning/yam_robodojo"
    python "$YAM/run_tasks.py" --task_name hang_mugs --headless --enable_cameras --layouts 2 --policy hold --max_steps 5

For the Google Cloud VM use ~/pi05-isaac/.venv/bin/python and PYTHONPATH=$HOME/sim/deps. smoke_tasks.sh accepts a list of native names using this VM layout. It writes logs and results alongside itself. Pass bash smoke_tasks.sh followed by task names from the script directory after configuring the Isaac runtime. If missing layouts must be installed, run fetch_layout_assets.py from the RoboDojo root with ~/sim/assets.txt and the native names. The manifest is the VM's size-and-path listing. It fetches layouts 0 and 1 and referenced object files only. Room, material, robot and camera assets must already be present.

Use --policy pi05_finetuned with the separate model server running for inference. The runner refreshes the instruction at each reset. Default horizons are 1.25 times the family's longest demonstration in frames rounded up at 30 Hz. --execute defaults to 25. Use YAM_RECORD=1 only when sufficient storage is available. The earlier alignment dashboard is specific to task 35. The new runner saves initial PNGs and a JSONL trace even without recording.

## API and validation

After starting Isaac, construct YamTaskEnv(sim, yam) with the live simulator and run_yam helpers. reset(seed=...) samples reproducibly from installed layouts. reset(options={"layout": 0}) selects an exact installed layout. Pass one absolute 14-value command to step, ordered six joints and normalized gripper for each arm, left first. Images use the dataset camera names. Reports include the applied targets, clipped indices, native success and termination. Call reset after either termination flag. Keep layouts 0 and 1 for evaluation. Install separate training layouts before learning.

Run python test_yam_tasks.py and python test_align_env.py in this directory for CPU contract tests. build_gallery.py takes a downloaded results directory from the nine-task stationary run. It checks six records per episode, native checks, finite states, no false successes, timeout and three nonblank camera views. Open gallery.html locally. These tests cover loading and idle control. A scripted success, deliberate near miss, reachability and policy rollout still need evaluation for each new task.

