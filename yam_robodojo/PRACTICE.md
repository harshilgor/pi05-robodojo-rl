# Autonomous practice with frozen π0.5

This collector generates experience. It does not update weights. The pilot covers plug_in_charger, insert_tubes and hang_mugs. Only use training layouts. Keep held-out layouts for independent evaluations.

## Running a batch

Use a separate staging directory per checkpoint and reward version on the configured Isaac VM. Stage the practice scripts and their project dependencies alongside the policy server and required Assets and layouts directories. Run bash practice.sh there. The pilot defaults are three attempts per task, 1,250 fresh actions per attempt and 25 actions per policy call. PRACTICE_TASKS accepts space-separated names. PRACTICE_EPISODES sets the cumulative attempt target per task. PRACTICE_STEPS caps fresh actions. Stage practice_parallel.py alongside baseline_server.py and practice.sh. PRACTICE_WORKERS=2 enables two concurrent simulators on distinct tasks with a shared model and serialized inference. Default is one. Check task-specific logs and GPU memory during the first parallel run. Compare fresh actions per wall-clock hour including setup against one worker. A failed simulator can retry once on recognized reset errors. The launcher checks each requested task and episode file. Check state.json and audit the output even if the shell exits successfully.

To resume, keep report/ in place and select the unfinished tasks. Never run concurrent writers in the same directory. Every third attempt starts fresh, beginning with attempt zero. Other attempts can replay a saved approach, lift or transport prefix. The collector checks the resulting physical state before handing control back to the policy. Curriculum levels are heuristics. They do not establish successful grasping or completion.

## Reading results

Run python -B yam_robodojo/practice_audit.py results/practice1/report from the project root after copying the report locally. Retain the compressed logs, NPZ files and state manifests together. The audit builds episodes.csv and chunks.csv. Count only fresh actions. Replayed actions reconstruct the start and must stay out of the training targets.

Compare starting, peak and ending potential separately. A high peak followed by low ending progress can indicate a dropped object. Verify with images and object poses. A collector cutoff leaves the outcome incomplete. Keep the next observation for bootstrapping. Report assisted outcomes separately from full resets. The pilot varies both the starting condition and appearance, so it cannot isolate the effect of either. Evaluate later policies on matched full resets with identical seeds, layouts and action budgets using native task success.
