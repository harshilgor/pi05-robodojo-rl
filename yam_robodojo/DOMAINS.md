# Domain variation and paired evaluation

The optional domain path in run_tasks.py and YamTaskEnv keeps native instructions and checks. Training rewards stay disabled. Unset YAM_SPLIT, YAM_DOMAIN and YAM_SEED to reproduce ordinary runs. Set all three together for protected runs.

Use the simulator setup in TASKS.md. Run from the RoboDojo root with YAM set to the uploaded yam_robodojo directory. Start with hold to verify visual changes, then use pi05_finetuned with the server running for meaningful policy comparisons. Use a new OUT directory per experiment.

    OUT=eval_result/mug_validation_42
    for mode in baseline exposure mug combined; do
      YAM_SPLIT=validation YAM_DOMAIN=$mode YAM_SEED=42 python "$YAM/run_tasks.py" \
        --task_name hang_mugs --policy hold --layouts 2 --max_steps 5 \
        --out "$OUT/$mode" --headless --enable_cameras
    done
    python "$YAM/compare_domains.py" "$OUT/baseline" "$OUT/mug"

Each trial saves the realized parameters on the reset line and three initial views. Compare overhead and wrist snapshots to verify the mug bodies change without a layout, handle, rack or instruction change. Inspect USD binding effects on the GPU before collecting data. The CPU tests mock USD. Simulator rendering and physics determinism are not guaranteed by the Python seed.

## Split protocol

* validation uses IDs 0–9 including the scenes viewed during the smoke tests. Test uses 10–19 and train uses 20 onward. Use additional fresh IDs if an earlier experiment already tuned on any reserved scene. These assignments apply to simulated layout IDs only. They cannot establish isolation from pretraining or real demonstrations.
* RoboDojo enumerates files by position, so the wrapper checks filenames against IDs. Most new tasks currently have only 0 and 1. Install contiguous layouts and their assets before requesting other partitions. Do not repurpose existing validation layouts as training data. Check VM storage first.
* In Python use env.reset(options={"layout": 0, "domain": {"mode":"exposure","split":"validation","seed":42}}). The variation seed selects the episode appearance. Gym reset seed separately samples the layout when omitted. Different tasks and layouts have independent streams. Preserve checkpoint, preprocessing, prompt, layout, horizon and execution cadence between paired runs. Policy inference noise follows the runner's original layout and step seeds.
* baseline applies no visual changes. exposure changes RGB intensity after rendering on all three cameras and stays fixed within an episode. Gain deviation is 2–9% train, 10–13% validation, 14–18% test with either sign. This is a camera perturbation, not physical relighting.
* mug applies temporary USD material bindings to mug0, mug1 and mug2 only for the exact native color-independent hang_mugs instruction. Colors are red/blue/green/off-white for training, yellow/teal for validation and purple/orange for testing. combined adds exposure. Outside hang_mugs, combined equals exposure. No geometry, mass, collision, pose or language changes are synthesized. Position variation comes from native layouts.
* The comparison rejects incomplete, duplicate or unmatched logs. Run separate comparisons per one mode, split and checkpoint. Group multiple seeds by putting only matching runs under each directory. Positive drop_pp means lower success under variation. The macro average weights tasks equally. A zero gap with both success rates at zero gives no evidence of robustness. Actual grasp competence requires successful baseline trials. Hold runs verify mechanics only.

Run python -m unittest test_domains test_yam_tasks test_align_env from yam_robodojo. Do not use these evaluation splits for strict unseen-task claims. For a cross-task experiment, separately exclude complete task families from every adaptation stage and use a checkpoint untouched by those demonstrations.

