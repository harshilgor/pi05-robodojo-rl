# Dual YAM robot for RoboDojo

Adds the two-arm I2RT YAM station used by `se3labs/real-robodojo-teleop-500` to the RoboDojo simulator, so a
π0.5 policy can be tested in simulation before and after fine-tuning.

```sh
python install.py /path/to/RoboDojo     # run again after the RoboDojo assets are downloaded
cd /path/to/RoboDojo
python /path/to/yam_robodojo/run_yam.py --policy hold --headless --enable_cameras
python /path/to/yam_robodojo/run_yam.py --policy replay --parquet FILE --episode 400 --headless --enable_cameras
```

To run π0.5, start its server in the OpenPI environment from the fine-tuning project folder. When it prints `READY`,
run the simulator with `--policy pi05_original` or `--policy pi05_finetuned`.

```sh
python yam_robodojo/serve_pi05.py --checkpoint checkpoints/pi05_robodojo_lora/real_robodojo_teleop_torch
python /path/to/yam_robodojo/run_yam.py --policy pi05_finetuned --layouts 5 --max_steps 1200 --headless --enable_cameras
```

Images and a JSON report are written to `eval_result/yam` in the RoboDojo folder.

On a plain Ubuntu server, first run `sudo apt-get install libglu1-mesa ffmpeg`. Without `libGLU`, Isaac Sim renders
nothing and the run hangs.

## Results in Isaac Sim 5.1 (2026-12-16, `align_blocks`, layout 0)

| Test | Steps | Task solved | Difference from the real robot |
| --- | --- | --- | --- |
| `hold` | 300 | No | Not applicable |
| `replay` of real episode 400 | 1,297 | No, as expected, because the objects start in other places | Joints 0.0191 rad, gripper 0.032 of full opening (mean absolute) |

`real_vs_sim.jpg` shows the real video (left) and the simulator (right) at the same steps. Rows 1 to 4 are the overhead
camera at steps 100, 200, 400 and 800. Rows 5 and 6 are the left and right wrist cameras at step 800.

π0.5 on layouts 0 to 4, 1,200 steps each: the original weights solved 0 of 5, and the weights after 500 fine-tuning
updates solved 0 of 5. See `results/finetune-500` in the project folder.

After 8,000 updates of the whole action part (2026-12-17), π0.5 solved 0 of 10 layouts. Nine attempts ended early, most
likely because a block rose more than 7 mm, which this task counts as a failure. The robot moved the tool in one layout
(18 cm) but did not line up the blocks. See `results/overnight` in the project folder.

With the corrected arm (2026-12-18): 0 of 10. See `results/diagnostics/REPORT.md`.

## What matches the real robot

| Part | Source |
| --- | --- |
| Arm, gripper, joint limits, 0.61 m arm spacing | I2RT `yam_station_linear_4310_d405` model (MIT) |
| Joint order, radians, gripper 0 closed to 1 open | Dataset. Checked against real video frames |
| Wrist cameras | I2RT mount position and the station's calibrated focal length |
| Overhead camera | Position estimated from the real videos, accurate to a few pixels on the frames checked |
| Start pose | Median first frame of the recordings |
| Action rate | 30 per second, like the recordings |
| Motor gains, torque limits, 50 N grip | I2RT's YAM settings and motor ratings |
| Arm weight support, 93% | Fitted by replaying real recordings in Isaac Sim |

`camera_check.png` shows real frames (top) and a simple preview drawn from these config files (bottom).

## Known limits

- Tested on one task so far.
- The arm follows recorded commands with the hand about 9 mm off on average (up to 33 mm on three recordings).
- `align_blocks` needs both arms back at the start. None of the 50 real recordings end that way, so use the separate
  `checks` in the JSON report as well as the official score.
- Lens distortion, the real room and the real objects are not reproduced. Real and simulated images differ.
- The table is brown wood in simulation and white in the recordings.
- RoboDojo's X5 camera stand is removed, because the YAM station does not have one.
- `align_blocks` uses a set square in simulation and a clear ruler in the recordings.
- RoboDojo's 200-action limit is too short for the real recordings, so `run_yam.py` uses 900. Scores are for
  comparing your own policies and are not official RoboDojo results.
