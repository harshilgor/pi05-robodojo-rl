"""Launch from the RoboDojo root with the same Isaac arguments as run_yam.py."""
import json
import os
import sys
import traceback
from contextlib import nullcontext
from camera_archive import CameraArchive
from datetime import datetime, timezone

import run_yam as yam  # initializes AppLauncher before simulator imports
from align_env import AlignBlocksEnv, PROMPT


def main():
    args = yam.args
    if args.task_name != "align_blocks" or args.keep_going or args.delay or args.policy == "replay":
        raise ValueError("Use align_blocks, hold or pi05, no delay and native checks enabled")
    if args.layouts < 1 or not 1 <= args.execute <= 50:
        raise ValueError("Expected positive layouts and 1-50 actions per prediction")
    instruction = args.instruction or PROMPT
    policy = yam.Pi05Client(instruction) if args.policy.startswith("pi05") else None
    sim = yam.build_env()
    if args.weight_support:
        yam.support_weight(sim, args.weight_support)
    env = AlignBlocksEnv(sim, yam, args.max_steps, instruction)
    if len(env.layouts) < args.layouts:
        raise ValueError("Insufficient installed layouts")
    folder = args.out / datetime.now(timezone.utc).strftime("align_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print("Output", folder, flush=True)
    try:
        for index, layout in enumerate(env.layouts[:args.layouts]):
            obs, info = env.reset(options={"layout": layout})
            hold = obs["state"].copy()
            total = 0.
            path = folder / f"{index}_{layout}.jsonl"
            capture = os.getenv("YAM_RECORD") == "1"
            archive = CameraArchive(path.with_suffix(".zip")) if capture else nullcontext()
            with path.open("x", encoding="utf8") as log, archive as frames:
                if frames:
                    frames.capture(obs, 0)
                print(json.dumps(dict(info, instruction=instruction, policy=args.policy, max_steps=args.max_steps, execute=args.execute,
                                      state=hold.tolist())), file=log)
                for t in range(args.max_steps):
                    action = hold
                    if policy:
                        if t % args.execute == 0:
                            raw = {"vision": {cam: {"color": obs["images"][name]}
                                              for cam, name in yam.CAMERAS.items()}}
                            chunk = policy(raw, obs["state"], seed=layout * 100000 + t)
                        action = chunk[t % args.execute]
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    if frames:
                        frames.capture(obs, info['step'])
                    print(json.dumps(dict(info, reward=reward, episode_return=total,
                                          requested_action=action.tolist(), state=obs["state"].tolist(),
                                          terminated=terminated, truncated=truncated,
                                          checkpoint=policy.checkpoint if policy else None)), file=log)
                    if terminated or truncated:
                        print("Episode", layout, info["reason"], total, flush=True)
                        break
    finally:
        env.close()
        if policy:
            policy.connection.close()


if __name__ == "__main__":
    # Match run_yam.py. Isaac Kit can hang in app.close() after headless runs.
    status = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)

