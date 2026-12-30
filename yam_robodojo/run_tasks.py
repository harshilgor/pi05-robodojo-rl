"""Run from the RoboDojo root. See TASKS.md for examples."""
import json
import os
import sys
import traceback
from contextlib import nullcontext
from datetime import datetime, timezone

import run_yam as yam
from yam_domain import select
from camera_archive import CameraArchive
from yam_tasks import BY_NAME, YamTaskEnv


def main():
    trace = os.getenv("YAM_SKILLS") == "1"
    if trace:
        from skill_trace import observe
    a = yam.args
    if a.task_name not in BY_NAME or a.policy == "replay" or a.keep_going or a.delay or a.instruction:
        raise ValueError("Use a registered task, scene instructions and native checks without replay/delay")
    if a.layouts < 1 or not 1 <= a.execute <= 50:
        raise ValueError("Invalid layout count or action chunk length")
    sim = yam.build_env()
    if a.weight_support:
        yam.support_weight(sim, a.weight_support)
    explicit = any(x.split("=")[0] == "--max_steps" for x in sys.argv)
    env = YamTaskEnv(sim, yam, a.max_steps if explicit else None)
    variation = None
    layouts = env.layouts
    if any(key in os.environ for key in ("YAM_SPLIT", "YAM_DOMAIN", "YAM_SEED")):
        variation = dict(split=os.environ["YAM_SPLIT"], mode=os.environ["YAM_DOMAIN"],
                         seed=int(os.environ["YAM_SEED"]))
        layouts = select(env, variation["split"])
    if len(layouts) < a.layouts:
        raise RuntimeError(f"Only {len(layouts)} layouts available in selected split")
    folder = a.out / a.task_name / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    policy = None
    try:
        for layout in layouts[:a.layouts]:
            obs, info = env.reset(options={"layout": layout, "domain": variation})
            hold = obs["state"].copy()
            previous = hold.copy()
            labels = info["labels"]
            if trace:
                info.update(observe(sim, info["family"], labels))
            if a.policy.startswith("pi05"):
                if policy is None:
                    policy = yam.Pi05Client(obs["instruction"])
                policy.instruction = obs["instruction"]
            raw = lambda: {"vision": {c: {"color": obs["images"][key]} for c, key in yam.CAMERAS.items()}}
            yam.save_images(raw(), folder / str(layout), 0)
            path = folder / f"{layout}.jsonl"
            capture = CameraArchive(path.with_suffix(".zip")) if os.getenv("YAM_RECORD") == "1" else nullcontext()
            with path.open("x", encoding="utf8") as log, capture as frames:
                print(json.dumps(dict(info, instruction=obs["instruction"], policy=a.policy, execute=a.execute, weight_support=a.weight_support,
                                      state=hold.tolist())), file=log, flush=True)
                if frames:
                    frames.capture(obs, 0)
                for t in range(env.max_steps):
                    action = hold
                    replan = None
                    if policy:
                        if t % a.execute == 0:
                            chunk = policy(raw(), obs["state"], seed=layout * 100000 + t, previous_action=previous)
                            replan = dict(policy.metadata, previous=previous.tolist(), seed=layout*100000+t)
                        action = chunk[t % a.execute]
                    obs, _, terminated, truncated, info = env.step(action)
                    previous = yam.np.asarray(info["applied_action"], dtype=yam.np.float32)
                    if trace:
                        info.update(observe(sim, info["family"], labels))
                        info["replan"] = replan
                        if (t+1) % 150 == 0 or terminated or truncated:
                            yam.save_images(raw(), folder / str(layout), t+1)
                    if frames:
                        frames.capture(obs, t+1)
                    print(json.dumps(dict(info, state=obs["state"].tolist(), terminated=terminated,
                                          truncated=truncated, checkpoint=policy.checkpoint if policy else None)), file=log)
                    if terminated or truncated:
                        print("EPISODE", a.task_name, layout, t+1, info["reason"], flush=True)
                        break
    finally:
        env.close()
        if policy:
            policy.connection.close()


if __name__ == "__main__":
    status = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)

