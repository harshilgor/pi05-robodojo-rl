"""Opt-in native outcome plus progress diagnostics. Pure offline replay and Gym wrapper."""
import csv
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

from skill_trace import observe

# Goal origins are coarse transport targets only, never success detectors.
TARGETS = {"03": (("car","electric_toothbrush","hammer","shoe"),"box"),
           "34": (tuple(f"block{i}" for i in range(10)), "stack_base"),
           "28": ((),None), "39": ((),None), "05": (("mug0", "mug1", "mug2"), "cup_holder"),
           "20": (("charger",), "socket"),
           "21": (("tube0", "tube1", "tube2"), "slot")}
COMPONENTS = ("reach", "lift", "carry", "insert", "stage", "push")


def xyz(frame, label):
    pos = np.asarray(frame["objects"][label][:3], dtype=float)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError(f"Invalid object position for {label}")
    return pos


def potential(frame, start):
    # Static snapshot: identical physical states have identical potential.
    terms = dict.fromkeys(COMPONENTS, 0.0)
    family = frame["family"]
    if family in ("13","17"):
        if "remaining" in start:
            total, left = start["remaining"], frame["remaining"]
            if not 0 <= left <= total or total <= 0:
                raise ValueError("Invalid native stage count")
            terms["stage"] = .4*(1-left/total)
        return terms
    if family == "35":
        events = frame["events"]
        pushes = set(events["pushed"]) & {"cube0","cube1","cube2"}
        if not events["lifted"]:
            terms["push"] = .08*len(pushes) + .16*int(len(pushes)==3 and events["aligned"])
        return terms
    if frame["family"] not in TARGETS:
        return terms
    hands = np.asarray(frame["hands"], dtype=float)
    grip = np.asarray(frame["state"], dtype=float)[[6, 13]]
    if hands.shape != (2, 3) or not np.isfinite(hands).all() or not np.isfinite(grip).all():
        raise ValueError("Invalid hand telemetry")
    labels, goal = TARGETS[frame["family"]]
    if family in ("28","39"):
        labels = sorted(k for k in start["objects"] if k.startswith(("cat0","cat1","cat2")))
        if not labels:
            raise ValueError("Missing sorting objects")
    for k in labels:
        p, p0 = xyz(frame, k), xyz(start, k)
        d = np.linalg.norm(hands - p, axis=1)
        # One hand must satisfy both proximity and closure. Closing in empty space earns no lift credit.
        reach = np.clip(1 - d.min()/.25, 0, 1)
        coupling = np.max(np.clip((.10-d)/.05, 0, 1) * np.clip((.85-grip)/.25, 0, 1))
        height = np.clip((p[2]-p0[2]-.012)/.048, 0, 1)
        # No fixed basket assignment in free sorting. Avoid credit for arbitrary destinations.
        toward = 0.
        if family != "28":
            dest = "basket"+k[3] if family=="39" else goal
            original = xyz(start,dest)[:2]
            d0 = np.linalg.norm(p0[:2]-original)
            distance = np.linalg.norm(p[:2]-original)
            toward = np.clip((d0-distance)/max(.10,d0), 0, 1)
        inserted = frame["family"] in ("20","21") and k in frame["events"]["inserted"]
        # Geometric insertion retains progress after the hand releases.
        terms["reach"] += .04 * float(reach)
        terms["lift"] += .10 * float(max(coupling*height, inserted))
        terms["carry"] += .16 * float(max(coupling*height*toward, inserted))
        terms["insert"] += .15 * float(inserted)
    return {key:v/len(labels) for key,v in terms.items()}


class Progress:
    def __init__(self, initial, gamma=1.0):
        if initial["step"] != 0 or not 0 < gamma <= 1:
            raise ValueError("Expected reset and a valid per-tick discount")
        self.start = initial
        self.gamma = gamma
        self.prev = potential(initial, initial)
        self.t = 0
        self.done = False

    def step(self, frame):
        if self.done or frame["step"] != self.t+1 or any(
                self.start[k] != frame[k] for k in ("family","layout")):
            raise ValueError("Reset or transition mismatch")
        terminal, timeout = frame["terminated"], frame["truncated"]
        if (terminal and timeout) or (frame["success"] and not terminal):
            raise ValueError("Inconsistent termination")
        current = potential(frame, self.start)
        # True terminals are absorbing. At a time limit keep the next potential for bootstrapping.
        delta = {k:(0.0 if terminal else self.gamma*current[k])-self.prev[k] for k in COMPONENTS}
        outcome = 1.0 if frame["success"] else -1.0 if terminal else 0.0
        self.prev, self.t, self.done = current, frame["step"], terminal or timeout
        return dict(reward=outcome + sum(delta.values()), outcome=outcome,
                    progress=delta, potential=current)


class ShapedYam(gym.Wrapper):
    """Wrap YamTaskEnv explicitly. Raw simulator poses remain internal to reward calculation."""
    def __init__(self, env, gamma=1.0):
        super().__init__(env)
        self.gamma = gamma

    def _snapshot(self, obs, info):
        frame = dict(info, state=obs["state"].copy())
        if info["family"] in ("13","17"):
            frame["remaining"] = len(self.env.sim.reward_manager.check_list[0])
        if info["family"] in TARGETS or info["family"]=="35":
            frame.update(observe(self.env.sim, info["family"], self.labels))
        return frame

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.labels = info["labels"]
        self.scorer = Progress(self._snapshot(obs, info), self.gamma)
        return obs, dict(info, reward_enabled=True)

    def step(self, action):
        obs, _, terminal, timeout, info = self.env.step(action)
        result = self.scorer.step(dict(self._snapshot(obs, info), terminated=terminal, truncated=timeout))
        return obs, result["reward"], terminal, timeout, dict(info, reward_enabled=True, reward_detail=result)


def audit(root, out=None):
    out = out or root / "reward_audit"
    out.mkdir(exist_ok=True)
    summary = []
    for file in sorted((root/"results").glob("*/*/*.jsonl")):
        rows = list(map(json.loads,file.read_text().splitlines()))
        start = rows[0]
        key = f"{start['family']}_{start['layout']}"
        scorer = Progress(start)
        records = []
        total = 0.
        for frame in rows[1:]:
            result = scorer.step(frame)
            total += result["reward"]
            phi = result["potential"]
            records.append(dict(step=frame["step"],reward=result["reward"], outcome=result["outcome"],
                                cumulative=total, **phi))
        if not scorer.done:
            raise ValueError(f"Incomplete episode {key}")
        expected = records[-1]["outcome"] + (0 if rows[-1]["terminated"] else sum(scorer.prev.values()))
        assert abs(total + sum(potential(start,start).values()) - expected) < 1e-7
        write(out/f"{key}.csv",records)
        summary.append(dict(family=start["family"],layout=start["layout"],task=start["task"],
                            mode="outcome_only" if start["family"] in ("13","17") and "remaining" not in start else "progress",
                            steps=len(records),reason=rows[-1]["reason"],native_success=rows[-1]["success"],
                            peak_delta=max(r["cumulative"] for r in records),end_delta=total,
                            **{"peak_"+k:max(r[k] for r in records) for k in COMPONENTS}))
    if not summary:
        raise ValueError("No logs")
    write(out/"summary.csv",sorted(summary,key=lambda r:(r["family"],r["layout"])))
    print(len(summary),"episodes,",sum(r["steps"] for r in summary),"transitions scored")


def write(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
