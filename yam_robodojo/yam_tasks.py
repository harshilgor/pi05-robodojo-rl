"""Native RoboDojo tasks on dual YAM. No training objective is selected."""
from dataclasses import dataclass
from math import ceil

import gymnasium as gym
import numpy as np

from align_env import YamInterface
import yam_domain as domain


@dataclass(frozen=True)
class Task:
    family: str
    name: str
    longest_demo: int
    labels: str
    queries: bool = False

    @property
    def horizon(self):
        return ceil(self.longest_demo * 1.25)


BASKETS = "basket0 basket1 basket2 cat0* cat1* cat2*"
TASKS = (
    Task("03", "pack_objects_into_box", 2448, "car electric_toothbrush hammer shoe box"),
    Task("05", "hang_mugs", 2804, "mug0 mug1 mug2 cup_holder"),
    Task("13", "cover_blocks", 2196, "red green blue cup0 cup1 cup2", True),
    Task("17", "press_by_number", 901, "num0 num1 button0 button1 button2", True),
    Task("20", "plug_in_charger", 2105, "charger socket"),
    Task("21", "insert_tubes", 2116, "tube0 tube1 tube2 slot"),
    Task("28", "classify_objects", 2803, BASKETS),
    Task("34", "play_stacking_toy", 3352, "stack_base " + " ".join(f"block{i}" for i in range(10))),
    Task("35", "align_blocks", 2043, "target cube0 cube1 cube2", True),
    Task("39", "classify_objects_by_language", 3784, BASKETS),
)
BY_NAME = {task.name: task for task in TASKS}


class YamTaskEnv(YamInterface):
    """One native scene per Isaac process. Switching layouts needs only reset."""

    def __init__(self, sim, yam, max_steps=None):
        self._undo = None
        self.domain = None
        self.task = BY_NAME[sim.task_name]
        super().__init__(sim, yam, self.task.horizon if max_steps is None else max_steps, "")

    def _observe(self):
        obs = super()._observe()
        return domain.expose(obs, self.domain) if self.domain else obs

    def _scene(self):
        parser = self.sim.reward_manager.func_parser
        labels = sorted(parser.get_label_by_prefix("")[0])
        for pattern in self.task.labels.split():
            found = (any(x.startswith(pattern[:-1]) for x in labels)
                     if pattern.endswith("*") else pattern in labels)
            if not found:
                raise RuntimeError(f"{self.task.name} missing {pattern}, found {labels}")
        prompts = self.sim.gen_instruction(0)
        if not prompts or not isinstance(prompts[0], str) or not prompts[0].strip():
            raise RuntimeError("Scene has no usable instruction")
        self.instruction = prompts[0].strip()
        return labels

    def _info(self, reason):
        return dict(family=self.task.family, task=self.task.name, layout=self.layout,
                    step=self.steps, reason=reason, success=reason == "success",
                    reward_enabled=False)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        options = dict(options or {})
        variation = options.pop("domain", None)
        allowed = self.layouts
        if variation is not None:
            allowed = domain.select(self, variation["split"])
            if not allowed:
                raise ValueError("No installed layouts for this split")
        if set(options) - {"layout"}:
            raise ValueError("Only layout is configurable. Instructions are scene-derived.")
        self.layout = int(options["layout"] if "layout" in options else self.np_random.choice(allowed))
        if self.layout not in allowed:
            raise ValueError(f"Unknown layout {self.layout}")
        sim = self.sim
        sim.reset(seed=[self.layout])
        if sim.end_flag[0]:
            raise RuntimeError("Simulator rejected the initial scene")
        labels = self._scene()
        if variation is not None:
            self.domain = domain.plan(self.task.name, self.layout, variation["split"],
                                      variation["mode"], variation["seed"], self.instruction)
            if variation.get('explore'):
                if variation['split']!='train': raise ValueError('Exploration requires training split')
                self.domain=domain.exploration_plan(self.task.name,self.layout,variation['seed'],self.instruction)
            if self.domain["colors"]:
                self._undo = domain.paint(sim, self.domain["colors"])
        sim.run_reward()  # RoboDojo registers its end conditions here.
        rm = sim.reward_manager
        if not rm.check_list[0] or (self.task.queries and not rm.query_list[0]):
            raise RuntimeError(f"Incomplete completion rules for {self.task.name}")
        if self.task.family == "35" and sim.contact_monitor is None:
            raise RuntimeError("Alignment requires contact monitoring")
        sim.step_lim = self.max_steps
        self.steps = 0
        obs = self._observe()
        self.active = True
        return obs, dict(self._info("reset"), labels=labels, domain=self.domain, max_steps=self.max_steps,
                         checks=len(rm.check_list[0]), queries=len(rm.query_list[0]))

    def step(self, action):
        if not self.active:
            raise gym.error.ResetNeeded("Reset before taking another action")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("Expected 14 finite absolute targets")
        applied = np.clip(action, self.action_space.low, self.action_space.high)
        self.active = False
        self.sim.take_action(self.yam.to_action(applied))
        self.steps += 1
        ended = bool(self.sim.end_flag[0])
        success = ended and bool(self.sim.success[0])
        truncated = not success and self.steps >= self.max_steps
        terminated = ended and not truncated
        reason = ("success" if success else "timeout" if truncated else
                  "native_failure" if terminated else "running")
        obs = self._observe()
        self.active = not (terminated or truncated)
        info = dict(self._info(reason), clipped_indices=np.flatnonzero(action != applied).tolist(),
                    applied_action=applied.tolist())
        return obs, 0.0, terminated, truncated, info

    def close(self):
        self.active = False
        if self._undo:
            self._undo()
            self._undo = None
        self.domain = None

