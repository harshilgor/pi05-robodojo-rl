"""Run directly with Python, no simulator or model required."""
import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from test_align_env import Fixture
from yam_tasks import TASKS, YamTaskEnv


class Scene(Fixture):
    def __init__(self, task):
        self.task_name = task.name
        self.labels = task.labels.replace("*", "_item").split()

    def get_label_by_prefix(self, prefix):
        return [[x for x in self.labels if x.startswith(prefix)]]

    def gen_instruction(self, idx):
        return [f"Layout {self.layout} for {self.task_name}"]


class Suite(unittest.TestCase):
    def test_all_tasks(self):
        self.assertEqual(len({t.name for t in TASKS}), 10)
        for task in TASKS:
            with self.subTest(task=task.name):
                sim = Scene(task)
                env = YamTaskEnv(sim, sim, 2)
                check_env(env, skip_render_check=True)
                a, _ = env.reset(options={"layout": 10})
                b, info = env.reset(options={"layout": 11})
                self.assertNotEqual(a["instruction"], b["instruction"])
                self.assertEqual(info["family"], task.family)
                self.assertEqual(env.step(b["state"])[1:4], (0., False, False))
                self.assertEqual(env.step(b["state"])[1:4], (0., False, True))
                with self.assertRaises(gym.error.ResetNeeded):
                    env.step(b["state"])
                for mode in ["win", "lift"]:
                    env.reset()
                    sim.mode = mode
                    _, reward, term, trunc, status = env.step(b["state"])
                    self.assertEqual((reward, term, trunc), (0., True, False))
                    self.assertEqual(status["success"], mode == "win")
                sim.labels.pop()
                with self.assertRaises(RuntimeError):
                    env.reset()

    def test_missing_rules_or_goal(self):
        sim = Scene(TASKS[3])
        env = YamTaskEnv(sim, sim)
        sim.run_reward = lambda: sim.reward_manager.check_list[0].append(1)
        with self.assertRaisesRegex(RuntimeError, "completion"):
            env.reset()
        sim.gen_instruction = lambda _: [""]
        with self.assertRaisesRegex(RuntimeError, "instruction"):
            env.reset()

    def test_validation(self):
        sim = Scene(TASKS[-1])
        env = YamTaskEnv(sim, sim)
        for options in ({"instruction": "override"}, {"layout": -1}):
            with self.assertRaises(ValueError):
                env.reset(options=options)
        env.reset()
        for invalid in (np.zeros(15), np.full(14, np.inf)):
            with self.assertRaises(ValueError):
                env.step(invalid)
        *_, info = env.step(np.full(14, 100.))
        self.assertEqual(info["clipped_indices"], list(range(14)))


if __name__ == "__main__":
    unittest.main()

