"""CPU contract tests. This fixture does not model physics."""
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from align_env import AlignBlocksEnv, CUBES


class Fixture:
    CAMERAS = {"head": "topdown_left", "left": "wrist_left_left", "right": "wrist_right_left"}
    seed_manager = SimpleNamespace(seed_list=[10, 11])

    def reset(self, seed):
        self.layout = seed[0]
        self.end_flag, self.success = [False], [True]
        self.reward_manager = SimpleNamespace(check_list=[[]], query_list=[[]], func_parser=self)
        self.contact_monitor = self
        self.mode = "hold"

    def run_reward(self):
        self.reward_manager.check_list[0].append(True)
        self.reward_manager.query_list[0].append(True)

    def take_action(self, target):
        self.target = target
        self.end_flag[0] = self.mode in ("win", "lift", "bogus")
        self.success[0] = self.mode != "lift"

    def has_contacted(self, *args):
        return self.mode in ("win", "push", "away")

    def is_A_contacted_B_and_moved(self, args):
        return self.has_contacted()

    def is_lift(self, args):
        return self.mode == "lift"

    def get_obs(self):
        return {"vision": {c: {"color": np.zeros((360, 640, 4), np.uint8)} for c in self.CAMERAS}}

    def block_checks(self, sim):
        return dict(blocks_lined_up=self.mode in ("win", "away", "hand"),
                    arms_at_start=self.mode != "away")

    measured_state = staticmethod(lambda sim: np.zeros(14))
    object_positions = staticmethod(lambda sim: dict.fromkeys((*CUBES, "target"), [0., 0., 0.]))
    row_error = staticmethod(lambda pos: 0.003)
    to_action = staticmethod(lambda action: action)


class Contract(unittest.TestCase):
    def setUp(self):
        self.sim = Fixture()
        self.env = AlignBlocksEnv(self.sim, self.sim, 3)
        self.zero = np.zeros(14)

    def step(self, mode):
        self.sim.mode = mode
        return self.env.step(self.zero)[1:]

    def test_timeout_reset(self):
        obs, info = self.env.reset(seed=7)
        self.assertTrue(self.env.observation_space.contains(obs))
        for i in range(3):
            self.assertEqual(self.step("hold")[:3], (0., False, i == 2))
        with self.assertRaises(gym.error.ResetNeeded):
            self.step("hold")
        self.assertEqual(self.env.reset(seed=7)[1], info)

    def test_reward_and_home(self):
        self.env.reset(options={"layout": 11})
        self.assertEqual(self.sim.layout, 11)
        self.assertGreater(self.step("push")[0], 0)
        r, done, _, info = self.step("away")
        self.assertTrue(info["manipulation_success"] and not done)
        self.assertEqual(self.step("win")[:3], (1., True, False))

    def test_hand_and_lift(self):
        self.env.reset()
        self.assertFalse(self.step("hand")[3]["manipulation_success"])
        self.assertEqual(self.step("lift")[:3], (-1., True, False))
        self.assertEqual(self.env.reset()[1]["potential"], 0)

    def test_actions(self):
        self.env.reset()
        for bad in (np.zeros(13), np.full(14, np.nan)):
            with self.assertRaises(ValueError):
                self.env.step(bad)
        self.assertTrue(self.env.step(np.full(14, 99))[4]["clipped"])
        self.assertTrue(self.env.action_space.contains(self.sim.target))

    def test_unregistered_and_false_success(self):
        self.env.reset()
        with self.assertRaises(RuntimeError):
            self.step("bogus")
        self.sim.run_reward = lambda: None
        with self.assertRaises(RuntimeError):
            self.env.reset()

    def test_no_repeat_bonus(self):
        self.env.reset()
        self.step("push")
        self.assertEqual(self.step("push")[0], 0.)


if __name__ == "__main__":
    unittest.main()

