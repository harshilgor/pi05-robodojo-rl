"""Isaac-free tests for the Push T RL data-collection stack."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rl_training.robodojo_adapter import (
    MockRoboDojoBackend,
    RoboDojoAdapter,
    SimMeasurement,
    t_block_yaw_error,
)
from rl_training.rollout_logger import EpisodeOutcome, RolloutLogger
from rl_training.push_t_rewards import PushTRewardCalculator
from rl_training.push_t_env import PushTEnv, run_scripted_push_episodes
from rl_training.scenario_generator import ScenarioGenerator
from rl_training.rollout_manager import RolloutManager


class TestRolloutLogger(unittest.TestCase):
    def test_atomic_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = RolloutLogger(tmp)
            logger.start_episode(episode_id="push_T_0001", task="push_T", seed=42, checkpoint="ckpt")
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            logger.append_step(
                observation={
                    "instruction": "push T",
                    "vision": {"front": {"color": rgb}},
                    "state": {"joint_pos": [0.1, 0.2]},
                },
                action_commanded={"left_arm": [0.0] * 7},
                action_executed={"left_arm": [0.01] * 7},
                reward=1.5,
                reward_components={"xy_progress": 1.5},
                sim_state={
                    "block_xy": [0.1, 0.0],
                    "block_yaw": 0.2,
                    "target_xy": [0.0, 0.0],
                    "target_yaw": 0.0,
                    "robot_joint_pos": [0.0] * 7,
                    "xy_error": 0.1,
                    "yaw_error": 0.2,
                },
            )
            logger.finish_episode(EpisodeOutcome.SUCCESS, success=True, official_score=1.0)
            ep_dir = logger.save_episode()
            logger.close()

            self.assertTrue((ep_dir / "trajectory.h5").exists())
            self.assertTrue((ep_dir / "meta.json").exists())
            self.assertFalse((ep_dir / "trajectory.h5.tmp").exists())

            meta = RolloutLogger.load_meta(ep_dir)
            self.assertEqual(meta["episode_id"], "push_T_0001")
            self.assertEqual(meta["seed"], 42)
            self.assertTrue(meta["success"])
            self.assertEqual(meta["num_steps"], 1)
            rewards = RolloutLogger.load_rewards(ep_dir)
            self.assertEqual(rewards.shape, (1,))
            self.assertAlmostEqual(float(rewards[0]), 1.5, places=5)


class TestAdapterScripted(unittest.TestCase):
    def test_reset_observe_execute_changes_state(self):
        backend = MockRoboDojoBackend(step_lim=20)
        adapter = RoboDojoAdapter(backend)
        obs0 = adapter.reset(seed=7)
        m0 = adapter.measure()
        joints0 = m0.robot_joint_pos.copy()
        block0 = m0.block_xy.copy()

        action = {
            "delta_xy": [0.05, 0.0],
            "delta_yaw": 0.1,
            "left_arm": (joints0 + 0.2).tolist(),
        }
        adapter.execute(action)
        obs1 = adapter.observe()
        m1 = adapter.measure()

        self.assertFalse(np.allclose(block0, m1.block_xy))
        self.assertFalse(np.allclose(joints0, m1.robot_joint_pos))
        # Observation RGB fill changes with counter
        self.assertFalse(
            np.array_equal(
                obs0["vision"]["front"]["color"],
                obs1["vision"]["front"]["color"],
            )
        )


class TestPushTRewards(unittest.TestCase):
    def _meas(self, xy, yaw=0.0):
        return SimMeasurement(
            block_xy=np.asarray(xy, dtype=np.float32),
            block_yaw=float(yaw),
            target_xy=np.zeros(2, dtype=np.float32),
            target_yaw=0.0,
            robot_joint_pos=np.zeros(7, dtype=np.float32),
        )

    def test_progress_positive_toward_goal(self):
        calc = PushTRewardCalculator()
        calc.reset(self._meas([0.20, 0.0], 0.5))
        # First step establishes baseline (progress ~0)
        r0 = calc.compute(self._meas([0.20, 0.0], 0.5))
        self.assertAlmostEqual(r0.total, 0.0, places=5)
        # Move closer
        r1 = calc.compute(self._meas([0.10, 0.0], 0.25))
        self.assertGreater(r1.xy_progress, 0.0)
        self.assertGreater(r1.yaw_progress, 0.0)
        self.assertGreater(r1.total, 0.0)

    def test_progress_negative_away_from_goal(self):
        calc = PushTRewardCalculator()
        calc.reset(self._meas([0.10, 0.0], 0.2))
        calc.compute(self._meas([0.10, 0.0], 0.2))
        r = calc.compute(self._meas([0.25, 0.0], 0.8))
        self.assertLess(r.xy_progress, 0.0)
        self.assertLess(r.total, 0.0)

    def test_success_bonus_once(self):
        calc = PushTRewardCalculator()
        calc.reset(self._meas([0.0, 0.0], 0.0))
        r1 = calc.compute(self._meas([0.0, 0.0], 0.0), success=True)
        r2 = calc.compute(self._meas([0.0, 0.0], 0.0), success=True)
        self.assertAlmostEqual(r1.success_bonus, 20.0)
        self.assertAlmostEqual(r2.success_bonus, 0.0)

    def test_yaw_symmetry_pi(self):
        # Angles π apart should be equivalent under π symmetry
        err = t_block_yaw_error(0.0, np.pi, symmetry=np.pi)
        self.assertAlmostEqual(err, 0.0, places=6)


class TestPushTEnvEpisodes(unittest.TestCase):
    def test_ten_episodes_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = MockRoboDojoBackend(step_lim=40)
            adapter = RoboDojoAdapter(backend)
            logger = RolloutLogger(tmp)
            env = PushTEnv(adapter, logger=logger, checkpoint="mock")
            saved = run_scripted_push_episodes(env, num_episodes=10, toward_goal=True)
            env.close()

            self.assertEqual(len(saved), 10)
            for ep_dir in saved:
                meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
                self.assertGreaterEqual(meta["num_steps"], 1)
                self.assertIn(meta["outcome"], {"success", "failure", "timeout", "invalid"})
                rewards = RolloutLogger.load_rewards(ep_dir)
                self.assertEqual(len(rewards), meta["num_steps"])


class TestScenarioAndManager(unittest.TestCase):
    def test_held_out_seeds_blocked(self):
        gen = ScenarioGenerator(held_out_seeds=[0, 1, 2], base_seed=100)
        with self.assertRaises(ValueError):
            gen.sample(seed=1)
        sc = gen.sample(seed=100)
        self.assertEqual(sc.seed, 100)

    def test_rollout_manager_collects(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = MockRoboDojoBackend(step_lim=30)
            adapter = RoboDojoAdapter(backend)
            logger = RolloutLogger(tmp)
            env = PushTEnv(adapter, logger=logger)

            def policy(obs, info):
                del obs
                m = info["sim_state"]
                block = np.asarray(m["block_xy"])
                target = np.asarray(m["target_xy"])
                delta = target - block
                n = float(np.linalg.norm(delta)) + 1e-8
                return {
                    "delta_xy": (0.03 * delta / n).tolist(),
                    "delta_yaw": -0.1 * np.sign(m["yaw_error"] + 1e-9),
                    "left_arm": [0.0] * 7,
                }

            mgr = RolloutManager([env], scenario_generator=ScenarioGenerator(base_seed=200))
            result = mgr.collect(3, policy, seeds=[200, 201, 202])
            self.assertEqual(result.episodes_saved, 3)
            self.assertIn("valid_episodes_per_hour", result.metrics)


if __name__ == "__main__":
    unittest.main()
