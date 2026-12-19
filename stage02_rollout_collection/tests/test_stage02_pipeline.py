"""Stage 2 apply + collection pipeline + job tests (no Isaac)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from stage01_environment_generation.environment_config import DifficultyLevel
from stage01_environment_generation.environment_generator import EnvironmentGenerator
from stage02_rollout_collection.collection_job import CollectionJob, plan_seeds
from stage02_rollout_collection.collection_pipeline import CollectionPipeline
from stage02_rollout_collection.scene_applier import (
    MockSceneBackend,
    RoboDojoSceneBackend,
    SceneApplier,
    SoftSkip,
)
from rl_training.robodojo_adapter import MockRoboDojoBackend, RoboDojoAdapter
from rl_training.push_t_env import PushTEnv


class FakeLayoutManager:
    def __init__(self) -> None:
        self.poses: dict[str, np.ndarray] = {}
        self.friction: dict[str, float] = {}
        self.mass: dict[str, float] = {}

    def get_object_pose(self, label: str, env_idx: int = 0):
        del env_idx
        return self.poses[label]

    def set_object_pose(self, label: str, pose, env_idx: int = 0):
        del env_idx
        self.poses[label] = np.asarray(pose, dtype=np.float32)

    def set_object_friction(self, label: str, value: float, env_idx: int = 0):
        del env_idx
        self.friction[label] = float(value)

    def set_object_mass(self, label: str, value: float, env_idx: int = 0):
        del env_idx
        self.mass[label] = float(value)


class FakeRobotManager:
    def __init__(self) -> None:
        self._joints = np.zeros(7, dtype=np.float32)
        self.robot_list = [SimpleNamespace(arm_name="left_arm")]

    def process_name(self, name: str) -> str:
        return name

    def get_joint_position(self, name: str, env_idx: int = 0):
        del name, env_idx
        return self._joints.copy()

    def set_joint_position(self, name: str, joints, env_idx: int = 0):
        del name, env_idx
        self._joints = np.asarray(joints, dtype=np.float32).copy()


class FakeEvalEnv:
    def __init__(self) -> None:
        self.scene_manager = SimpleNamespace(layout_manager=FakeLayoutManager())
        self.robot_manager = FakeRobotManager()
        self.instruction = ""

    def set_instruction(self, text: str, env_idx: int = 0):
        del env_idx
        self.instruction = text

    def set_light_intensity(self, value: float, env_idx: int = 0):
        del env_idx
        self.light = float(value)

    def set_camera_noise_std(self, value: float, env_idx: int = 0):
        del env_idx
        self.cam_noise = float(value)


class TestSceneApplier(unittest.TestCase):
    def test_apply_sets_mock_poses(self):
        gen = EnvironmentGenerator()
        cfg = gen.sample(DifficultyLevel.MEDIUM, seed=10042)
        sim = MockRoboDojoBackend()
        sim.reset(seed=cfg.seed, options={"skip_random_layout": True})
        backend = MockSceneBackend(sim=sim)
        report = SceneApplier(backend).apply(cfg)
        self.assertTrue(report.ok)
        self.assertIn("t_pose", report.applied)
        np.testing.assert_allclose(sim._block_xy, cfg.object_xy, atol=1e-5)
        np.testing.assert_allclose(sim._target_xy, cfg.target_xy, atol=1e-5)
        self.assertAlmostEqual(sim._block_yaw, cfg.object_yaw, places=5)
        self.assertEqual(sim._instruction, cfg.instruction)
        self.assertAlmostEqual(sim._block_friction, cfg.block_friction, places=5)

    def test_robodojo_backend_duck_types_layout_and_joints(self):
        gen = EnvironmentGenerator()
        cfg = gen.sample(DifficultyLevel.HARD, seed=10050)
        env = FakeEvalEnv()
        backend = RoboDojoSceneBackend(env)
        report = SceneApplier(backend).apply(cfg)
        self.assertTrue(report.ok, msg=report.notes)
        self.assertIn("t_pose", report.applied)
        self.assertIn("robot_joint_delta", report.applied)
        pose = env.scene_manager.layout_manager.poses["t"]
        np.testing.assert_allclose(pose[:2], cfg.object_xy, atol=1e-5)
        self.assertAlmostEqual(float(pose[5]), cfg.object_yaw, places=5)
        self.assertEqual(env.instruction, cfg.instruction)
        self.assertAlmostEqual(
            env.scene_manager.layout_manager.friction["t"], cfg.block_friction, places=5
        )

    def test_optional_soft_skip_when_hooks_missing(self):
        env = SimpleNamespace(
            scene_manager=SimpleNamespace(layout_manager=FakeLayoutManager()),
            robot_manager=FakeRobotManager(),
        )
        # No light hooks → SoftSkip. Camera falls back to setattr on the env.
        backend = RoboDojoSceneBackend(env, strict=False)
        gen = EnvironmentGenerator()
        cfg = gen.sample(DifficultyLevel.MEDIUM, seed=10042)
        report = SceneApplier(backend, strict_optional=False).apply(cfg)
        self.assertTrue(report.ok, msg=report.notes)
        self.assertIn("light_intensity", report.skipped)
        self.assertIn("camera_noise_std", report.applied)
        self.assertAlmostEqual(getattr(env, "_camera_noise_std"), cfg.camera_noise_std)


class TestCollectionPipeline(unittest.TestCase):
    def test_run_one_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = CollectionPipeline(
                traj_out=root / "rollouts",
                scenes_out=root / "scenes",
                difficulty=DifficultyLevel.MEDIUM,
            )
            result = pipe.run_episode(seed=10042, max_steps=15)
            self.assertTrue(result.ok, msg=result.error)
            self.assertEqual(result.config.seed, 10042)
            self.assertTrue(Path(result.config_path).exists())
            self.assertGreaterEqual(result.rollout["steps"], 1)
            self.assertTrue(result.apply_report.get("ok"))

    def test_push_t_env_reset_with_config(self):
        gen = EnvironmentGenerator()
        cfg = gen.sample(DifficultyLevel.HARD, seed=10050)
        sim = MockRoboDojoBackend(step_lim=20)
        env = PushTEnv(RoboDojoAdapter(sim))
        applier = SceneApplier(MockSceneBackend(sim=sim))
        obs, info = env.reset(environment_config=cfg, scene_applier=applier)
        self.assertIn("environment_config", info)
        np.testing.assert_allclose(
            info["sim_state"]["block_xy"], cfg.object_xy, atol=1e-4
        )
        self.assertEqual(obs["instruction"], cfg.instruction)
        env.close()


class TestCollectionJob(unittest.TestCase):
    def test_plan_seeds_skips_held_out(self):
        seeds = plan_seeds(5, start_seed=0)
        self.assertEqual(seeds[0], 10)
        self.assertEqual(len(seeds), 5)

    def test_job_runs_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = CollectionPipeline(
                traj_out=root / "rollouts",
                scenes_out=root / "scenes",
                difficulty=DifficultyLevel.EASY,
            )
            job = CollectionJob(pipe, job_dir=root / "job", max_steps=12)
            result = job.run(3, start_seed=10_000, resume=False)
            self.assertEqual(result.episodes_ok, 3)
            self.assertEqual(result.episodes_failed, 0)
            self.assertTrue(result.manifest_path.is_file())
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["pending"], [])
            self.assertEqual(len(manifest["done"]), 3)
            self.assertTrue(result.filter_manifest_path.is_file())

    def test_job_resume_skips_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = CollectionPipeline(
                traj_out=root / "rollouts",
                scenes_out=root / "scenes",
                difficulty=DifficultyLevel.EASY,
            )
            job = CollectionJob(pipe, job_dir=root / "job", max_steps=10)
            first = job.run(2, start_seed=10_000, resume=False)
            self.assertEqual(first.episodes_ok, 2)
            # Second call with resume should not duplicate work if pending empty.
            second = job.run(2, start_seed=10_000, resume=True)
            self.assertEqual(len(second.manifest.pending), 0)
            self.assertGreaterEqual(len(second.manifest.done), 2)


if __name__ == "__main__":
    unittest.main()
