"""Unit tests for GAE, PPO/GRPO, SFT, checkpoints, Stage 8 eval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from rl_training.checkpointing import load_checkpoint, save_checkpoint
from rl_training.gae import compute_gae, normalize_advantages
from rl_training.gaussian_policy import GaussianActorCritic
from rl_training.live_factory import LiveEnvConfig, make_env
from rl_training.pi05_client import MockPi05Backend, make_policy_backend
from rl_training.ppo import GRPOTrainer, PPOConfig, PPOTrainer
from rl_training.sft_trainer import SFTConfig, SFTTrainer
from rl_training.train_manager import TrainConfig, TrainManager
from stage08_evaluation.eval_manager import EvalManager, EvalProtocol


class TestGAE(unittest.TestCase):
    def test_shapes_and_finite(self):
        t, n = 8, 2
        rewards = np.ones((t, n), dtype=np.float32)
        values = np.zeros((t, n), dtype=np.float32)
        dones = np.zeros((t, n), dtype=np.float32)
        dones[-1] = 1.0
        adv, ret = compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95)
        self.assertEqual(adv.shape, (t, n))
        self.assertTrue(np.isfinite(adv).all())
        self.assertTrue(np.isfinite(ret).all())
        norm = normalize_advantages(adv)
        self.assertAlmostEqual(float(norm.mean()), 0.0, places=5)


class TestPPO(unittest.TestCase):
    def test_ppo_update_reduces_or_runs(self):
        policy = GaussianActorCritic(obs_dim=16, act_dim=7, seed=0)
        trainer = PPOTrainer(policy, PPOConfig(update_epochs=2, minibatch_size=16))
        t, n = 8, 2
        obs = np.random.randn(t, n, 16).astype(np.float32)
        acts = np.random.randn(t, n, 7).astype(np.float32) * 0.1
        rewards = np.random.randn(t, n).astype(np.float32) * 0.1
        values = np.zeros((t, n), dtype=np.float32)
        dones = np.zeros((t, n), dtype=np.float32)
        logp = np.zeros((t, n), dtype=np.float32)
        for i in range(t):
            for j in range(n):
                logp[i, j] = policy.log_prob(obs[i, j], acts[i, j])[0]
                values[i, j] = policy.value(obs[i, j])[0]
        buf = {
            "observations": obs,
            "action_vectors": acts,
            "rewards": rewards,
            "values": values,
            "dones": dones,
            "log_probs": logp,
            "last_values": np.zeros(n, dtype=np.float32),
        }
        stats = trainer.update_from_rollout(buf)
        self.assertTrue(np.isfinite(stats.policy_loss))
        grpo = GRPOTrainer(policy, PPOConfig(update_epochs=1, minibatch_size=16))
        stats2 = grpo.update_from_rollout(buf)
        self.assertTrue(np.isfinite(stats2.policy_loss))


class TestSFTAndCkpt(unittest.TestCase):
    def test_sft_and_checkpoint_roundtrip(self):
        demos = [
            {
                "observations": [np.random.randn(16).astype(np.float32) for _ in range(32)],
                "actions": [np.random.randn(7).astype(np.float32) * 0.1 for _ in range(32)],
            }
        ]
        trainer = SFTTrainer(config=SFTConfig(epochs=2, batch_size=8))
        hist = trainer.fit(demos)
        self.assertEqual(len(hist), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.npz"
            save_checkpoint(path, policy_state=trainer.policy.state_dict(), meta={"k": 1})
            loaded = load_checkpoint(path)
            pol = GaussianActorCritic(16, 7)
            pol.load_state_dict(loaded["policy"])
            self.assertEqual(pol.obs_dim, 16)


class TestPi05AndEnv(unittest.TestCase):
    def test_mock_policy_and_env(self):
        backend = make_policy_backend("mock", seed=1)
        env = make_env(LiveEnvConfig(backend="mock", seed=3, max_episode_steps=20))
        obs, _ = env.reset(seed=3)
        pa = backend.act(obs)
        self.assertEqual(pa.action_vector.shape[0], 7)
        self.assertTrue(np.isfinite(pa.log_prob))
        obs, r, term, trunc, info = env.step(pa.action)
        self.assertTrue(np.isfinite(r))
        env.close()


class TestTrainModes(unittest.TestCase):
    def test_ppo_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                mode="ppo",
                max_env_steps=64,
                max_episodes=4,
                num_env_workers=1,
                rollout_horizon=8,
                update_epochs=2,
                minibatch_size=16,
                checkpoint_dir=str(Path(tmp) / "ckpt"),
                traj_out_dir=str(Path(tmp) / "traj"),
                train_seeds=list(range(1000, 1100)),
                held_out_seeds=list(range(10)),
                checkpoint_every_steps=1000,
            )
            out = TrainManager(cfg).train()
            self.assertIn("checkpoint", out)
            self.assertTrue((Path(out["checkpoint"]) / "policy.npz").exists())

    def test_sft_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Minimal demo npz
            demo = root / "demos.npz"
            np.savez(
                demo,
                observations=np.array(
                    [np.random.randn(16).astype(np.float32) for _ in range(20)],
                    dtype=object,
                ),
                actions=np.array(
                    [np.random.randn(7).astype(np.float32) for _ in range(20)],
                    dtype=object,
                ),
            )
            # load_demos_from_dir expects episodes key or dict keys — use json episodes
            import json

            ep = {
                "observations": [np.random.randn(16).tolist() for _ in range(24)],
                "actions": [np.random.randn(7).tolist() for _ in range(24)],
            }
            (root / "ep0.json").write_text(json.dumps(ep), encoding="utf-8")
            cfg = TrainConfig(
                mode="sft",
                demo_dataset_path=str(root),
                sft_epochs=2,
                minibatch_size=8,
                checkpoint_dir=str(root / "ckpt"),
                train_seeds=list(range(1000, 1100)),
                held_out_seeds=list(range(10)),
            )
            out = TrainManager(cfg).train()
            self.assertEqual(out["metrics"]["algorithm"], "sft")
            self.assertTrue((Path(out["checkpoint"]) / "policy.npz").exists())


class TestStage8(unittest.TestCase):
    def test_held_out_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Train tiny policy
            cfg = TrainConfig(
                mode="ppo",
                max_env_steps=32,
                max_episodes=2,
                rollout_horizon=8,
                update_epochs=1,
                checkpoint_dir=str(Path(tmp) / "ckpt"),
                traj_out_dir=str(Path(tmp) / "traj"),
                train_seeds=list(range(1000, 1100)),
                held_out_seeds=list(range(10)),
                checkpoint_every_steps=1000,
            )
            out = TrainManager(cfg).train()
            ev = EvalManager(
                Path(tmp) / "eval",
                EvalProtocol(held_out_seeds=list(range(3)), env_backend="mock"),
            )
            r = ev.evaluate_checkpoint("C", out["checkpoint"], n_episodes=3)
            self.assertEqual(r.status, "recorded")
            self.assertEqual(r.n_episodes, 3)
            self.assertIsNotNone(r.success_rate)
            table = ev.compare_experiments()
            self.assertEqual(len(table["arms"]), 5)


if __name__ == "__main__":
    unittest.main()
