"""End-to-end offline pipeline tests (no Isaac / no GPU)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rl_training.demonstration_dataset import DemonstrationDataset
from rl_training.lerobot_export import ExportConfig, export_to_lerobot
from rl_training.policy_adapter import MockPi05Policy, PolicyRolloutAdapter
from rl_training.push_t_env import PushTEnv
from rl_training.robodojo_adapter import MockRoboDojoBackend, RoboDojoAdapter
from rl_training.rollout_logger import RolloutLogger
from rl_training.rollout_manager import RolloutManager
from rl_training.scenario_generator import ScenarioGenerator
from rl_training.train_manager import TrainConfig, TrainManager
from rl_training.trajectory_filter import FilterRules, TrajectoryFilter
from stage08_evaluation.eval_manager import EvalManager


class TestOfflinePipeline(unittest.TestCase):
    def test_collect_filter_export_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traj = root / "rollouts"
            lerobot = root / "lerobot"
            ckpt = root / "ckpts"

            backend = MockRoboDojoBackend(step_lim=40)
            env = PushTEnv(
                RoboDojoAdapter(backend),
                logger=RolloutLogger(traj),
                checkpoint="mock",
            )
            policy = PolicyRolloutAdapter(MockPi05Policy(seed=1))

            def policy_fn(obs, info):
                policy.backend.set_context(info)
                action, _ = policy.act(obs, deterministic=True)
                return action

            mgr = RolloutManager(
                [env],
                scenario_generator=ScenarioGenerator(base_seed=10000, held_out_seeds=list(range(10))),
            )
            result = mgr.collect(8, policy_fn, seeds=list(range(10000, 10008)))
            env.close()
            self.assertEqual(result.episodes_saved, 8)

            decisions = TrajectoryFilter(
                FilterRules(success_only=False, exclude_seeds=list(range(10)))
            ).filter_dir(traj)
            accepted = [d for d in decisions if d.accepted]
            self.assertGreaterEqual(len(accepted), 1)

            stats = export_to_lerobot(
                traj,
                lerobot,
                ExportConfig(success_only=False, exclude_seeds=list(range(10))),
            )
            self.assertGreater(stats.n_frames, 0)
            self.assertTrue((lerobot / "meta" / "stats.json").exists())
            stats_j = json.loads((lerobot / "meta" / "stats.json").read_text(encoding="utf-8"))
            self.assertIn("q01", stats_j["action"])
            self.assertIn("q99", stats_j["observation.state"])

            demo = DemonstrationDataset.from_rollout_dir(
                traj, held_out_seeds=list(range(10)), success_only=False
            )
            self.assertGreater(len(demo), 0)
            batch = next(demo.iter_batches(4))
            self.assertEqual(batch["observation.state"].shape[0], min(4, len(demo)))

            cfg = TrainConfig(
                mode="dry_run",
                max_env_steps=48,
                max_episodes=3,
                num_env_workers=1,
                checkpoint_dir=str(ckpt),
                traj_out_dir=str(root / "train_rollouts"),
                held_out_seeds=list(range(10)),
                train_seeds=list(range(10000, 10100)),
                checkpoint_every_steps=1000,
            )
            out = TrainManager(cfg).train()
            self.assertIn("checkpoint", out)
            self.assertTrue(Path(out["checkpoint"]).exists())

            # SFT readiness against exported dataset
            cfg2 = TrainConfig(
                mode="sft_export_ready",
                demo_dataset_path=str(lerobot),
                checkpoint_dir=str(ckpt / "sft"),
                held_out_seeds=list(range(10)),
                train_seeds=list(range(10000, 10100)),
            )
            ready = TrainManager(cfg2).train()
            self.assertTrue(ready["ready"])

            ev = EvalManager(root / "eval")
            ev.register_arm("A", checkpoint="base", train_env_steps=0)
            ev.evaluate_checkpoint_placeholder("B", "sft_ckpt", n_episodes=10)
            table = ev.compare_experiments()
            self.assertEqual(len(table["arms"]), 5)


if __name__ == "__main__":
    unittest.main()
