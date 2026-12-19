"""RoboDojo → RL data-collection and training plumbing.

Offline-ready: mock env/policy, GAE+PPO/GRPO, SFT, checkpoints, Stage 8 eval.
On GPU: swap env_backend/policy_backend for RoboDojo + OpenPI / RLinf.
"""

from __future__ import annotations

from rl_training.rollout_logger import EpisodeOutcome, EpisodeProvenance, RolloutLogger
from rl_training.push_t_rewards import PushTRewardCalculator, PushTRewardState
from rl_training.push_t_env import PushTEnv
from rl_training.robodojo_adapter import MockRoboDojoBackend, RoboDojoAdapter
from rl_training.policy_adapter import MockPi05Policy, PolicyRolloutAdapter
from rl_training.train_manager import TrainConfig, TrainManager
from rl_training.demonstration_dataset import DemonstrationDataset
from rl_training.lerobot_export import ExportConfig, export_to_lerobot
from rl_training.gae import compute_gae
from rl_training.ppo import PPOConfig, PPOTrainer, GRPOTrainer
from rl_training.gaussian_policy import GaussianActorCritic
from rl_training.sft_trainer import SFTConfig, SFTTrainer
from rl_training.pi05_client import MockPi05Backend, make_policy_backend
from rl_training.live_factory import LiveEnvConfig, make_env
from rl_training.checkpointing import save_checkpoint, load_checkpoint

__all__ = [
    "RolloutLogger",
    "EpisodeOutcome",
    "EpisodeProvenance",
    "PushTRewardCalculator",
    "PushTRewardState",
    "PushTEnv",
    "RoboDojoAdapter",
    "MockRoboDojoBackend",
    "MockPi05Policy",
    "PolicyRolloutAdapter",
    "TrainConfig",
    "TrainManager",
    "DemonstrationDataset",
    "ExportConfig",
    "export_to_lerobot",
    "compute_gae",
    "PPOConfig",
    "PPOTrainer",
    "GRPOTrainer",
    "GaussianActorCritic",
    "SFTConfig",
    "SFTTrainer",
    "MockPi05Backend",
    "make_policy_backend",
    "LiveEnvConfig",
    "make_env",
    "save_checkpoint",
    "load_checkpoint",
]
