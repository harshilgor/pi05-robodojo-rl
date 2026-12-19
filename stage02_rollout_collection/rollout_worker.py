"""Stage 2 — single-worker episode runner."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from rl_training.policy_adapter import PolicyRolloutAdapter
from rl_training.push_t_env import PushTEnv


class RolloutWorker:
    def __init__(self, env: PushTEnv, policy: PolicyRolloutAdapter) -> None:
        self.env = env
        self.policy = policy

    def run_episode(
        self,
        *,
        seed: int,
        episode_id: Optional[str] = None,
        max_steps: int = 600,
        deterministic: bool = True,
        environment_config: Any = None,
        scene_applier: Any = None,
    ) -> Mapping[str, Any]:
        self.policy.reset()
        obs, info = self.env.reset(
            seed=seed,
            episode_id=episode_id,
            environment_config=environment_config,
            scene_applier=scene_applier,
        )
        total_reward = 0.0
        steps = 0
        terminated = truncated = False
        while steps < max_steps:
            if hasattr(self.policy.backend, "set_context"):
                self.policy.backend.set_context(info)
            action, _ = self.policy.act(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            steps += 1
            if terminated or truncated:
                break
        outcome = info.get("outcome")
        return {
            "seed": seed,
            "steps": steps,
            "total_reward": total_reward,
            "success": bool(getattr(outcome, "success", False)),
            "invalid": bool(getattr(outcome, "invalid", False)),
            "saved_path": str(self.env.last_saved_path) if self.env.last_saved_path else None,
            "environment_config": info.get("environment_config"),
            "apply_report": info.get("apply_report"),
        }
