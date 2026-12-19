"""Training coordinator: dry-run, local PPO/GRPO/SFT, and RLinf handoff.

Modes
-----
- ``dry_run``: MockRoboDojo + MockPi05Policy plumbing (no weight updates)
- ``ppo`` / ``grpo``: on-policy loop with GaussianActorCritic (+ optional live env)
- ``sft``: supervised fine-tune on demonstration trajectories
- ``sft_export_ready``: validate LeRobot export for π0.5
- ``rlinf``: emit GPU-pod launch notes (no local GPU assumed)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from rl_training.checkpointing import load_checkpoint, save_checkpoint
from rl_training.gaussian_policy import GaussianActorCritic
from rl_training.live_factory import LiveEnvConfig, make_vec_envs
from rl_training.pi05_client import GaussianPolicyBackend
from rl_training.policy_adapter import MockPi05Policy, PolicyRolloutAdapter
from rl_training.ppo import GRPOTrainer, PPOConfig, PPOTrainer
from rl_training.push_t_env import PushTEnv
from rl_training.rlinf_env import RLinfPushTEnv, rollout_with_policy
from rl_training.robodojo_adapter import MockRoboDojoBackend, RoboDojoAdapter
from rl_training.rollout_logger import RolloutLogger
from rl_training.sft_trainer import SFTConfig, SFTTrainer, load_demos_from_dir


@dataclass
class TrainConfig:
    experiment_name: str = "pi05_rl_push_t"
    algorithm: str = "ppo"  # ppo | grpo | sft | dry_run
    mode: str = "dry_run"  # dry_run | ppo | grpo | sft | sft_export_ready | rlinf
    max_env_steps: int = 256
    max_episodes: int = 8
    rollout_horizon: int = 16
    rollout_batch_size: int = 1
    update_epochs: int = 4
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    self_imitation_ratio: float = 0.0
    demo_dataset_path: Optional[str] = None
    train_seeds: list[int] = field(default_factory=lambda: list(range(1000, 1100)))
    held_out_seeds: list[int] = field(default_factory=lambda: list(range(0, 10)))
    checkpoint_dir: str = "checkpoints/rl_training"
    checkpoint_every_steps: int = 128
    checkpoint_selection: str = "last"  # last | best_train_success | fixed_step
    device: str = "cpu"
    num_env_workers: int = 1
    obs_dim: int = 16
    act_dim: int = 7
    hidden: int = 64
    env_backend: str = "mock"  # mock | robodojo | isaac
    policy_backend: str = "gaussian"  # gaussian | mock | openpi
    openpi_host: str = "127.0.0.1"
    openpi_port: int = 8000
    sft_epochs: int = 5
    gpu_hours_budget: Optional[float] = None
    traj_out_dir: str = "data/rollouts"
    base_checkpoint: str = ""
    resume_checkpoint: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in raw.items() if k in known and v is not None}
        return cls(**filtered)


class TrainManager:
    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.metrics: dict[str, Any] = {}
        self._step = 0
        self._episodes = 0
        self._started = time.time()
        self._best_success = -1.0
        self._policy: Optional[GaussianActorCritic] = None

    def setup(self) -> None:
        Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.traj_out_dir).mkdir(parents=True, exist_ok=True)
        if not self.config.train_seeds:
            self.config.train_seeds = list(
                range(10_000, 10_000 + max(self.config.max_episodes, 100))
            )
        overlap = set(self.config.train_seeds) & set(self.config.held_out_seeds)
        if overlap:
            raise ValueError(f"Train seeds overlap held-out eval seeds: {sorted(overlap)[:10]}")

    def train(self) -> dict[str, Any]:
        self.setup()
        mode = self.config.mode
        if mode == "dry_run":
            return self._train_dry_run()
        if mode in ("ppo", "grpo"):
            return self._train_on_policy(mode)
        if mode == "sft":
            return self._train_sft()
        if mode == "sft_export_ready":
            return self._check_sft_ready()
        if mode == "rlinf":
            return self._rlinf_instructions()
        raise ValueError(f"Unknown mode: {mode}")

    def save_checkpoint(self, path: Optional[str | Path] = None, **extra) -> Path:
        ckpt_dir = Path(path) if path else Path(self.config.checkpoint_dir) / f"step_{self._step:07d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment_name": self.config.experiment_name,
            "algorithm": self.config.algorithm,
            "mode": self.config.mode,
            "step": self._step,
            "episodes": self._episodes,
            "checkpoint_selection": self.config.checkpoint_selection,
            "base_checkpoint": self.config.base_checkpoint,
            "train_seeds_head": self.config.train_seeds[:20],
            "held_out_seeds": self.config.held_out_seeds,
            "metrics": self.metrics,
            "created_at": time.time(),
            **extra,
        }
        (ckpt_dir / "train_state.json").write_text(
            json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
        (ckpt_dir / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2) + "\n", encoding="utf-8"
        )
        if self._policy is not None:
            save_checkpoint(
                ckpt_dir / "policy.npz",
                policy_state=self._policy.state_dict(),
                trainer_state={"step": self._step, "episodes": self._episodes},
                meta={"experiment": self.config.experiment_name, "mode": self.config.mode},
            )
        return ckpt_dir

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        path = Path(path)
        state = json.loads((path / "train_state.json").read_text(encoding="utf-8"))
        self._step = int(state.get("step", 0))
        self._episodes = int(state.get("episodes", 0))
        self.metrics = dict(state.get("metrics") or {})
        weights = path / "policy.npz"
        if weights.exists():
            data = load_checkpoint(weights)
            policy_state = data.get("policy", data)
            if self._policy is None:
                self._policy = GaussianActorCritic(
                    obs_dim=int(policy_state.get("obs_dim", self.config.obs_dim)),
                    act_dim=int(policy_state.get("act_dim", self.config.act_dim)),
                    hidden=int(policy_state.get("hidden", self.config.hidden)),
                )
            self._policy.load_state_dict(policy_state)
        return state

    # ---------------------------------------------------------------- modes

    def _train_dry_run(self) -> dict[str, Any]:
        """Fake PPO loop on MockRoboDojo — validates plumbing without GPU."""
        cfg = self.config
        envs = []
        for i in range(cfg.num_env_workers):
            backend = MockRoboDojoBackend(step_lim=40)
            adapter = RoboDojoAdapter(backend)
            logger = RolloutLogger(Path(cfg.traj_out_dir) / f"worker_{i}")
            envs.append(
                PushTEnv(
                    adapter,
                    logger=logger,
                    checkpoint=cfg.base_checkpoint or "mock",
                )
            )
        vec = RLinfPushTEnv(envs)
        policy = PolicyRolloutAdapter(MockPi05Policy(seed=0))

        returns = []
        while self._step < cfg.max_env_steps and self._episodes < cfg.max_episodes:
            seeds = cfg.train_seeds[self._episodes : self._episodes + cfg.num_env_workers]
            if len(seeds) < cfg.num_env_workers:
                seeds = list(seeds) + cfg.train_seeds[: cfg.num_env_workers - len(seeds)]
            buf = rollout_with_policy(
                vec,
                policy,
                num_steps=min(16, cfg.max_env_steps - self._step),
                seeds=seeds,
            )
            rewards = buf["rewards"]
            adv = rewards - rewards.mean()
            fake_loss = float(np.mean(adv**2) * cfg.clip_range)
            ep_return = float(rewards.sum(axis=0).mean())
            returns.append(ep_return)
            self._step += int(rewards.shape[0] * rewards.shape[1])
            self._episodes += cfg.num_env_workers
            self.metrics = {
                "fake_pg_loss": fake_loss,
                "mean_return": float(np.mean(returns)),
                "env_steps": self._step,
                "episodes": self._episodes,
                "elapsed_s": time.time() - self._started,
                "device": cfg.device,
            }
            if self._step % cfg.checkpoint_every_steps < cfg.num_env_workers * 16:
                self.save_checkpoint()

        vec.close()
        ckpt = self.save_checkpoint()
        metrics_path = Path(cfg.checkpoint_dir) / "metrics.json"
        metrics_path.write_text(json.dumps(self.metrics, indent=2) + "\n", encoding="utf-8")
        return {"metrics": self.metrics, "checkpoint": str(ckpt), "metrics_path": str(metrics_path)}

    def _train_on_policy(self, algorithm: str) -> dict[str, Any]:
        cfg = self.config
        cfg.algorithm = algorithm
        self._policy = GaussianActorCritic(
            obs_dim=cfg.obs_dim,
            act_dim=cfg.act_dim,
            hidden=cfg.hidden,
            seed=0,
        )
        if cfg.resume_checkpoint:
            self.load_checkpoint(cfg.resume_checkpoint)
        elif cfg.base_checkpoint:
            maybe = Path(cfg.base_checkpoint)
            if (maybe / "policy.npz").exists() or maybe.suffix == ".npz":
                self.load_checkpoint(maybe if maybe.is_dir() else maybe.parent)

        ppo_cfg = PPOConfig(
            clip_range=cfg.clip_range,
            learning_rate=cfg.learning_rate,
            value_coef=cfg.value_coef,
            entropy_coef=cfg.entropy_coef,
            max_grad_norm=cfg.max_grad_norm,
            update_epochs=cfg.update_epochs,
            minibatch_size=cfg.minibatch_size,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
        )
        trainer: PPOTrainer
        if algorithm == "grpo":
            trainer = GRPOTrainer(self._policy, ppo_cfg)
        else:
            trainer = PPOTrainer(self._policy, ppo_cfg)

        env_cfg = LiveEnvConfig(
            backend=cfg.env_backend,
            max_episode_steps=80,
            seed=cfg.train_seeds[0] if cfg.train_seeds else 0,
        )
        envs = make_vec_envs(cfg.num_env_workers, env_cfg)
        backend = GaussianPolicyBackend(self._policy)

        returns: list[float] = []
        successes = 0
        update_stats: list[dict[str, float]] = []

        while self._step < cfg.max_env_steps and self._episodes < cfg.max_episodes:
            seeds = cfg.train_seeds[self._episodes : self._episodes + cfg.num_env_workers]
            if len(seeds) < cfg.num_env_workers:
                seeds = list(seeds) + [
                    cfg.train_seeds[i % len(cfg.train_seeds)]
                    for i in range(cfg.num_env_workers - len(seeds))
                ]
            horizon = min(cfg.rollout_horizon, cfg.max_env_steps - self._step)
            buf = self._collect_live_rollout(envs, backend, horizon, seeds)
            stats = trainer.update_from_rollout(buf)
            update_stats.append(asdict(stats) if hasattr(stats, "__dataclass_fields__") else dict(stats.__dict__))

            ep_return = float(np.asarray(buf["rewards"]).sum(axis=0).mean())
            returns.append(ep_return)
            # Success proxy: final distance-like info if present
            for info_t in buf.get("infos", [])[-1:]:
                for info in info_t:
                    if info.get("success"):
                        successes += 1

            self._step += int(buf["rewards"].shape[0] * buf["rewards"].shape[1])
            self._episodes += cfg.num_env_workers
            self.metrics = {
                "algorithm": algorithm,
                "mean_return": float(np.mean(returns)),
                "last_return": ep_return,
                "policy_loss": stats.policy_loss,
                "value_loss": stats.value_loss,
                "entropy": stats.entropy,
                "approx_kl": stats.approx_kl,
                "clipfrac": stats.clipfrac,
                "explained_variance": stats.explained_variance,
                "env_steps": self._step,
                "episodes": self._episodes,
                "success_count": successes,
                "elapsed_s": time.time() - self._started,
                "env_backend": cfg.env_backend,
            }
            sr = successes / max(self._episodes, 1)
            if sr > self._best_success:
                self._best_success = sr
                if cfg.checkpoint_selection == "best_train_success":
                    self.save_checkpoint(
                        Path(cfg.checkpoint_dir) / "best",
                        best_success=sr,
                    )
            if self._step % max(cfg.checkpoint_every_steps, 1) < cfg.num_env_workers * horizon:
                self.save_checkpoint()

        for e in envs:
            e.close()
        ckpt = self.save_checkpoint()
        metrics_path = Path(cfg.checkpoint_dir) / "metrics.json"
        metrics_path.write_text(json.dumps(self.metrics, indent=2) + "\n", encoding="utf-8")
        return {
            "metrics": self.metrics,
            "checkpoint": str(ckpt),
            "metrics_path": str(metrics_path),
            "updates": update_stats[-5:],
        }

    def _collect_live_rollout(
        self,
        envs: list,
        backend: GaussianPolicyBackend,
        num_steps: int,
        seeds: list[int],
    ) -> dict[str, Any]:
        n = len(envs)
        obs_list = []
        for i, env in enumerate(envs):
            obs, _ = env.reset(seed=seeds[i] if i < len(seeds) else None)
            obs_list.append(obs)
        backend.reset()

        buf = {
            "observations": [],
            "action_vectors": [],
            "actions": [],
            "rewards": [],
            "dones": [],
            "log_probs": [],
            "values": [],
            "infos": [],
        }
        for _ in range(num_steps):
            actions = []
            act_vecs = []
            logps = []
            values = []
            obs_vecs = []
            for i in range(n):
                pa = backend.act(obs_list[i], deterministic=False)
                actions.append(pa.action)
                act_vecs.append(pa.action_vector)
                logps.append(pa.log_prob)
                values.append(pa.value)
                from rl_training.pi05_client import _obs_vector

                obs_vecs.append(_obs_vector(obs_list[i], self.config.obs_dim))
            next_obs = []
            rewards = np.zeros(n, dtype=np.float32)
            dones = np.zeros(n, dtype=np.float32)
            infos = []
            for i in range(n):
                o, r, term, trunc, info = envs[i].step(actions[i])
                next_obs.append(o)
                rewards[i] = r
                dones[i] = float(term or trunc)
                infos.append(info)
                if term or trunc:
                    o, info = envs[i].reset(seed=seeds[i] if i < len(seeds) else None)
                    next_obs[i] = o
            buf["observations"].append(np.stack(obs_vecs))
            buf["action_vectors"].append(np.stack(act_vecs))
            buf["actions"].append(actions)
            buf["rewards"].append(rewards)
            buf["dones"].append(dones)
            buf["log_probs"].append(np.asarray(logps, dtype=np.float32))
            buf["values"].append(np.asarray(values, dtype=np.float32))
            buf["infos"].append(infos)
            obs_list = next_obs

        # Bootstrap last values
        last_values = np.asarray(
            [backend.value(o) for o in obs_list], dtype=np.float32
        )
        buf["observations"] = np.stack(buf["observations"])
        buf["action_vectors"] = np.stack(buf["action_vectors"])
        buf["rewards"] = np.stack(buf["rewards"])
        buf["dones"] = np.stack(buf["dones"])
        buf["log_probs"] = np.stack(buf["log_probs"])
        buf["values"] = np.stack(buf["values"])
        buf["last_values"] = last_values
        return buf

    def _train_sft(self) -> dict[str, Any]:
        cfg = self.config
        if not cfg.demo_dataset_path:
            raise ValueError("demo_dataset_path required for sft mode")
        path = Path(cfg.demo_dataset_path)
        demos = self._load_sft_demos(path)

        sft_cfg = SFTConfig(
            learning_rate=cfg.learning_rate,
            epochs=cfg.sft_epochs,
            batch_size=cfg.minibatch_size,
            obs_dim=cfg.obs_dim,
            act_dim=cfg.act_dim,
            hidden=cfg.hidden,
        )
        trainer = SFTTrainer(config=sft_cfg)
        history = trainer.fit(demos)
        self._policy = trainer.policy
        self._step = sum(h.n_samples for h in history)
        self._episodes = len(demos)
        self.metrics = {
            "algorithm": "sft",
            "epochs": cfg.sft_epochs,
            "final_loss": history[-1].loss if history else None,
            "history": [h.__dict__ for h in history],
            "env_steps": self._step,
            "episodes": self._episodes,
            "elapsed_s": time.time() - self._started,
        }
        ckpt = self.save_checkpoint()
        metrics_path = Path(cfg.checkpoint_dir) / "metrics.json"
        metrics_path.write_text(json.dumps(self.metrics, indent=2) + "\n", encoding="utf-8")
        return {"metrics": self.metrics, "checkpoint": str(ckpt), "metrics_path": str(metrics_path)}

    def _load_sft_demos(self, path: Path) -> list[dict[str, Any]]:
        from rl_training.demonstration_dataset import DemonstrationDataset

        # Rollout directories → DemonstrationDataset
        if path.is_dir():
            try:
                demo_ds = DemonstrationDataset.from_rollout_dir(
                    path,
                    held_out_seeds=self.config.held_out_seeds,
                    success_only=False,
                )
                if len(demo_ds) > 0:
                    return [
                        {
                            "observations": [s.observation_state for s in demo_ds.samples],
                            "actions": [s.action for s in demo_ds.samples],
                        }
                    ]
            except Exception:
                pass

        demos = load_demos_from_dir(path)
        if demos:
            return demos
        raise FileNotFoundError(f"No usable demos at {path}")

    def _check_sft_ready(self) -> dict[str, Any]:
        path = self.config.demo_dataset_path
        if not path:
            raise ValueError("demo_dataset_path required for sft_export_ready mode")
        root = Path(path)
        info = root / "meta" / "info.json"
        stats = root / "meta" / "stats.json"
        if not info.exists() or not stats.exists():
            raise FileNotFoundError(f"Incomplete LeRobot export at {root}")
        info_j = json.loads(info.read_text(encoding="utf-8"))
        stats_j = json.loads(stats.read_text(encoding="utf-8"))
        for key in ("observation.state", "action"):
            for q in ("q01", "q99"):
                if q not in stats_j.get(key, {}):
                    raise ValueError(f"stats.json missing {key}.{q} (required by π0.5)")
        payload = {
            "ready": True,
            "repo_id": info_j.get("repo_id"),
            "total_episodes": info_j.get("total_episodes"),
            "total_frames": info_j.get("total_frames"),
            "path": str(root),
        }
        self.metrics = payload
        self.save_checkpoint(sft_ready=payload)
        return payload

    def _rlinf_instructions(self) -> dict[str, Any]:
        payload = {
            "ready": False,
            "message": (
                "On the GPU pod: (1) collect with scripts/collect_rollouts.py --backend robodojo; "
                "(2) export with scripts/export_lerobot.py; "
                "(3) launch RLinf π0.5 + Isaac example pointed at RLinfPushTEnv / RoboDojo adapter. "
                "See https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/isaaclab.html"
            ),
            "local_alternatives": {
                "ppo": "python scripts/train_rl.py --mode ppo",
                "grpo": "python scripts/train_rl.py --mode grpo",
                "sft": "python scripts/train_rl.py --mode sft --demo-dataset <rollouts>",
            },
            "config": asdict(self.config),
        }
        self.metrics = payload
        out = Path(self.config.checkpoint_dir) / "rlinf_launch_notes.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
