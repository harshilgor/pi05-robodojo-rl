#!/usr/bin/env python3
"""Answer action requests from run_yam.py with π0.5.

Isaac Sim and OpenPI need different Python environments, so the policy runs as its own process.
Run this in the OpenPI environment, from the fine-tuning project folder:
  python yam_robodojo/serve_pi05.py                        original weights only
  python yam_robodojo/serve_pi05.py --checkpoint RUN_DIR   original and fine-tuned weights

Both sets of weights use the same YAM normalization, so the weights are the only difference between them.
"""

import argparse
import logging
import sys
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import numpy as np
import torch
from PIL import Image

from src.dataset import load_pi05_dataset
from src.evaluate import best_torch_checkpoint
from src.model import load_pi05_for_lora, pretrained_policy
from src.preprocessing import Pi05Preprocessor, fit_pi05_normalization, rgb_tensor
from src.trainer import torch_policy_batch
from src.utils import load_torch_checkpoint, read_config

ADDRESS = ("127.0.0.1", 8765)
KEY = b"yam_robodojo"


class Pi05:
    def __init__(self, config, checkpoint=None, averaged=False):
        settings = config["pi05"]
        self.device = settings["torch"]["device"]
        self.horizon = settings["model"]["action_horizon"]
        self.model = load_pi05_for_lora(
            settings["torch"]["pretrained_checkpoint"], device=self.device, action_horizon=self.horizon,
            trainable=settings["torch"].get("trainable", "lora"),
        )
        self.checkpoint = None
        if checkpoint is None:
            dataset = load_pi05_dataset(config, split="train")
            stats = fit_pi05_normalization(settings, dataset.vectors())
            dataset.close()
        else:
            from openpi.shared.normalize import load

            self.checkpoint = best_torch_checkpoint(checkpoint)
            load_torch_checkpoint(self.checkpoint, self.model)
            if averaged:
                weights = torch.load(self.checkpoint / "averaged.pt", map_location="cpu", weights_only=True)
                with torch.no_grad():
                    for name, parameter in self.model.named_parameters():
                        if parameter.requires_grad:
                            parameter.copy_(weights[name])
            stats = load(self.checkpoint / "assets" / "robodojo")
        self.model.eval()
        self.preprocess = Pi05Preprocessor(
            self.model.config, stats, settings.get("cameras"), require_all_cameras=True
        )

    @torch.no_grad()
    def actions(self, request, samples=1):
        sample = {
            # The same resizing as the training loader.
            "images": {
                name: rgb_tensor(Image.frombytes("RGB", (width, height), pixels))
                for name, (height, width, pixels) in request["images"].items()
            },
            "state": torch.tensor(request["state"], dtype=torch.float32),
            # Joint velocity (rad/s) and the command sent last. Policies without these inputs ignore them.
            "velocity": torch.tensor(request.get("velocity", [0.0] * len(request["state"])), dtype=torch.float32),
            "previous_action": torch.tensor(request.get("previous_action", request["state"]), dtype=torch.float32),
            "actions": torch.zeros(self.horizon, len(request["state"])),
            "instruction": request["instruction"],
        }
        observation, targets = torch_policy_batch([sample] * samples, self.preprocess, self.device)
        generator = torch.Generator(device=self.device).manual_seed(request["seed"])
        noise = torch.randn(targets.shape, device=self.device, generator=generator)
        if request["weights"] == "original":
            with pretrained_policy(self.model):
                predicted = self.model.sample_actions(self.device, observation, noise=noise)
        elif self.checkpoint is None:
            raise ValueError("Start serve_pi05.py with --checkpoint to use the fine-tuned weights")
        else:
            predicted = self.model.sample_actions(self.device, observation, noise=noise)
        actions = self.preprocess.restore_actions(
            predicted.float().mean(dim=0).cpu().numpy(), request["state"], request.get("previous_action", request["state"])
        )
        if not np.isfinite(actions).all():
            raise FloatingPointError("The policy returned nonfinite actions")
        return actions.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Training run folder. Its best validation checkpoint is used")
    parser.add_argument("--averaged", action="store_true", help="Use the running average of the weights")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    policy = Pi05(read_config(args.config), args.checkpoint, args.averaged)
    with Listener(ADDRESS, authkey=KEY) as listener:
        logging.info("READY on %s:%d, checkpoint %s", *ADDRESS, policy.checkpoint)
        while True:
            with listener.accept() as connection:
                try:
                    while True:
                        request = connection.recv()
                        started = time.perf_counter()
                        try:
                            reply = {"actions": policy.actions(request), "checkpoint": str(policy.checkpoint)}
                        except Exception as error:
                            traceback.print_exc()
                            reply = {"error": f"{type(error).__name__}: {error}"}
                        reply["seconds"] = time.perf_counter() - started
                        connection.send(reply)
                except (EOFError, ConnectionError):
                    logging.info("Client disconnected")


if __name__ == "__main__":
    main()
