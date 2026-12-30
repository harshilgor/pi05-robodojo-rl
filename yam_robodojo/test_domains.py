import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from test_yam_tasks import Scene
from yam_tasks import TASKS, YamTaskEnv
from yam_domain import PALETTE, split, plan, expose
from compare_domains import compare

PROMPT = "Hang all the mugs on the mug rack."


class DomainTests(unittest.TestCase):
    def test_segments(self):
        self.assertEqual([split(i) for i in [0,9,10,19,20]], ["validation"]*2+["test"]*2+["train"])
        all_colors = sum(PALETTE.values(), ())
        self.assertEqual(len(set(all_colors)), len(all_colors))
        for i in range(40):
            d = plan("hang_mugs", i, split(i), "combined", 12, PROMPT)
            self.assertEqual(d, plan("hang_mugs", i, split(i), "combined", 12, PROMPT))
            self.assertTrue(set(d["colors"].values()) <= set(PALETTE[split(i)]))
            with self.assertRaises(ValueError):
                plan("hang_mugs", i, split(i), "mug", 12, "Hang the red mug")

    def test_camera(self):
        x = np.full((4,4,3), 100, np.uint8)
        y = expose(dict(images={"cam": x}), dict(exposure=1.12))
        self.assertTrue(np.all(y["images"]["cam"] == 112))
        self.assertTrue(np.all(x == 100))

    def test_reset(self):
        for task in TASKS:
            sim = Scene(task)
            sim.gen_instruction = lambda _: [PROMPT]
            sim.seed_manager = SimpleNamespace(seed_list=[0,1], seed_info={
                i: dict(scene_layout=f"{task.name}_{i}.json") for i in range(2)})
            env = YamTaskEnv(sim, sim)
            v = dict(split="validation", mode="combined", seed=32)
            with patch("yam_domain.paint") as paint:
                _, info = env.reset(options={"domain": v})
                self.assertTrue(info["domain"]["exposure"] != 1)
                env.reset()
                if task.family == "05":
                    paint.return_value.assert_called_once()
                else:
                    paint.assert_not_called()
                with self.assertRaises(ValueError):
                    env.reset(options={"domain": dict(v, split="train")})
                sim.seed_manager.seed_info[1]["scene_layout"] = "wrong_20.json"
                with self.assertRaises(ValueError):
                    env.reset(options={"domain": v})

    def test_comparison(self):
        with TemporaryDirectory() as tmp:
            roots = []
            for mode in ("baseline","mug"):
                root = Path(tmp)/mode
                root.mkdir()
                roots.append(root)
                d = plan("hang_mugs", 10, "test", mode, 52, PROMPT)
                initial = dict(task="hang_mugs", layout=10, step=0, instruction=PROMPT, domain=d,
                               policy="pi05_finetuned", execute=25, max_steps=10, weight_support=.93)
                win = mode == "baseline"
                final = dict(task="hang_mugs", layout=10, step=1, checkpoint="demo", terminated=True,
                             success=win, truncated=False, reason="success" if win else "native_failure")
                path = root/"10.jsonl"
                path.write_text(json.dumps(initial)+"\n"+json.dumps(final))
            self.assertEqual(compare(*roots)["macro_drop_pp"], 100)
            path.write_text(json.dumps(initial))
            with self.assertRaises(ValueError):
                compare(*roots)


if __name__ == "__main__":
    unittest.main()

