"""Gate deployment on the exact EMA checkpoint, normalization and a saved validation result."""
import json
from pathlib import Path
from multiprocessing.connection import Listener
import time

import numpy as np
import torch
from serve_pi05 import ADDRESS, KEY, Pi05, load_pi05_dataset, read_config

HERE = Path(__file__).resolve().parent
CHECKPOINT = Path("checkpoints/pi05_robodojo_lora/final_command_torch/11000")
ARCHIVE = Path.home() / "sim/screen/C_final.npz"


def offline():
    with np.load(ARCHIVE) as a:
        y = a["validation_y"]
        reference = a["validation_a"]
        ids = a["validation_t"].astype(str)
        pred = a["validation_p"][:, :4].mean(1)
        assert pred.shape == y.shape == (300,50,14)
        report = {}
        for task in sorted(set(ids)) + ["all"]:
            rows = ids == task if task != "all" else np.ones(len(y), bool)
            truth = y[rows]
            values = {}
            for name, p in [("ema4", pred[rows]), ("repeat", np.broadcast_to(reference[rows,None,:],truth.shape))]:
                err = np.abs(truth-p)
                joints = err[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
                values[name] = dict(joint_mae=float(joints.mean()), joint_rmse=float(np.sqrt((joints**2).mean())),
                                    gripper_mae=float(err[:,:,[6,13]].mean()), final_joint_mae=float(joints[:,-1].mean()))
            report[task] = dict(windows=int(rows.sum()), **values)
        assert len(report)==11
        (HERE/"offline.json").write_text(json.dumps(report,indent=2,allow_nan=False))


def verify(policy, cfg):
    assert policy.checkpoint.resolve()==CHECKPOINT.resolve()
    assert policy.preprocess.reference == "previous_action" and policy.horizon==50
    assert policy.preprocess.velocity_normalizer is None
    # Reconstruct first sample from eval3_v2.py and compare to stored validation predictions.
    ds = load_pi05_dataset(cfg, split="validation")
    try:
        idx = [i for i,(e,t) in enumerate(ds.samples[:ds.full_windows]) if ds.episodes[e]["task_family"].endswith("03")]
        i = int(np.random.default_rng(7).choice(idx, 30, replace=False)[0])
        x = ds[i]
    finally:
        ds.close()
    with np.load(ARCHIVE) as a:
        np.testing.assert_allclose(x["previous_action"],a["validation_a"][0],atol=1e-5)
        np.testing.assert_allclose(x["state"],a["validation_q"][0],atol=1e-5)
        saved = a["validation_p"][0]
    images = {}
    for name, im in x["images"].items():
        rgb = np.rint(np.asarray(im).transpose(1,2,0)*255).astype(np.uint8)
        images[{"top":"topdown_left","left_wrist":"wrist_left_left","right_wrist":"wrist_right_left"}.get(name,name)]=(rgb.shape[0],rgb.shape[1],rgb.tobytes())
    request = dict(images=images,state=np.asarray(x["state"]).tolist(), instruction=x["instruction"],
                   previous_action=np.asarray(x["previous_action"]).tolist(), seed=i, weights="finetuned")
    predicted = np.asarray(policy.actions(request, samples=8))
    diff = np.abs(predicted-saved.mean(0))
    if diff.max() > .002:
        raise RuntimeError(f"Validation parity failed: mean {diff.mean()}, max {diff.max()}")
    # A change to the previous command must translate only the joint outputs.
    shifted = np.array(request["previous_action"])+.01
    changed = np.asarray(policy.actions(dict(request,previous_action=shifted.tolist()),samples=4))
    base = np.asarray(policy.actions(request,samples=4))
    np.testing.assert_allclose(changed-base, np.tile([.01]*6+[0.]+[.01]*6+[0.],(50,1)),atol=2e-5)
    info = dict(checkpoint=str(CHECKPOINT), averaged=True, samples=4, reference=policy.preprocess.reference,
                window=i, max_abs_error=float(diff.max()), mean_abs_error=float(diff.mean()), offset_test=True)
    (HERE/"verified.json").write_text(json.dumps(info,indent=2))
    print("VERIFIED",info,flush=True)


def main():
    offline()
    cfg=read_config(Path("configs/final_command.yaml"))
    model=Pi05(cfg,CHECKPOINT,True)
    verify(model,cfg)
    import os
    def predict(req):
        start=time.monotonic()
        if req["weights"]!="finetuned" or "previous_action" not in req:
            raise RuntimeError("Expected previous command and fine-tuned weights")
        output=model.actions(req,samples=4)
        return dict(actions=output,checkpoint=str(CHECKPOINT),averaged=True,samples=4,
                       seconds=time.monotonic()-start)
    with Listener(ADDRESS,authkey=KEY) as listener:
        print("READY",flush=True)
        if os.environ.get('PRACTICE_WORKERS') in ('2','3'):
            from practice_parallel import serve
            serve(listener,predict)
        while True:
            with listener.accept() as conn:
                try:
                    while True:
                        conn.send(predict(conn.recv()))
                except (EOFError,ConnectionError):
                    pass


if __name__=="__main__":
    main()