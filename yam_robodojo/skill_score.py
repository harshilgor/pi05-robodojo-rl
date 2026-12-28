"""Score natural opportunities, keeping joint motion separate from manipulation evidence."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

TARGETS = {"03": ("car","hammer","electric_toothbrush","shoe"), "05": ("mug",),
           "13": ("cup",), "17": ("button",), "20": ("charger",), "21": ("tube",),
           "28": ("cat",), "34": ("block",), "35": ("target",), "39": ("cat",)}
SKILLS = ("target proximity","reach","gripper tracking","grasp proxy","lift","hold",
          "transport","rotation","release","placement","tool push","row alignment",
          "insertion","both arms active","regrasp")


def sustained(mask, n):
    m = np.asarray(mask, dtype=int)
    if len(m)<n:
        return np.array([],dtype=int)
    return np.flatnonzero(np.convolve(m,np.ones(n,dtype=int),'valid') == n)


def score(rows):
    first, last = rows[0], rows[-1]
    family = first["family"]
    if not (last.get("terminated") or last.get("truncated")):
        raise ValueError("Incomplete episode")
    assert first["policy"]=="pi05_finetuned" and last["step"]==len(rows)-1
    assert all(r["step"]==i and r["family"]==family and r["layout"]==first["layout"] for i,r in enumerate(rows))
    calls=[]
    for i,r in enumerate(rows[1:]):
        assert r["checkpoint"].endswith("final_command_torch/11000")
        if i%first["execute"]==0:
            plan=r["replan"]
            assert plan["averaged"] and plan["samples"]==4
            np.testing.assert_allclose(plan["previous"],rows[i]["applied_action" if i else "state"],atol=1e-6)
            calls.append(plan["seconds"])
    val = dict.fromkeys(SKILLS,None)
    xyz = np.asarray([r["hands"] for r in rows])
    grip = np.asarray([r["state"] for r in rows])[:,[6,13]]
    command = np.asarray([first["state"]]+[r["applied_action"] for r in rows[1:]])[:,[6,13]]
    assert np.isfinite(xyz).all() and np.isfinite(grip).all()
    val["both arms active"] = bool(np.all(np.max(np.linalg.norm(xyz-xyz[0],axis=2),axis=0)>.05))
    excursions = []
    tracked = []
    for side in range(2):
        for sign in (-1,1):
            change = sign*(command[:,side]-command[0,side])
            attempt = sustained(change>.2,5)
            if len(attempt):
                excursions.append((side,sign))
                measured = sign*(grip[:,side]-grip[0,side])
                tracked.append(any(measured[t:t+16].max()>.12 for t in attempt))
    if excursions:
        val["gripper tracking"] = all(tracked)
    labels = [k for k in first["objects"] if k.startswith(TARGETS[family])]
    if not labels:
        raise ValueError("No eligible objects")
    closest=1000.
    episodes=[]
    def event(name,yes):
        val[name] = bool(val[name] or yes)
    for k in labels:
        pose = np.asarray([r["objects"][k] for r in rows])
        pos=pose[:,:3]
        for side in range(2):
            hand=xyz[:,side,:]
            distance=np.linalg.norm(hand-pos,axis=1)
            closest=min(closest,distance.min())
            approach=np.linalg.norm(hand-pos[0],axis=1)
            near = distance < .09
            event("target proximity",bool(len(sustained(near,3))))
            if approach[0]>.09:
                event("reach",bool(len(sustained(near & (approach < approach[0]-.04),3))))
            if family=="17" or not near.any():
                continue
            g=grip[:,side]
            close = (np.maximum.accumulate(g)-g>.12) & (g<.85)
            # Require a stable hand-object offset while both move, with the object above reset height.
            dz=pos[:,2]-pos[0,2]
            carry = near & close & (dz>.012)
            valid=[]
            for t in sustained(carry,6):
                a=max(0,t-12)
                run=slice(t,t+6)
                delta=pos[run]-hand[run]
                if (np.max(np.linalg.norm(delta-delta[0],axis=1)) < .018 and
                    np.linalg.norm(hand[t+5]-hand[a])>.008 and
                    np.linalg.norm(pos[t+5]-pos[a])>.008):
                    valid.append(int(t))
            event("grasp proxy",bool(valid))
            if not valid:
                continue
            # Score every distinct near-hand elevation bout, including retries.
            previous_end = -1
            lost = False
            for t in valid:
                if t < previous_end:
                    continue
                stopped=np.flatnonzero(~carry[t:])
                end=t+int(stopped[0]) if len(stopped) else len(rows)
                previous_end=end
                lifted=bool(len(sustained(dz[t:end]>.03,5)))
                event("lift",lifted)
                xy_cm=100*np.linalg.norm(pos[t:end,:2]-pos[t,:2],axis=1)
                height=100*float(dz[t:end].max())
                episode=dict(label=k,side=side,start=t,end=end-1,lift=lifted,
                             peak_cm=round(height,2),travel_cm=round(float(xy_cm.max()),2))
                episodes.append(episode)
                if not lifted:
                    continue
                if lost:
                    event("regrasp",True)
                held=bool(len(sustained(dz[t:end]>.03,15)))
                event("hold",held)
                event("transport",bool(xy_cm.max()>8))
                quats=pose[t:end,3:]
                angles=2*np.arccos(np.clip(np.abs(quats@quats[0]),0,1))
                event("rotation",bool(np.max(angles)>np.pi/6))
                episode.update(hold=held,transport=bool(xy_cm.max()>8))
                if end+10>=len(rows):
                    continue
                # An opening followed by separation is a release cue, not proof of intent.
                opened = bool(np.max(command[t:end+5,side])-np.min(command[t:end,side])>.2)
                separation=bool(np.max(distance[end:end+30])>.09)
                if opened:
                    event("release",bool(np.max(g[t:end+15])-np.min(g[t:end])>.15 and separation))
                returned=bool(np.min(dz[end:end+30])<.02 and separation)
                episode.update(opening=opened,returned=returned)
                if returned and not opened and end+30<len(rows):
                    event("regrasp",False)
                    lost=True
    if family=="35":
        event("tool push",any(r["events"]["pushed"] for r in rows))
        if val["tool push"]:
            event("row alignment",any(len(r["events"]["pushed"])==3 and r["events"]["aligned"] for r in rows))
    if family in ("20","21") and val["lift"]:
        event("insertion",bool(len(sustained([bool(r["events"]["inserted"]) for r in rows],5))))
    if family in ("03","05","28","34","39") and last["success"]:
        event("placement",True)
    return dict(family=family,task=first["task"],layout=first["layout"],steps=last["step"],
                outcome=last["reason"],success=last["success"],closest_mm=round(closest*1000,1),
                inference_s=round(float(np.mean(calls)),3),
                clipped=sum(bool(r["clipped_indices"]) for r in rows[1:]),**val),episodes

def run(root):
    scores=[]
    traces={}
    for path in sorted(root.glob("results/*/*/*.jsonl")):
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        if not rows or not (rows[-1].get("terminated") or rows[-1].get("truncated")):
            print("Excluded incomplete",path)
            continue
        summary,episodes=score(rows)
        scores.append(summary)
        traces[str(path.relative_to(root))]=episodes
        print(summary["family"],summary["layout"],summary["outcome"],summary["closest_mm"],len(episodes))
    if not scores:
        raise RuntimeError("No complete episodes")
    scores.sort(key=lambda x:(x["family"],x["layout"]))
    with (root/"episodes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    (root/"candidates.json").write_text(json.dumps(traces,indent=2))
    report={k:dict(observed=sum(x[k] is True for x in scores),
                   eligible=sum(x[k] is not None for x in scores)) for k in SKILLS}
    (root/"skills.json").write_text(json.dumps(report,indent=2))
    print(len(scores),"episodes",sum(x["success"] for x in scores),"successes")


if __name__=="__main__":
    run(Path(sys.argv[1]))

