"""Index motion candidates on whole train episodes only, without copying any RGB data."""
import csv
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.dataset import read_robodojo_episodes, split_robodojo_episodes

URDF = ROOT/"yam_robodojo/overlay/Assets/Robots/yam/yam.urdf"
CHAIN = []


def vector(element, attr):
    return np.fromstring(element.attrib[attr],sep=" ")


for joint in ET.parse(URDF).getroot().findall("joint"):
    if joint.attrib["type"]=="revolute":
        origin = joint.find("origin")
        CHAIN.append((vector(origin,"xyz"),Rotation.from_euler("xyz",vector(origin,"rpy")).as_matrix(),
                      vector(joint.find("axis"),"xyz")))
assert len(CHAIN)==6


def forward(q):
    # Arm base coordinates. The YAM mounts rotate about Z, preserving height and horizontal lengths.
    transform=np.broadcast_to(np.eye(3),(len(q),3,3))
    pos=np.zeros((len(q),3))
    for j,(origin,rot,axis) in enumerate(CHAIN):
        pos += transform @ origin
        transform = transform @ rot @ Rotation.from_rotvec(q[:,j,None]*axis).as_matrix()
    return pos+transform[:,:,2]*.146773


def candidates(state):
    for side,offset in (("left",0),("right",7)):
        opening=state[:,offset+6]
        xyz=forward(state[:,offset:offset+6])
        armed=False
        start=None
        for t,g in enumerate(opening):
            if g >= .65:
                if start is not None and t-start>=12:
                    window=xyz[start:t+1]-xyz[start]
                    yield dict(arm=side,close_frame=start,open_frame=t,
                               up_mm=round(float(window[:,2].max()*1000),1),
                               horizontal_mm=round(float(np.linalg.norm(window[:,:2],axis=1).max()*1000),1))
                start=None
                armed=True
            elif armed and g<=.35:
                start=t
                armed=False


def main(dataset,out):
    out.mkdir(exist_ok=True,parents=True)
    split=split_robodojo_episodes(read_robodojo_episodes(dataset),seed=42)
    forbidden={e["episode_index"] for k in ("validation","test") for e in split[k]}
    rows=[]
    coverage=Counter()
    available=Counter()
    for e in split["train"]:
        idx=e["episode_index"]
        assert idx not in forbidden
        family=e["task_family"][-2:]
        coverage[family]+=1
        path=dataset/"data"/f"chunk-{e['data/chunk_index']:03d}"/f"file-{e['data/file_index']:03d}.parquet"
        if not path.is_file():
            continue
        t=pq.read_table(path,columns=["frame_index","observation.state"],filters=[("episode_index","=",idx)])
        order=np.argsort(t["frame_index"].to_numpy())
        if not np.array_equal(t["frame_index"].to_numpy()[order],np.arange(e["length"])):
            raise ValueError(f"Incomplete frames for episode {idx}")
        state=np.asarray(t["observation.state"].to_pylist())[order]
        available[family]+=1
        for segment in candidates(state):
            rows.append(dict(family=family,episode=idx,**segment))
    with (out/"motion_candidates.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames="family episode arm close_frame open_frame up_mm horizontal_mm".split())
        writer.writeheader()
        writer.writerows(rows)
    for f in sorted(coverage):
        print(f,available[f],"/",coverage[f],"train episodes,",sum(x["family"]==f for x in rows),"cycles")
    print("Total",sum(available.values()),"episodes",len(rows),"candidate cycles, no validation/test IDs")


if __name__=="__main__":
    main(ROOT/"data/real-robodojo-teleop-500",ROOT/"results/skills_11000")

