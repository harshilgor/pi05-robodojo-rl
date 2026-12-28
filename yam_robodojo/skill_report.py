"""Assemble an offline HTML report. Requires only NumPy and the extracted trace folder."""
from html import escape
import json
from pathlib import Path
import sys
import numpy as np
from skill_score import score, SKILLS, TARGETS, run

DEFS=[
    "Hand tip within 90 mm of a relevant object origin for 3 ticks. Semantic identification remains untested.",
    "Hand approaches the initial target position by at least 40 mm and remains near the object for 3 ticks. Excludes objects already near at reset.",
    "For each command excursion of 20% sustained for 5 ticks, the measured aperture changes at least 12% in that direction within the response window. Evaluated per arm and direction.",
    "After hand proximity, aperture closes by at least 12%, an object rises over 12 mm for 6 ticks, both move and relative drift stays under 18 mm. Contact is inferred.",
    "During a grasp candidate the object is over 30 mm above its initial height for at least 5 ticks.",
    "Object stays above 30 mm for 15 ticks during a candidate. Does not establish sustained grasp force.",
    "Horizontal object displacement exceeds 80 mm within a lift candidate.",
    "Object orientation changes by more than 30 degrees during a lift. Intended rotation cannot be inferred.",
    "An opening command near the end of a lift is followed by aperture increase and separation. Intent and goal accuracy remain unknown.",
    "Conservative evidence from full native placement success only. Isolating placement requires validated goal regions.",
    "At least one alignment cube contacts the tool and moves 5 mm horizontally. Native monitor uses history.",
    "All three cubes pushed and the native line and orientation rule satisfied at the same tick.",
    "For charger or tubes, at least one item satisfies the native depth, containment and upright tests for 5 ticks after a lift opportunity.",
    "Both hand tips travel over 50 mm from reset within the episode. This does not establish coordinated use.",
    "A later lift of the same object by the same arm follows a return to the surface and separation without a clear opening command."
]


def build(root):
    run(root)
    offline=json.loads((root/"offline.json").read_text())
    check=json.loads((root/"verified.json").read_text())
    episodes=[]
    seen=set()
    for path in sorted(root.glob("results/*/*/*.jsonl")):
        rows=list(map(json.loads,path.read_text().splitlines()))
        if not rows or not (rows[-1].get("terminated") or rows[-1].get("truncated")):
            continue
        s,bouts=score(rows)
        task=s["family"]
        layout=s["layout"]
        if (task,layout) in seen:
            raise ValueError("Duplicate layout")
        seen.add((task,layout))
        tracks={}
        for label in rows[0]["objects"]:
            if not label.startswith(TARGETS[task]):
                continue
            points=np.array([x["objects"][label][:3] for x in rows])
            delta=points-points[0]
            tracks[label]=np.round(np.stack([delta[:,2],np.linalg.norm(delta[:,:2],axis=1)],axis=1)*1000,1).tolist()
        grip=np.array([x["state"] for x in rows])[:,[6,13]]
        events=[r["events"] for r in rows]
        s["violations"]=sorted(set(c for r in events for c in r.get("lifted",[])))
        episodes.append(dict(summary=s,bouts=bouts,tracks=tracks,grip=np.round(grip,3).tolist(),
                             instruction=rows[0]["instruction"],limit=rows[0]["max_steps"]))
    episodes.sort(key=lambda r:(r["summary"]["family"],r["summary"]["layout"]))
    payload=dict(offline=offline,verified=check,episodes=episodes,skills=list(SKILLS),defs=DEFS)
    json_text=json.dumps(payload,allow_nan=False).replace("<",r"\u003c")
    page=Path(__file__).with_name("skill_report.html").read_text(encoding="utf-8-sig")
    (root/"index.html").write_text(page.replace("INSERT_RECORDS",json_text),encoding="utf-8")


if __name__=="__main__":
    build(Path(sys.argv[1]))

