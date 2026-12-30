"""Compare matching sets of baseline and perturbed native task logs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from yam_domain import plan


def read(path):
    with path.open(encoding="utf8") as f:
        start = json.loads(next(f))
        d = start["domain"]
        task, layout = start["task"], start["layout"]
        expected = plan(task, layout, d["split"], d["mode"], d["seed"], start["instruction"])
        if d != expected or start["step"] != 0:
            raise ValueError(f"Invalid domain manifest in {path}")
        end = None
        for i, line in enumerate(f, 1):
            if end and (end["terminated"] or end["truncated"]):
                raise ValueError(f"Data after terminal transition in {path}")
            end = json.loads(line)
            if (end["step"], end["layout"], end["task"]) != (i, layout, task):
                raise ValueError(f"Discontinuous episode in {path}")
        if not end or not (end["terminated"] ^ end["truncated"]):
            raise ValueError(f"Incomplete episode in {path}")
        if end["success"] != (end["reason"] == "success"):
            raise ValueError(f"Incorrect success status in {path}")
        key = (task, layout, d["seed"], start["instruction"], start["max_steps"],
               start["execute"], start["weight_support"])
        group = (d["split"], d["mode"], start["policy"], end["checkpoint"])
        return key, group, end


def load(root):
    records = {}
    groups = set()
    for file in Path(root).rglob("*.jsonl"):
        key, group, end = read(file)
        if key in records:
            raise ValueError(f"Duplicate task/layout/seed in {file}")
        groups.add(group)
        records[key] = end
    if len(groups) != 1:
        raise ValueError("Provide one nonempty directory per split, mode and checkpoint")
    return groups.pop(), records


def compare(base, changed):
    a, left = load(base)
    b, right = load(changed)
    if a[1] != "baseline" or b[1] == "baseline" or a[:1]+a[2:] != b[:1]+b[2:] or left.keys() != right.keys():
        raise ValueError("Expected matched control and variation runs")
    tasks = defaultdict(list)
    for key in left:
        tasks[key[0]].append(key)
    summary = {}
    for task, keys in tasks.items():
        p = mean(left[k]["success"] for k in keys)
        q = mean(right[k]["success"] for k in keys)
        summary[task] = dict(episodes=len(keys), layouts=len({k[1] for k in keys}),
                             baseline=p, varied=q, drop_pp=100*(p-q),
                             timeout_rate=mean(right[k]["truncated"] for k in keys),
                             mean_steps=mean(right[k]["step"] for k in keys))
    return dict(split=b[0], mode=b[1], policy=b[2], checkpoint=b[3], tasks=summary,
                macro_drop_pp=mean(t["drop_pp"] for t in summary.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("variation")
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.variation), indent=2))

