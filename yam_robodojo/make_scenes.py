"""Add training scenes 30 and up, drawn from the task's own position and angle ranges. Never touches scenes 0-29. Usage: make_scenes.py FOLDER TOTAL"""
import copy, json, math, sys
from pathlib import Path
import numpy as np


def make(template, index):
    rng = np.random.default_rng([2026, index])
    d = copy.deepcopy(template)
    parts = {k: d['Rigid'][k][0] for k in ('charger', 'socket')}
    while True:
        for p in parts.values():
            lo, hi = p['xlim'][rng.integers(len(p['xlim']))]
            p['default_pos'][:2] = [float(rng.uniform(lo, hi)), float(rng.uniform(*p['ylim']))]
            half = math.radians(rng.uniform(-p['rotate_deg'], p['rotate_deg']))/2
            p['default_ori'] = [math.cos(half), 0., 0., math.sin(half)]
        a, b = (np.array(p['default_pos'][:2]) for p in parts.values())
        if np.linalg.norm(a-b) > .15:           # the strip is 16 cm long
            return d


if __name__ == '__main__':
    folder, total = Path(sys.argv[1]), int(sys.argv[2])
    template = json.loads((folder/'plug_in_charger_20.json').read_text())
    for i in range(30, total):
        path = folder/f'plug_in_charger_{i}.json'
        if not path.exists():
            path.write_text(json.dumps(make(template, i)))
    print('SCENES', len(list(folder.glob('plug_in_charger_*.json'))))
