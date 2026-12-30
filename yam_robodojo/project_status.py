"""Update the dashboard's project steps: python project_status.py "SUMMARY" [STEP=state[:note] ...]   States: done, running, next, blocked"""
import datetime, json, sys
from pathlib import Path
FILE = Path(__file__).resolve().parent.parent/'results/live/project.json'
STEPS = dict(
    insert=('Prove the charger can be plugged in', 'done', 'Tilted grip: 2 of 2 scripted attempts worked. Flat grip: 0 of 2.'),
    reward=('Corrected reward with tilted-grip bonus', 'done', 'Real insertions score +1.65, the flat-grip failure -0.03.'),
    script=('Demo script for many scenes', 'done', '17 of 18 random scenes reachable in a dry run on this PC.'),
    check=('Check the demo script in real physics', 'next', ''),
    server=('Faster policy server', 'next', 'Must pass the 0.002 accuracy check.'),
    demos=('Record successful demonstrations', 'next', 'Three workers side by side.'),
    practice=('Record policy practice', 'next', 'More robots per worker.'),
    train=('Train the policy', 'next', 'Demos, rewarded practice and real demos together.'),
    test=('Compare new and original policy', 'next', 'Same unseen scenes for both.'),
    recover=('Record failures and recoveries', 'next', ''),
    train2=('Second training round', 'next', ''),
    test2=('Test trained scenes, then unseen ones', 'next', ''),
    fix=('Fix the cut-off joint readings', 'next', ''),
    train3=('Train all 430 million movement values', 'next', ''),
    test3=('Try the 3 trained scenes', 'next', ''),
    mugs=('Add mugs to the same policy', 'next', 'After the charger works.'))
# Measured in the first session, one batch each. Later runs come from the cloud machine's own log.
SPEEDS = [dict(name='Policy practice, before', robots='3', rate=28300), dict(name='Repeated gripper reads removed', robots='3', rate=32081),
          dict(name='Two workers', robots='3 + 3', rate=52534)]
FILE.parent.mkdir(exist_ok=True)
try:
    old = {s['id']: s for s in json.loads(FILE.read_text(encoding='utf-8'))['steps']}
except (OSError, ValueError):
    old = {}
steps = [old.get(k, dict(id=k, name=n, state=s, note=t)) for k, (n, s, t) in STEPS.items()]
for a in sys.argv[2:]:
    k, v = a.split('=', 1)
    s = next(x for x in steps if x['id'] == k)
    state, _, note = v.partition(':')
    assert state in ('done', 'running', 'next', 'blocked')
    s.update(state=state, note=note or s['note'])
tmp = FILE.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(updated=datetime.datetime.now().astimezone().isoformat(), summary=sys.argv[1], steps=steps, speeds=SPEEDS), ensure_ascii=False), encoding='utf-8')
tmp.replace(FILE)
