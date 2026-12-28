"""Do the scripted demos fit the ranges the policy was normalized to on real YAM recordings? No GPU or simulator needed."""
import glob, gzip, json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R/'yam_robodojo'))
from demo_script import fk
J = [i for i in range(14) if i % 7 != 6]
S, A, E = [], [], []
for f in sorted((R/'data/real-robodojo-teleop-500/data').rglob('*.parquet')):
    t = pq.read_table(f, columns=['observation.state', 'action', 'episode_index'])
    S.append(np.array(t['observation.state'].to_pylist(), np.float32)); A.append(np.array(t['action'].to_pylist(), np.float32)); E.append(np.array(t['episode_index']))
S, A, E = map(np.concatenate, (S, A, E))


def deltas(a, e, stride=1):
    prev = np.r_[a[:1], a[:-1]]
    i = np.arange(1, len(a)-50, stride)
    i = i[(e[i-1] == e[i+49])]
    x = a[i[:, None]+np.arange(50)].copy()
    x[..., J] -= prev[i][:, None][..., J]
    return x
real = deltas(A, E, 23)
lo, hi = np.quantile(real.reshape(-1, 14), (.01, .99), axis=0)
slo, shi = np.quantile(S, (.01, .99), axis=0)
norm = lambda x, l, h: 2*(x-l)/(h-l)-1
print('real frames', len(S), 'episodes', len(set(E)))
sim, states, phases = [], [], []
for f in glob.glob(str(R/'results/skill1/demos/runs/demo*.json.gz')):
    d = json.load(gzip.open(f, 'rt'))
    if d['stats']['success']:
        r = d['rows']; a = np.array([x.get('applied_action', x['state']) for x in r], np.float32)
        sim.append(deltas(a, np.zeros(len(a)), 5)); states.append(np.array([x['state'] for x in r])); phases += [x.get('phase', 'start') for x in r]
sim, st = np.concatenate(sim), np.concatenate(states)
n, m = norm(sim, lo, hi), norm(real, lo, hi)
print('ACTIONS outside the 1-99% range: demos', round(float((abs(n) > 1).mean()), 3), 'real', round(float((abs(m) > 1).mean()), 3), '| largest demo value', round(float(abs(n).max()), 2))
print('  per joint (demos)', np.round((abs(n) > 1).mean((0, 1)), 2))
z = norm(st, slo, shi)
print('STATE outside range: demos', round(float((abs(z) > 1).mean()), 3), 'per joint', np.round((abs(z) > 1).mean(0), 2))
print('  size of the largest overshoot per joint', np.round(np.maximum(abs(z).max(0)-1, 0), 2))
step = np.abs(np.diff(A, axis=0))[np.diff(E) == 0][:, J]
sstep = np.abs(np.diff(np.concatenate([s for s in states]), axis=0))[:, J]
print('typical joint speed per step: real', round(float(np.quantile(step.max(1), .5)), 4), 'demo', round(float(np.quantile(sstep.max(1), .5)), 4), '| 95%: real', round(float(np.quantile(step.max(1), .95)), 4), 'demo', round(float(np.quantile(sstep.max(1), .95)), 4))
back = (n+1)*(hi-lo)/2+lo
print('round trip error', float(abs(back-sim).max()))
# The prompt stores each joint in 256 bins. How far can the hand be from where the policy thinks it is?
rng, bins, errors = np.random.default_rng(0), (shi-slo)/256, []
for k in rng.choice(np.flatnonzero(np.isin(phases, ['align', 'insert'])), 300):
    q = st[k]
    b = np.clip(np.floor((q-slo)/bins), 0, 255)*bins+slo+bins/2
    side = int(abs(q[7:13]-st[0, 7:13]).max() > abs(q[:6]-st[0, :6]).max())
    c = slice(7*side, 7*side+6)
    errors.append(1000*np.linalg.norm(fk(q[c], side)[0]-fk(b[c], side)[0]))
print('hand position lost by the 256-step rounding while aligning (mm): median', round(float(np.median(errors)), 1), '95%', round(float(np.quantile(errors, .95)), 1))
# What training error does a miss of a given size cause?
for mm in (2, 5, 10, 20):
    v = []
    for k in rng.choice(np.flatnonzero(np.isin(phases, ['align', 'insert'])), 60):
        q = st[k]; c = slice(0, 6) if abs(q[:6]-st[0, :6]).max() > abs(q[7:13]-st[0, 7:13]).max() else slice(7, 13)
        side = int(c.start == 7); base = fk(q[c], side)[0]
        Jac = np.array([(fk(q[c]+1e-4*np.eye(6)[i], side)[0]-base)/1e-4 for i in range(6)]).T
        dirn = rng.normal(size=3); dirn /= np.linalg.norm(dirn)
        dq = np.linalg.pinv(Jac)@(dirn*mm/1000); full = np.zeros(14); full[c] = dq
        v.append(np.mean((2*full/(hi-lo))**2))
    print(f'a constant {mm} mm miss adds only', f'{np.median(v):.6f}', 'to an error of about 0.028')
