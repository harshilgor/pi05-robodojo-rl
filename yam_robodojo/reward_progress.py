"""Progress reward used by skill_fit.py and the dashboard (approved by the user). reward_climb.py is the older live reward.

Signed physical progress: a drop costs what it lost, a regrasp earns it back, so a cycle nets zero.
Lowering a held charger at the socket and releasing a mug that stays on the rack are not penalized.
"""
import numpy as np
from demo_script import lean_of

CHARGER = dict(reach=.05, grip=.08, lift=.12, carry=.18, align=.05, insert=.20)
MUG = dict(reach=.04, lift=.10, carry=.16, hung=.15)
# Outlet centres in the socket frame (metres), from the socket asset metadata. Its origin is solid plastic.
OUTLETS = np.array([[.044, .005], [.008, .007], [-.030, .007]])
CONTACT, SEATED = .0354, .0235      # charger origin above socket origin: prongs touching, native depth reached
LEAN = (-.05, .20)  # flat grip -.14 hits the table before the plug is in. Leaning 20 degrees or more earns full credit
SMOOTH = 9          # ticks, centered median. Offline scoring only
MINIMUM = .004      # smallest 25-tick progress counted as a useful window


def _series(rows, label):
    pose = np.array([r['objects'][label] for r in rows], float)
    hands = np.array([r['hands'] for r in rows], float)
    grip = np.array([r['state'] for r in rows], float)[:, [6, 13]]
    if not all(np.isfinite(x).all() for x in (pose, hands, grip)):
        raise ValueError('invalid telemetry')
    p = pose[:, :3]
    dist = np.linalg.norm(hands-p[:, None], axis=2)
    # Knocking an object toward a stationary hand is not reaching.
    reach = np.maximum(dist, np.linalg.norm(hands-p[0], axis=2)).min(1)
    held = (np.clip((.10-dist)/.05, 0, 1)*np.clip((.85-grip)/.25, 0, 1)).max(1)
    height = np.clip((p[:, 2]-p[0, 2]-.012)/.048, 0, 1)
    return pose, p, dist, grip, np.clip(1-reach/.25, 0, 1), held, height


def _toward(p, goal):
    d = np.linalg.norm(p[:, :2]-goal[:2], axis=1)
    return d, np.clip((d[0]-d)/max(.10, d[0]), 0, 1)


def leaning(rows, pose, dist):
    """Credit for gripping the charger at an angle that lets the forearm clear the table once it is upright."""
    side = dist.argmin(1)
    lean = np.array([lean_of(r['state'], c, k) for r, c, k in zip(rows, pose, side)])
    return np.clip((lean-LEAN[0])/(LEAN[1]-LEAN[0]), 0, 1)


def charger(rows):
    pose, p, dist, _, reach, held, height = _series(rows, 'charger')
    socket = np.array([r['objects']['socket'] for r in rows], float)
    q = socket[:, 3:].T
    yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
    rel = p[:, :2]-socket[:, :2]
    local = np.stack([np.cos(yaw)*rel[:, 0]+np.sin(yaw)*rel[:, 1], np.cos(yaw)*rel[:, 1]-np.sin(yaw)*rel[:, 0]], 1)
    xy = np.linalg.norm(local[:, None]-OUTLETS, axis=2).min(1)
    toward = np.clip((xy[0]-xy)/max(.10, xy[0]), 0, 1)
    w, x, y, z = pose[:, 3:].T
    upright = np.clip((2*(y*z+w*x)-.90)/.08, 0, 1)      # local +Y up
    inserted = np.array(['charger' in r['events'].get('inserted', []) for r in rows], float)
    dock = np.zeros(len(rows))
    airborne = False
    for t in range(len(rows)):
        # Lowering counts only for a charger carried here through the air in one continuous grasp.
        airborne = held[t] > .3 and (airborne or height[t] > .8)
        dock[t] = airborne*np.clip((.06-xy[t])/.03, 0, 1)
    up = np.maximum(height, dock)
    depth = np.clip((CONTACT-(p[:, 2]-socket[:, 2]))/(CONTACT-SEATED), 0, 1)
    entering = .5*held*dock*upright*depth*(xy < .004)
    close = np.clip((.02-xy)/.016, 0, 1)
    return dict(reach=np.maximum.reduce([reach, held*up, inserted]), grip=np.maximum(held*leaning(rows, pose, dist), inserted),
                lift=np.maximum(held*up, inserted), carry=np.maximum(held*up*toward, inserted), align=np.maximum(held*dock*upright*close, inserted),
                insert=np.maximum(entering, inserted))


def mug(rows, label):
    _, p, dist, grip, reach, held, height = _series(rows, label)
    xy, toward = _toward(p, np.array(rows[0]['objects']['cup_holder'][:3], float))
    free = ((dist > .10) | (grip > .85)).all(1)
    hung = np.zeros(len(rows))
    count = 0
    for t in range(1, len(rows)):
        # Off the table, near the rack, motionless and unheld: something other than a gripper supports it.
        ok = free[t] and p[t, 2]-p[0, 2] > .045 and xy[t] < .20 and np.linalg.norm(p[t]-p[t-1]) < .001
        count = count+1 if ok else 0
        if count >= 10:
            hung[t-9:t+1] = 1
    # The opening gripper is not a loss if the mug proves to be hanging within half a second.
    for t in np.flatnonzero(np.diff(hung) > 0)+1:
        s = max(0, t-15)
        if (p[s:t, 2]-p[0, 2] > .045).all() and (xy[s:t] < .20).all():
            hung[s:t] = 1
    return dict(reach=np.maximum.reduce([reach, held*height, hung]), lift=np.maximum(held*height, hung),
                carry=np.maximum(held*height*toward, hung), hung=hung)


def potential(rows):
    family = rows[0]['family']
    if family == '20':
        return {k: CHARGER[k]*v for k, v in charger(rows).items()}
    if family == '05':
        parts = [mug(rows, f'mug{i}') for i in range(3)]
        return {k: MUG[k]*np.mean([m[k] for m in parts], axis=0) for k in MUG}
    raise ValueError('Only charger and mugs are defined')


def score(rows, prefix=0):
    if not 0 <= prefix < len(rows)-1:
        raise ValueError('bad episode')
    terms = potential(rows)
    raw = sum(terms.values())
    pad = SMOOTH//2
    view = np.lib.stride_tricks.sliding_window_view(np.pad(raw, pad, mode='edge'), SMOOTH)
    phi = np.median(view, axis=1)
    last = len(rows)-1
    chunks = []
    for i in range(prefix, last, 25):
        end, until = min(i+25, last), min(i+100, last)
        now, later = float(phi[end]-phi[i]), float(phi[until]-phi[end])
        utility = now+min(later, .35*later)
        chunks.append(dict(t=i-prefix, n=end-i, immediate=now, utility=min(utility, now) if now <= 0 else utility))
    success = bool(rows[-1].get('success'))
    outcome = 1. if success else -1. if rows[-1].get('reason') == 'native_failure' else 0.
    return dict(net=float(phi[last]-phi[prefix])+outcome, success=success, chunks=chunks, phi=phi,
                steps=last-prefix, reason=rows[-1].get('reason', ''),
                peak={k: float(v[prefix:].max()) for k, v in terms.items()})


def positive(stats):
    return [c for c in stats['chunks'] if c['n'] == 25 and c['immediate'] > MINIMUM and c['utility'] > MINIMUM]
