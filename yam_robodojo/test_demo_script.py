"""Dry run on random scenes drawn from the task's own ranges. Arms follow perfectly and gripped objects stick, so this checks reach and clearance, not contact."""
import sys, time, unittest
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation as R
import demo_script as ds

HOME = np.zeros(14); HOME[[1, 8]] = .18; HOME[[2, 9]] = .01; HOME[[3, 10]] = -.07; HOME[[6, 13]] = 1


def scene(seed):
    rng = np.random.default_rng(seed)
    pose = lambda x, y, z: np.r_[x, y, z, np.roll(R.from_euler('z', rng.uniform(-30, 30), degrees=True).as_quat(), 1)]
    while True:
        c = pose(rng.choice([-1, 1])*rng.uniform(.10, .45), rng.uniform(-.25, -.10), .7786)
        s = pose(rng.choice([-1, 1])*rng.uniform(.15, .40), rng.uniform(-.15, -.05), .7642)
        if np.hypot(*(c-s)[:2]) > .15:
            return dict(charger=c, socket=s)


def dry(seed):
    objects, held, low, near, n = scene(seed), {}, 9., 9., 0
    begin = {k: v.copy() for k, v in objects.items()}
    obs = dict(state=HOME.copy(), objects=objects, inserted=False)
    d = ds.Demo(obs, np.random.default_rng(seed))
    try:
        g = d.run(); a = next(g)
        while True:
            for side in (0, 1):
                q = a[7*side:7*side+7]
                tip, A, joints = ds.fk(q[:6], side)
                low = min(low, joints[3:, 2].min()-ds.TABLE)
                name = 'charger' if side == d.side else 'socket'
                o = objects[name]; C = ds.rotation(o)
                if q[6] < .3:
                    if side not in held:
                        centre = o[:3]+C@(ds.FINGERS if name == 'charger' else [np.sign((C.T@(tip-o[:3]))[0])*.058, 0, .01])
                        held[side] = (C.T@(tip-o[:3]), C.T@A) if np.linalg.norm(tip-centre) < .012 else None
                    if held[side]:
                        M = A@held[side][1].T
                        objects[name] = np.r_[tip-M@held[side][0], np.roll(R.from_matrix(M).as_quat(), 1)]
                elif side in held and q[6] > .5:
                    held.pop(side)
            near = min(near, min(np.linalg.norm(x-y) for x in np.r_[ds.fk(a[:6], 0)[2][2:], [ds.fk(a[:6], 0)[0]]] for y in np.r_[ds.fk(a[7:13], 1)[2][2:], [ds.fk(a[7:13], 1)[0]]])) if n % 5 == 0 else near
            n += 1
            local = ds.rotation(objects['socket']).T@(objects['charger'][:3]-objects['socket'][:3])
            seated = local[2] < .0235 and min(np.hypot(*(local[:2]-np.array(o))) for o in ds.OUTLETS) < .003
            a = g.send(dict(state=np.array(a), objects=objects, inserted=bool(seated)))
    except StopIteration:
        return dict(seed=seed, ok=bool(seated and np.allclose(a, HOME)), low=round(1000*low), near=round(1000*near), steps=n, **d.info)
    except RuntimeError as e:
        return dict(seed=seed, ok=False, why=str(e), steps=n, **d.info)


class Fake:
    """Arms follow perfectly, a gripped object sticks to the hand, and a released one falls flat."""

    def __init__(self, seed):
        self.objects, self.state, self.held, self.low = scene(seed), HOME.copy(), {}, 9.

    def obs(self):
        o = self.objects
        local = ds.rotation(o['socket']).T@(o['charger'][:3]-o['socket'][:3])
        self.seated = local[2] < .0235 and min(np.hypot(*(local[:2]-np.array(x))) for x in ds.OUTLETS) < .003
        return dict(state=self.state.copy(), objects={k: v.copy() for k, v in o.items()}, inserted=bool(self.seated))

    def step(self, a):
        self.state = np.array(a, float)
        for side in (0, 1):
            q = self.state[7*side:7*side+7]
            tip, A, joints = ds.fk(q[:6], side)
            self.low = min(self.low, joints[3:, 2].min()-ds.TABLE)
            if q[6] < .3 and side not in self.held:
                for name, o in self.objects.items():
                    C = ds.rotation(o)
                    rel = C.T@(tip-o[:3])
                    centre = ds.FINGERS if name == 'charger' else np.array([np.sign(rel[0])*.058, 0, .01])
                    if np.linalg.norm(rel-centre) < .012 and not (name == 'charger' and self.seated):
                        self.held[side] = (name, rel, C.T@A)
            elif q[6] > .5 and side in self.held:
                name = self.held.pop(side)[0]
                self.obs()
                if name == 'socket' or not self.seated:
                    o = self.objects[name]
                    x = ds.rotation(o)[:, 0]
                    yaw = np.arctan2(x[1], x[0]) if np.hypot(*x[:2]) > .3 else 0
                    self.objects[name] = np.r_[o[:2], ds.REST if name == 'charger' else ds.TABLE, np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            if side in self.held:
                name, rel, H = self.held[side]
                M = A@H.T
                self.objects[name] = np.r_[tip-M@rel, np.roll(R.from_matrix(M).as_quat(), 1)]


def takeover(seed):
    """A policy stand-in works for a while, then drifts and may drop the charger. The script must finish from there."""
    rng, f = np.random.default_rng(seed+1000), Fake(seed)
    d = ds.Demo(f.obs(), np.random.default_rng(seed))
    try:
        g = d.run()
        a = next(g)
        for _ in range(int(rng.integers(20, 520))):
            f.step(a)
            a = g.send(f.obs())
    except (StopIteration, RuntimeError):
        pass
    was, step = d.phase, rng.normal(0, .004, 14)
    step[[6, 13]] = 0
    a, drop = f.state.copy(), rng.random() < .5
    for k in range(50):
        a = a+step
        if drop and k == 25:
            a[[6, 13]] = 1
        for side in (0, 1):
            a[7*side:7*side+6] = np.clip(a[7*side:7*side+6], ds.LOW, ds.HIGH)
        f.step(a)
    d, n = ds.Demo(f.obs(), rng, home=HOME, last=a), 0
    try:
        g = d.run()
        a = next(g)
        while True:
            f.step(a)
            n += 1
            a = g.send(f.obs())
    except StopIteration:
        return dict(seed=seed, was=was, drop=drop, ok=bool(f.seated and np.allclose(a, HOME)), steps=n, **d.info)
    except RuntimeError as e:
        return dict(seed=seed, was=was, drop=drop, ok=False, why=str(e), phase=d.phase, steps=n, **d.info)


class DryRun(unittest.TestCase):
    def test_reaches_most_scenes_without_touching_the_table(self):
        with ProcessPoolExecutor(6) as pool:
            rows = list(pool.map(dry, range(12)))
        good = [r for r in rows if r['ok']]
        self.assertGreaterEqual(len(good), 9, rows)
        self.assertGreater(min(r['near'] for r in good), 60)
        self.assertLess(max(r['steps'] for r in good), 2000)


    def test_takes_over_after_mistakes(self):
        with ProcessPoolExecutor(6) as pool:
            rows = list(pool.map(takeover, range(18)))
        self.assertGreaterEqual(sum(r['ok'] for r in rows), 13, rows)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        t = time.time()
        with ProcessPoolExecutor(6) as pool:
            for r in pool.map(takeover if 'takeover' in sys.argv else dry, range(int(sys.argv[1]))):
                print(r)
        print(round(time.time()-t), 's')
    else:
        unittest.main()
