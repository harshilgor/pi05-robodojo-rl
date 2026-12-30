"""Scripted charger insertion for any training scene. Uses exact object positions, so it only produces demonstrations and is never a policy.

demo(obs, rng) is a generator: it yields 14 joint targets per 30 Hz step and receives obs = dict(state, objects, inserted).
Numpy and scipy only, so the same code runs in the simulator and in the local dry run (test_demo_script.py).
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

LOW = np.array([-2.61799, 0, 0, -1.69297, -1.5708, -2.0944])
HIGH = np.array([3.14159, 3.66519, 3.14159, 1.5708, 1.5708, 2.0944])
TABLE = .7642
OUTLETS = ((.044, .005), (.008, .007), (-.030, .007))        # socket asset metadata, strip frame
CONTACT = .0354             # charger origin above strip origin when the prongs touch the plastic
OPEN, SHUT = 1., .05
REST = .7786                # charger origin height when it lies on the table
HOVER = np.array([0, 0, .08])
READY = np.array([0, 1.5, 1.3, -.9, 0, 0])
FINGERS = np.array([-.0013, .0285, -.004])                   # fingertip centre in the charger frame
_u, _, _v = np.linalg.svd(np.array([[1, 0, 0], [0, -.99, .14], [0, -.14, -.99]]))
FLAT = _u@_v                # hand in the charger frame when gripping straight down


def _chain():
    here, out = Path(__file__).resolve().parent, []
    num = lambda s: np.array([float(x) for x in s.split()])
    for j in ET.parse(here/'yam.urdf').getroot().findall('joint'):
        if j.get('type') == 'revolute':
            o, a = j.find('origin'), num(j.find('axis').get('xyz'))
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            out.append((num(o.get('xyz')), R.from_euler('xyz', num(o.get('rpy'))).as_matrix(), K, K@K))
    return out


CHAIN = _chain()


def fk(q, side):
    """Fingertip position, hand rotation (column 2 is the pointing direction) and joint positions."""
    p, a, joints = np.array([.305*(2*side-1), -.45, .765]), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]), []
    for x, (t, r, K, K2) in zip(q, CHAIN):
        p = p+a@t
        a = a@r@(np.eye(3)+np.sin(x)*K+(1-np.cos(x))*K2)
        joints.append(p)
    return p+a[:, 2]*.146773, a, np.array(joints)


def ik(p, A, side, seed):
    def error(x):
        tip, ori, _ = fk(x, side)
        return np.r_[tip-p, .05*(ori-A).ravel(), .0005*(x-seed)]
    r = least_squares(error, np.clip(seed, LOW+1e-6, HIGH-1e-6), bounds=(LOW, HIGH), max_nfev=80)
    tip, ori, _ = fk(r.x, side)
    return r.x, np.linalg.norm(tip-p)+.05*np.linalg.norm(ori-A)


def rotation(pose):
    return R.from_quat(np.roll(pose[3:], -1)).as_matrix()


def turn(axis, degrees):
    return R.from_euler(axis, degrees, degrees=True).as_matrix()


def path_ok(points, side, seed, floor=.045):
    """Follow (position, rotation) points in order. Returns the last joints, or None if out of reach or an arm joint nears the table."""
    q = seed
    for p, A in points:
        old = q
        q, e = ik(p, A, side, q)
        if e > .002:
            return None
        for s in (.25, .5, .75, 1.):
            if fk(old+s*(q-old), side)[2][3:, 2].min() < TABLE+floor:
                return None
    return q


class Retry(RuntimeError):
    """The attempt went wrong in a way the script can fix by starting over from the current state."""


class Demo:
    """Pass `home` and `last` (the previous joint command) to take over from a policy in the middle of an attempt."""

    def __init__(self, obs, rng, home=None, last=None):
        self.obs, self.rng = obs, rng
        self.takeover = home is not None
        self.home = np.array(obs['state'] if home is None else home, float)
        self.a = self.home.copy() if last is None else np.array(last, float)
        self.phase, self.info = 'start', {}
        self.side = int(obs['objects']['charger'][0] > 0)       # the nearer arm picks the charger

    def pose(self, name):
        return np.array(self.obs['objects'][name], float)

    def move(self, target, n=0):
        start, target = self.a.copy(), np.array(target, float)
        arm = np.abs(target-start)
        n = max(n, int(np.ceil(np.delete(arm, [6, 13]).max()/.024)), int(np.ceil(arm[[6, 13]].max()/.04)), 1)
        for s in np.arange(1, n+1)/n:
            self.a = start+(s*s*(3-2*s) if n > 12 else s)*(target-start)
            self.obs = yield self.a
        self.a = target

    def reach(self, side, p, A, grip, n=0):
        t = self.a.copy()
        t[7*side:7*side+6], e = ik(p, A, side, self.a[7*side:7*side+6])
        t[7*side+6] = grip
        if e > .012:
            raise RuntimeError(f'out of reach in {self.phase}: {1000*e:.1f} mm')
        yield from self.move(t, n)

    def options(self, strip):
        """Every way to grip and seat the charger, always in the same order, so similar scenes teach the same movement."""
        return [(k, yaw, flip, lean) for yaw in (0, 180) for flip in (0, 180) for lean in (20, 28, 36, 44) for k in (1, 0, 2)]

    def grip(self, option):
        _, yaw, flip, lean = option
        return turn('x', -lean)@FLAT@turn('z', flip)

    def seat(self, strip, option, z, wiggle=(0, 0)):
        B = rotation(strip)
        return strip[:3]+B@np.r_[np.add(OUTLETS[option[0]], wiggle), 0]+[0, 0, z], B@turn('z', option[1])@turn('x', 90)

    def choose(self, strip):
        charger = self.pose('charger')
        C, side = rotation(charger), self.side
        for option in self.options(strip):
            H = self.grip(option)
            A, tip = C@H, charger[:3]+C@FINGERS
            q = path_ok([(tip+HOVER, A)], side, READY)
            if q is None or path_ok([(tip, A)], side, q, .02) is None:
                continue
            points = []
            for z in (.13, .06, .015):
                p, G = self.seat(strip, option, z)
                points.append((p+G@FINGERS, G@H))
            if path_ok([(tip+[0, 0, .11], A)]+points, side, q) is not None:
                return option
        return None

    def pull(self):
        """The other arm drags the strip toward the arm that holds the charger, only as far as needed."""
        side, strip, charger = 1-self.side, self.pose('socket'), self.pose('charger')
        B, base = rotation(strip), .305*(2*self.side-1)
        way = np.sign(base-strip[0])
        goal = None
        for shift in np.arange(.05, .60, .05):
            x = strip[0]+way*shift
            if abs(x-charger[0]) < .17 or (x-base)*way > 0:
                break
            moved = strip.copy()
            moved[0] = x
            if self.choose(moved) is not None:
                again = goal is not None
                goal = moved
                if again:           # one step past the first reachable spot, because the strip can stop short
                    break
        if goal is None:
            raise RuntimeError('no reachable strip position')
        end = np.array([-way*np.sign(B[0, 0])*.058, 0, .010])       # hold the end away from the charger arm
        for k in range(10):
            lean, flip = (0, 15, -15, 30, -30)[k//2], (1, -1)[k % 2]
            x, z = flip*B[:, 1], -B[:, 2]
            A = np.stack([x, np.cross(z, x), z], 1)@turn('x', lean)
            here, there = strip[:3]+B@end, goal[:3]+B@end
            q = path_ok([(here+HOVER, A)], side, READY)
            if q is None or path_ok([(here, A), ((here+there)/2, A), (there, A), (there+HOVER, A)], side, q, .03) is None:
                continue
            self.phase = 'pull'
            ready = self.a.copy()
            ready[7*side:7*side+6] = READY
            yield from self.move(ready, 40)
            yield from self.reach(side, here+HOVER, A, OPEN)
            yield from self.reach(side, here, A, OPEN, 35)
            yield from self.reach(side, here, A, SHUT, 28)
            steps = max(3, int(np.ceil(np.linalg.norm(there-here)/.04)))
            for s in np.arange(1, steps+1)/steps:
                yield from self.reach(side, here+s*(there-here)+[0, 0, .002], A, SHUT, 9)
            yield from self.reach(side, there, A, OPEN, 28)
            yield from self.reach(side, there+HOVER, A, OPEN, 25)
            self.info['pulled'] = round(self.info.get('pulled', 0)+float(abs(self.pose('socket')[0]-strip[0])), 3)
            return
        raise RuntimeError('the other arm cannot pull the strip')

    def park(self):
        side = 1-self.side
        t = self.a.copy()
        t[7*side:7*side+7] = self.home[7*side:7*side+7]
        t[7*side] += .9 if side == 0 else -.9        # swing the idle arm away from the strip
        return t

    def hand(self, side):
        """Measured fingertip position and rotation."""
        return fk(self.obs['state'][7*side:7*side+6], side)[:2]

    def holding(self, side):
        c = self.pose('charger')
        near = np.linalg.norm(self.hand(side)[0]-c[:3]-rotation(c)@FINGERS) < .03
        return near and self.obs['state'][7*side+6] < .85 and self.a[7*side+6] < .7 and c[2] > REST+.012

    def clear(self, keep=None):
        """Open the hands and lift them off the table. The hand in `keep` is left alone."""
        for side in (0, 1):
            i = slice(7*side, 7*side+6)
            if side == keep or np.abs(self.a[i]-self.home[i]).max() < .15 and self.a[7*side+6] > .8:
                continue
            t = self.a.copy()
            t[7*side+6] = OPEN
            yield from self.move(t, 12)
            tip, A, _ = fk(self.a[i], side)
            for up in (max(.02, TABLE+.17-tip[2]), .08, .04):
                q, e = ik(tip+[0, 0, up], A, side, self.a[i])
                if e < .02:
                    t = self.a.copy()
                    t[i] = q
                    yield from self.move(t, 15)
                    break

    def held_option(self, side):
        """An outlet that can be reached with the grip the hand already has."""
        c, strip, q = self.pose('charger'), self.pose('socket'), self.a[7*side:7*side+6]
        C, (tip, A) = rotation(c), self.hand(side)
        off, H = C.T@(tip-c[:3]), C.T@A
        for option in self.options(strip):
            if option[2] or option[3] != 20:
                continue
            points = [(p+G@off, G@H) for p, G in (self.seat(strip, option, z) for z in (.13, .06, .015))]
            if path_ok(points, side, q) is not None:
                return option
        return None

    def put_down(self, side):
        """Lay a badly gripped charger flat on the table, away from the strip."""
        c, strip = self.pose('charger'), self.pose('socket')
        C, (tip, A) = rotation(c), self.hand(side)
        off, H = C.T@(tip-c[:3]), C.T@A
        x = C[:, 0].copy()
        x[2] = 0
        if np.linalg.norm(x) < .3:
            x = np.array([1., 0, 0])
        x /= np.linalg.norm(x)
        flat = np.stack([x, np.cross([0, 0, 1.], x), [0, 0, 1.]], 1)
        base = .305*(2*side-1)
        spots = [np.array(p) for p in [tuple(c[:2]), *((base+dx, y) for dx in (0, .08, -.08) for y in (-.20, -.15, -.25))]]
        self.phase = 'put_down'
        for s in sorted(spots, key=lambda p: np.linalg.norm(p-c[:2])):
            if np.hypot(*(s-strip[:2])) < .17 or not .08 < s[0]*(2*side-1) < .48 or not -.27 < s[1] < -.08:
                continue
            down = np.r_[s, REST+.002]+flat@off
            points = [(down+[0, 0, .06], flat@H), (down, flat@H)]
            if path_ok(points, side, self.a[7*side:7*side+6], .02) is None:
                continue
            for (p, G), n in zip(points, (40, 25)):
                yield from self.reach(side, p, G, SHUT, n)
            break
        yield from self.clear()

    def run(self):
        """Attempts until the charger is in. A miss, a drop or a failed insertion starts the next attempt from the current state."""
        self.info['tries'] = 0
        for n in range(4):
            self.info['tries'] = n+1
            try:
                yield from self.attempt(fresh=n == 0 and not self.takeover)
                return
            except Retry as e:
                self.info.setdefault('retries', []).append(str(e))
        raise RuntimeError('gave up: '+self.info['retries'][-1])

    def leave(self, side):
        self.phase = 'release'
        t = self.a.copy()
        t[7*side+6] = OPEN
        yield from self.move(t, 25)
        self.phase = 'retreat'
        hand, ori, _ = fk(self.a[7*side:7*side+6], side)
        yield from self.reach(side, hand-.07*ori[:, 2]+[0, 0, .01], ori, OPEN, 35)
        self.phase = 'home'
        yield from self.move(self.home, 60)
        for _ in range(60):
            self.obs = yield self.home

    def attempt(self, fresh):
        rng, held = self.rng, None
        if not fresh:
            self.phase = 'recover'
            held = next((s for s in (0, 1) if self.holding(s)), None)
            if self.obs['inserted']:
                near = [np.linalg.norm(self.hand(s)[0]-self.pose('charger')[:3]) for s in (0, 1)]
                if min(near) < .12:
                    yield from self.leave(int(np.argmin(near)))
                else:
                    yield from self.move(self.home, 60)
                    for _ in range(60):
                        self.obs = yield self.home
                return
            option = None if held is None else self.held_option(held)
            if held is not None and option is None:
                yield from self.put_down(held)
                held = None
                self.phase = 'recover'
            else:
                yield from self.clear(held)
            if held is None:
                c = self.pose('charger')
                if rotation(c)[2, 2] < .97 or abs(c[2]-REST) > .012:
                    raise RuntimeError('charger is not lying flat')
        if held is None:
            self.side = int(self.pose('charger')[0] > 0)
            yield from self.grasp(fresh)
        else:
            self.side = held
            self.info.update(outlet=option[0], kept_grip=True)
            self.option = option
            t = self.park()
            tip, A = self.hand(held)
            q, e = ik(tip+[0, 0, max(0, REST+.09-self.pose('charger')[2])], A, held, self.a[7*held:7*held+6])
            if e < .012:
                t[7*held:7*held+6] = q
            t[7*held+6] = SHUT
            yield from self.move(t, 30)
        yield from self.plug()

    def grasp(self, fresh):
        side, rng = self.side, self.rng
        for attempt in range(3):
            option = self.choose(self.pose('socket'))
            if option is not None:
                break
            if not fresh and attempt == 0:
                yield from self.move(self.home, 40)
            yield from self.pull()
            yield from self.move(self.park())
        else:
            raise RuntimeError('still out of reach after pulling')
        self.info.update(outlet=option[0], turned=option[1], lean=option[3])
        H = self.grip(option)
        self.phase = 'approach'
        t = self.park()
        t[7*side:7*side+6], t[7*side+6] = READY, OPEN
        yield from self.move(t, 40)
        charger = self.pose('charger')
        A = rotation(charger)@H
        tip = charger[:3]+rotation(charger)@FINGERS
        yield from self.reach(side, tip+HOVER*(.9+.2*rng.random()), A, OPEN)
        yield from self.reach(side, tip, A, OPEN, 35)
        self.phase = 'close'
        yield from self.reach(side, tip, A, SHUT, 28)
        self.phase = 'lift'
        yield from self.reach(side, tip+[0, 0, .10+.02*rng.random()], A, SHUT, 30)
        if self.pose('charger')[2] < charger[2]+.03:
            raise Retry('missed the charger')
        self.option = option

    def plug(self):
        side, option, fix = self.side, self.option, np.zeros(3)
        now = self.pose('charger')
        grip = rotation(now).T@(self.hand(side)[0]-now[:3])

        def servo(z, n, wiggle=(0, 0), learn=0.):
            """Aim using the measured grasp. `learn` integrates the remaining error while the charger is still in free air."""
            nonlocal fix
            now, i = self.pose('charger'), slice(7*side, 7*side+6)
            hand, ori, _ = fk(self.obs['state'][i], side)
            C = rotation(now)
            if np.linalg.norm(C.T@(hand-now[:3])-grip) > .025:
                raise Retry('dropped the charger')
            want, G = self.seat(self.pose('socket'), option, z, wiggle)
            yield from self.reach(side, want+fix+G@(C.T@(hand-now[:3])), G@(C.T@ori), SHUT, n)
            error = want-self.pose('charger')[:3]
            fix = np.clip(fix+learn*error, -.03, .03)
            return error

        self.phase = 'transport'
        yield from servo(.12, 60)
        self.phase = 'align'
        yield from servo(.07, 25, learn=.6)
        for _ in range(12):
            error = yield from servo(.048, 9, learn=.6)
            if np.abs(error[:2]).max() < .0006 and abs(error[2]) < .002:
                break
        self.info['aligned_mm'] = np.round(1000*error, 1).tolist()
        self.phase = 'insert'
        yield from servo(CONTACT+.003, 12)
        for k in range(40):
            # Press lightly and circle outward until the prongs drop in, then push down.
            depth = self.pose('charger')[2]-self.pose('socket')[2]
            entered = depth < CONTACT-.004
            r = 0 if entered else min(.0025, .00012*k)
            yield from servo(max(.014, depth-.010) if entered else CONTACT-.007, 7, (r*np.cos(1.9*k), r*np.sin(1.9*k)))
            if self.obs['inserted']:
                break
        else:
            yield from servo(.09, 25)
            raise Retry('did not go in')
        self.info['search'] = k
        yield from self.leave(side)


def lean_of(state, charger, side):
    """How far the hand leans toward the prongs: 0 is the flat grip that hits the table, about .6 is a 45 degree lean."""
    return float(-(rotation(np.asarray(charger, float))[:, 1]@fk(np.asarray(state)[7*side:7*side+6], side)[1][:, 2]))
