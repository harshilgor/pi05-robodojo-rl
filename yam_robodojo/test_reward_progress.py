import unittest
import numpy as np
from reward_progress import score, positive

Q = [2**-.5, 2**-.5, 0, 0]   # local +Y points up
line = lambda a, b, n: list(np.linspace(a, b, n))


def c(x=0., z=0., g=1., d=0., ins=False, q=Q, **k):
    return dict(family='20', objects={'charger': [x, 0, z, *q], 'socket': [.392, -.007, 0, 1, 0, 0, 0]},
                hands=[[x+d, 0, z], [2, 2, 2]], state=[0]*6+[g]+[0]*6+[1],
                events={'inserted': ['charger'] if ins else []}, reason='running', **k)


def m(x=0., z=0., g=1., hand=None):
    o = {f'mug{i}': [0, .3*i, 0, 1, 0, 0, 0] for i in range(3)}
    o['mug0'] = [x, 0, z, 1, 0, 0, 0]
    o['cup_holder'] = [.4, 0, 0, 1, 0, 0, 0]
    return dict(family='05', objects=o, hands=[hand or [x, 0, z], [2, 2, 2]], state=[0]*6+[g]+[0]*6+[1],
                events={}, reason='running')


REACH = [c(d=d) for d in line(.3, 0, 50)]
LIFT = [c(z=z, g=.3) for z in line(0, .1, 50)]
CARRY = [c(x=x, z=.1, g=.3) for x in line(0, .4, 100)]
MREACH = [m(hand=[0, 0, h]) for h in line(.3, 0, 50)]
MCARRY = [m(z=z, g=.3) for z in line(0, .15, 50)]+[m(x=x, z=.15, g=.3) for x in line(0, .32, 100)]


class Charger(unittest.TestCase):
    def test_lowering_and_release_are_not_charged(self):
        for seat in (0, .02, .04, .06):
            low = [c(x=.4, z=z, g=.3) for z in line(.1, seat, 50)]
            seated = [c(x=.4, z=seat, g=.3, ins=True)]*25
            away = [c(x=.4, z=seat, g=1, d=d, ins=True) for d in line(0, .4, 50)]
            s = score(REACH+LIFT+CARRY+low+seated+away)
            self.assertGreater(s['net'], .5)
            self.assertGreater(np.diff(s['phi']).min(), -.02)

    def test_cycles_idle_and_regrasp(self):
        self.assertAlmostEqual(score([c()]*100)['net'], 0)
        self.assertFalse(positive(score([c()]*100)))
        once = REACH+LIFT+[c(z=.1, g=.3)]*50
        drop = [c()]*25+LIFT+[c(z=.1, g=.3)]*50
        self.assertAlmostEqual(score(once)['net'], score(once+drop*3)['net'], places=6)
        self.assertLess(score(once+[c()]*50)['net'], score(once)['net']-.1)

    def test_shortcuts(self):
        push = [c(x=x, d=.3) for x in line(0, .4, 100)]
        self.assertLessEqual(score([c(d=.3)]+push)['net'], 1e-9)
        slide = [c(x=x, g=.3) for x in line(0, .4, 100)]
        self.assertAlmostEqual(score([c(g=.3)]+slide)['peak']['carry'], 0)
        self.assertEqual(score(REACH+LIFT+CARRY+[c(x=.4, g=1)]*25)['peak']['insert'], 0)

    def test_outlet_not_strip_centre(self):
        seat = lambda x, y: [dict(c(x=.4, z=z, g=.3), objects={'charger': [x, y, z, *Q], 'socket': [.392, -.007, 0, 1, 0, 0, 0]},
                                  hands=[[x, y, z], [2, 2, 2]]) for z in line(.1, .024, 50)]
        at_outlet, between = score(REACH+LIFT+CARRY+seat(.4, 0)), score(REACH+LIFT+CARRY+seat(.381, 0))
        self.assertGreater(at_outlet['peak']['insert'], .08)
        self.assertEqual(between['peak']['insert'], 0)
        self.assertGreater(at_outlet['net'], between['net']+.1)

    def test_native_outcome_dominates(self):
        self.assertGreater(score([c(), c(success=True)])['net'], .9)
        self.assertLess(score([c()]*30+[dict(c(), reason='native_failure')])['net'], -.9)


class Mugs(unittest.TestCase):
    def test_release_beats_holding(self):
        away = [m(x=.32, z=.15, hand=[.32-k, 0, .15]) for k in line(0, .3, 100)]
        hang = score(MREACH+MCARRY+away)
        hold = score(MREACH+MCARRY+[m(x=.32, z=.15, g=.3)]*100)
        self.assertGreater(hang['net'], hold['net']+.03)
        self.assertGreater(np.diff(hang['phi']).min(), -.02)

    def test_fall_is_a_loss(self):
        fall = [m(x=.32, z=max(0, .15-.02*i), hand=[.32, 0, .15+.004*i]) for i in range(100)]
        s = score(MREACH+MCARRY+fall)
        self.assertEqual(s['peak']['hung'], 0)
        self.assertLess(s['net'], score(MREACH+MCARRY)['net'])


if __name__ == '__main__':
    unittest.main()
