import unittest
from reward_climb import score,positive,paired_result

def frame(d=.3,x=0,z=0,closed=False,insert=False):
    return dict(family='20',objects={'charger':[x,0,z],'socket':[.4,0,0]},
        hands=[[d,0,z],[2,2,2]],state=[0]*6+[0 if closed else 1]+[0]*6+[1],
        events={'inserted':['charger'] if insert else []},reason='running')

class RewardClimb(unittest.TestCase):
    def test_dense(self):
        f=frame()
        self.assertGreater(score([f]+[frame(.28)]*25)['net'],0)
        self.assertEqual(score([f]*51)['net'],0)
        self.assertFalse(positive(score([f]+[frame(.25)]*4)))

    def test_shortcuts(self):
        far,near=frame(),frame(.03)
        self.assertLessEqual(score([far]+[near]*25+[far]*25)['net'],1e-10)
        s=score([far]+[near]*25+[far]*25+[near]*25)
        self.assertAlmostEqual(s['chunks'][-1]['immediate'],0)
        self.assertFalse(positive(s))
        self.assertEqual(score([far]+[frame(.3,.3)]*25)['net'],0)
        self.assertEqual(score([far]+[frame(.3,0,0,True)]*25)['net'],0)

    def test_lift(self):
        near=frame(.02)
        raised=frame(.02,z=.06,closed=True)
        self.assertEqual(score([near]+[frame(.02,z=.06)]*25)['peak']['lift'],0)
        self.assertGreater(score([near]+[raised]*25)['net'],.1)
        self.assertLessEqual(score([near]+[raised]*25+[near]*25)['net'],0)
        self.assertEqual(score([near]+[raised]*50,25)['net'],0)
        self.assertFalse(positive(score([near]+[raised]*25,20)))

    def test_outcome(self):
        near=frame(.02)
        s=score([near,dict(near,success=True)])
        self.assertEqual(s['net'],1.)
        failure=score([near,dict(near,reason='native_failure')])
        self.assertEqual(failure['net'],-1.)
        self.assertEqual(paired_result([(failure,s,False)]),'unmatched')
        self.assertEqual(paired_result([(s,s,True)]),'retain_teacher')

