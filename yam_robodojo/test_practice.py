import unittest
from copy import deepcopy
from practice_core import plan,candidates,milestone,matches

class Practice(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(step=i,task='plug_in_charger',family='20',layout=20,
            objects=dict(charger=[0,0,.08 if i else 0,1,0,0,0],socket=[.4,0,0,1,0,0,0]),
            hands=[[0,0,.08],[1,1,1]],state=[0.]*14) for i in range(30)]

    def test_handoff(self):
        self.assertEqual(milestone(self.rows),2)
        ref=deepcopy(self.rows[-1])
        self.assertTrue(matches(self.rows,ref))
        ref['objects']['charger'][0]=.01
        self.assertFalse(matches(self.rows,ref))
        self.rows[-1]['hands'][0]=[1,1,1]
        self.assertEqual(milestone(self.rows),0)

    def test_scheduler(self):
        bank=candidates(self.rows,0)
        self.assertEqual(bank[0]['step'],25)
        self.assertEqual(plan([],bank,[20],1)['level'],2)
        self.assertEqual(plan([],bank,[20],3)['level'],0)
        hist=[dict(source='0-25',success=True)]*2
        self.assertEqual(plan(hist,bank,[20],2)['level'],0)
        with self.assertRaises(ValueError): plan([],bank,[0,1,10],1)
        bank[0]['invalid']=True
        self.assertEqual(plan([],bank,[0,20],1)['layout'],20)

