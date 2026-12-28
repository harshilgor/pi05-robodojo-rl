import unittest
import json
import numpy as np
import torch
from hybrid_data import OUT, privileged, context
from hybrid_flow import masked_flow
from hybrid_train import eligible, observed
from practice_core import milestone
from explore import perturb
from yam_domain import exploration_plan

class TestHybrid(unittest.TestCase):
    def test_domain(self):
        with self.assertRaises(ValueError):exploration_plan('hang_mugs',10,0,'hang')
        with self.assertRaises(ValueError):exploration_plan('hang_mugs',22,0,'hang the blue mug')
        d=exploration_plan('press_by_number',22,7,'press')
        self.assertFalse(d['colors'])
        self.assertEqual(exploration_plan('press_by_number',22,7,'press'),d)

    def test_perturbation(self):
        x=np.zeros((50,14))
        a,_=perturb(x,3)
        np.testing.assert_allclose(a[[0,24]],0,atol=1e-7)
        self.assertLessEqual(abs(a).max(),.025)
        self.assertFalse(a[25:].any())
        self.assertFalse(x.any())
        np.testing.assert_array_equal(a,perturb(x,3)[0])

    def test_masked(self):
        loss=torch.ones(2,50,14,requires_grad=True)
        out=masked_flow(loss,torch.tensor([1,25]),torch.tensor([1.,2.]))
        self.assertEqual(out.item(),1.5)
        out.backward()
        self.assertFalse(loss.grad[0,1:].any())
        self.assertFalse(loss.grad[1,25:].any())

    def test_no_leakage(self):
        with self.assertRaises(ValueError):eligible({'actions':[]})
        f=dict(hands=[[0,0,0],[1,1,1]],objects={'charger':[0,0,0,1,0,0,0]},events={})
        a=privileged(f)
        np.testing.assert_array_equal(a,privileged(dict(f,reward=200,success=True,terminated=True)))
        self.assertEqual(len(context('20','test')),266)

    def test_curriculum(self):
        self.assertEqual(milestone([dict(family='13',remaining=3)]*9+[dict(remaining=2)]),1)
        self.assertEqual(milestone([dict(family='35')]*9+[dict(events=dict(lifted=[],pushed=['cube0']))]),1)

    @unittest.skipUnless((OUT/'all10_asymmetric/networks.pt').exists(),'requires experiment output')
    def test_round_trip(self):
        from hybrid_train import tower
        ck=torch.load(OUT/'all10_asymmetric/networks.pt',weights_only=True,map_location='cpu')
        with np.load(OUT/'sim.npz') as d:
            obs=observed(*(torch.tensor(d[k][:2],dtype=torch.float32) for k in ('state','vision','history','context')),ck['stats'])
            actor=tower(obs.size(1),768,350,3)
            actor.load_state_dict(ck['actor'])
            y=actor(obs)
            self.assertEqual(y.shape,(2,350))
            self.assertTrue(torch.isfinite(y).all())
            with np.load(OUT/'all10_asymmetric/scores.npz') as s:
                for i in range(10):
                    a=d['task']==i
                    train=set(d['layout'][a&s['eligible']])
                    val=set(d['layout'][a&~s['eligible']])
                    self.assertTrue(train and val and not train.intersection(val))

