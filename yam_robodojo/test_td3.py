import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from td3 import Config, TD3
from train_td3 import rollout


class Dummy:
    gamma=.997

    def reset(self,seed,options):
        self.t=0
        return dict(state=np.zeros(14,np.float32)),{}

    def step(self,a):
        self.t+=1
        return (dict(state=a),float(a[0]),False,self.t==40,
                dict(applied_action=a,reason='timeout',success=False,reward_detail=dict(potential={})))


class TestTD3(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.agent=TD3([-1]*14,[1]*14,Config(capacity=32,batch=8,warmup=8))

    def test_commands_and_backups(self):
        a=self.agent
        x=torch.zeros(8,56)
        x[:,28:42]=2
        self.assertTrue(torch.equal(a.act(x,'base'),a.act(x,'eval')))
        with torch.no_grad():
            for net,value in [(a.target.q1,3),(a.target.q2,2)]:
                net[-1].weight.zero_()
                net[-1].bias.fill_(value)
        r=torch.ones(8,1)
        self.assertTrue(torch.equal(a.backup(r,x,r),r))
        torch.testing.assert_close(a.backup(r,x,0*r),r+2*.997)
        self.assertTrue((a.act(x,'train')<=1).all())

    def test_delay_smoothing_and_resume(self):
        a=self.agent
        for i in range(8):
            a.replay.add(torch.ones(56)*.1,torch.zeros(14),i*.02,torch.zeros(56),False,True)
        before=a.net.actor[-1].weight.detach().clone()
        self.assertNotIn('actor_loss',a.update())
        self.assertTrue(torch.equal(before,a.net.actor[-1].weight))
        self.assertIn('actor_loss',a.update())
        self.assertFalse(torch.equal(before,a.net.actor[-1].weight))
        torch.testing.assert_close(a.target.actor[-1].weight,.005*a.net.actor[-1].weight)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'agent.pt'
            a.save(file,{'task':'charger'})
            result=a.update()
            with self.assertRaises(ValueError):
                a.load(file,{})
            a.load(file,{'task':'charger'})
            self.assertEqual(result,a.update())

    def test_replans_timeout_and_eval(self):
        a=self.agent
        calls=[]
        def plan(obs,prev,seed):
            np.testing.assert_array_equal(obs['state'],prev)
            calls.append(seed)
            return np.full((50,14),len(calls)*.1)
        logs=[]
        rollout(Dummy(),a,plan,20,'train',2,20,40,logs.append)
        self.assertEqual(calls,[200000,200020,200040])
        self.assertEqual(len(a.replay),32)
        self.assertEqual(a.updates,33)
        row=a.replay.rows[39%32]
        self.assertEqual(row[-2:].tolist(),[0.,1.])
        self.assertAlmostEqual(row[71+28].item(),.3)
        for mode in ('base','eval'):
            rollout(Dummy(),a,plan,0,mode,2,20,2,logs.append)
        self.assertEqual(a.replay.count,40)
        self.assertEqual(a.updates,33)
        with self.assertRaises(ValueError):
            rollout(Dummy(),a,plan,0,'train',2,20,40,logs.append)

