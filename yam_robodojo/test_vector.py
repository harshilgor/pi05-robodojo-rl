import unittest
import numpy as np
import torch
from types import SimpleNamespace
from vector_policy import predict_group
from skill_trace import observe

class Pre:
    def __call__(self,item):return item['state'][0]
    def restore_actions(self,a,state,previous):return a[:,:14]+np.asarray(previous)

class TestVector(unittest.TestCase):
    def test_noise_and_routing(self):
        model=SimpleNamespace(sample_actions=lambda device,obs,noise:noise+obs[:,None,None])
        policy=SimpleNamespace(preprocess=Pre(),device='cpu',model=model,horizon=50)
        def batch(items,fn,device):return torch.stack([fn(i) for i in items]),torch.zeros(len(items),50,32)
        req=[dict(state=[float(i)]*14,previous_action=[.01*i]*14,seed=124+i,images={},instruction='pick') for i in range(3)]
        run=lambda rs:predict_group(policy,rs,batch,None)
        y=run(req)
        for i in range(3):np.testing.assert_allclose(y[i],run([req[i]])[0])
        np.testing.assert_allclose(y[[2,0]],run([req[2],req[0]]))
        with self.assertRaises(ValueError):run([])
    def test_pose_isolation(self):
        rm=SimpleNamespace(robot_list=[0,1],get_real_endpose=lambda *a,**k:[[i,0,0,1,0,0,0] for i in range(3)])
        layout=SimpleNamespace(get_instance_pose=lambda label,env_idx:([env_idx,0,0],[1,0,0,0]))
        sim=SimpleNamespace(robot_manager=rm,reward_manager=SimpleNamespace(func_parser=SimpleNamespace(layout_manager=layout)))
        for i in range(3):
            r=observe(sim,'05',['mug0'],i)
            self.assertEqual(r['hands'][1][0],i)
            self.assertEqual(r['objects']['mug0'][0],i)

