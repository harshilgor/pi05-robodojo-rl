import unittest
from pathlib import Path
import tempfile
import torch
import numpy as np
from mrbc_train import Actor,inputs,fit,loss,balanced,LO,HI


def fake(dev='cpu'):
    n=100
    d=dict(state=torch.rand(n,14),prev=torch.rand(n,14),pred=torch.rand(n,50,14),
           vision=torch.randn(n,1536),task=torch.arange(n)//10,episode=torch.arange(n),
           mask=torch.arange(25)[None,:].expand(n,25)<23,lo=torch.tensor(LO),hi=torch.tensor(HI))
    d['base']=d['pred'][:,:25].clamp(d['lo'],d['hi'])
    d['expert']=d['base']+.01
    d['residual']=d['expert']-d['base']
    d['x']=inputs(d)
    return {k:v.to(dev) for k,v in d.items()}


class TestMRBC(unittest.TestCase):
    def test_mask_and_inputs(self):
        torch.set_num_threads(2)
        d=fake()
        a=Actor('v1')
        idx=torch.arange(100)
        l=torch.ones(14)
        ref=loss(a,d,idx,l)
        d['expert'][:,23:]=1e5
        torch.testing.assert_close(ref,loss(a,d,idx,l))
        torch.testing.assert_close(inputs(d),d['x'])
        for kind in ('v1','v2','v3'):
            u=Actor(kind)(d['x'],d['vision'])
            self.assertEqual(u.shape,(100,25,14))
            self.assertEqual(u.abs().max().item(),0)
        for row in balanced(d)(np.random.default_rng(3),4):
            self.assertTrue(torch.all(d['task'][row].bincount()==10))

    def test_fit(self):
        torch.set_num_threads(2)
        dev='cuda' if torch.cuda.is_available() else 'cpu'
        with tempfile.TemporaryDirectory() as tmp:
            fit(fake(dev),fake(dev),torch.ones(14,device=dev)*.1,Path(tmp),2,42,['v1','v2','v3'])
            for kind in ('v1','v2','v3'):
                u=np.load(Path(tmp)/f'{kind}_validation.npy')
                self.assertTrue(np.isfinite(u).all() and 0<np.abs(u).max()<=1)
