"""Load a saved actor, normalize deployment inputs and correct the first 25 predictions."""
from pathlib import Path
import numpy as np
import torch
from mrbc_train import Actor, inputs
from mrbc_data import LO, HI, ROOT, DATA


class Correction:
    def __init__(self,file,device='cpu'):
        self.device=device
        state=torch.load(file,map_location=device,weights_only=True)
        if state['checkpoint']!='final_command_torch/11000' or state['stride']!=25:
            raise ValueError('Wrong base or execution interval')
        self.net=Actor(state['kind']).to(device).eval()
        self.net.load_state_dict(state['net'])
        self.stats=state['stats']
        self.limits=state['limits']
        self.lo=torch.tensor(LO,device=device)
        self.hi=torch.tensor(HI,device=device)

    @torch.no_grad()
    def predict(self,state,previous,plan,vision=None):
        def tensor(a,shape):
            x=torch.as_tensor(a,dtype=torch.float32,device=self.device)
            if tuple(x.shape[1:])!=shape or not torch.isfinite(x).all():
                raise ValueError('Invalid input')
            return x
        p=tensor(plan,(50,14))
        b=p[:,:25].clamp(self.lo,self.hi)
        x=inputs(dict(state=tensor(state,(14,)),prev=tensor(previous,(14,)),pred=p,base=b))
        if vision is None:
            if self.net.kind!='v1':
                raise ValueError('Expected three 512-value frozen feature vectors concatenated')
            vision=torch.zeros(len(x),1536,device=self.device)
        v=tensor(vision,(1536,))
        if len(x)!=len(v):
            raise ValueError('Mismatched batch size')
        def norm(key,z):
            mu,sd=self.stats[key]
            return ((z-mu)/sd).clamp(-8,8)
        u=self.net(norm('x',x),norm('vision',v))
        return (b+self.limits*u).clamp(self.lo,self.hi),u


if __name__=='__main__':
    torch.set_num_threads(2)
    with np.load(DATA/'validation.npz') as data:
        a=[data[k] for k in ('state','prev','pred','vision')]
    for s in [42,43,44]:
        folder=ROOT/'results/mrbc_final'/f'seed{s}'
        for kind in ['v1','v2','v3']:
            model=Correction(folder/f'{kind}.pt')
            arr=a[:3] if kind=='v1' else a
            corrected,u=model.predict(*[x[:32] for x in arr])
            expected=np.load(folder/f'{kind}_validation.npy')[:32]
            err=np.abs(u.numpy()-expected)*model.limits.numpy()
            assert np.isfinite(err).all() and (corrected>=model.lo).all() and (corrected<=model.hi).all()
            print(s,kind,err.max(),err.mean())
            assert err.max()<.002

