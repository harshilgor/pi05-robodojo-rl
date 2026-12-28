"""Shared supervised residual policies. No test data or simulator state in fitting."""
import argparse
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mrbc_data import ROOT, DATA, LO, HI, JOINT, GRIP, csvsave


def inputs(d):
    # Only current proprioception and frozen plan. No future measured states.
    p=d['pred']
    rep=lambda z:z[:,None,:].expand(-1,25,-1)
    plan=d['base']
    return torch.cat([rep(d['state']),rep(d['prev']),plan,p[:,5:30],
                      plan-rep(d['prev']),p[:,5:30]-plan],dim=-1)


class Actor(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='v1':
            self.head=nn.Sequential(nn.Linear(84,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,14))
        else:
            self.project=nn.Sequential(nn.Linear(1536,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.1))
            if kind=='v2':
                self.head=nn.Sequential(nn.Linear(276,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,14))
            elif kind=='v3':
                self.position=nn.Parameter(.01*torch.randn(1,25,192))
                self.embed=nn.Linear(84,192)
                block=nn.TransformerEncoderLayer(192,6,768,.1,'gelu',batch_first=True,norm_first=True)
                self.encoder=nn.TransformerEncoder(block,3,enable_nested_tensor=False)
                self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,14))
            else:
                raise ValueError(kind)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,v):
        if self.kind=='v2':
            x=torch.cat([x,self.project(v)[:,None].expand(-1,25,-1)],-1)
        if self.kind=='v3':
            x=self.encoder(self.embed(x)+self.position+self.project(v)[:,None])
        return self.head(x).tanh()


def load(path,dev):
    with np.load(path) as f:
        d={k:torch.as_tensor(f[k],device=dev) for k in
           ('state','prev','pred','base','expert','vision','mask','task','episode','residual')}
    d['x']=inputs(d)
    d['vision']=d['vision'].float()
    return d


def standardize(train,val):
    stats={}
    for key in ('x','vision'):
        a=train[key]
        if key=='x': a=a[train['mask']]
        std,mu=torch.std_mean(a,dim=0)
        std=std.clamp_min(1e-5)
        stats[key]=(mu.cpu(),std.cpu())
        for d in (train,val):
            d[key]=((d[key]-mu)/std).clamp(-8,8)
    return stats


def apply_delta(d,u,limits):
    return (d['base']+u*limits).clamp(d['lo'],d['hi'])


def metrics(d,u,limits,model):
    a=apply_delta(d,u,limits)
    e=(a-d['expert']).abs()
    def avg(x,m):
        return (x*m).sum()/m.sum().clamp_min(1)
    values=[]
    for task in range(10):
        m=d['mask'] & (d['task']==task)[:,None]
        smooth=m[:,1:] & m[:,:-1]
        values.append(torch.stack([avg(e[:,:,JOINT].mean(-1),m),avg(e[:,:,GRIP].mean(-1),m),
            avg(e.square().mean(-1),m).sqrt(),avg((u.abs()>=.999).float().mean(-1),m),
            avg(u.abs().mean(-1),m),avg(a[:,:,JOINT].diff(dim=1).abs().mean(-1),smooth),
            avg(a[:,:,JOINT].diff(n=3,dim=1).abs().mean(-1),m[:,3:]),
            avg(((a[:,:,GRIP]>.5)!=(d['expert'][:,:,GRIP]>.5)).float().mean(-1),m)]))
    return [dict(model=model,task=t,joint=j,grip=g,rmse=r,saturation=s,magnitude=b,
                 joint_step=h,third_difference=z,grip_side_error=c)
            for t,(j,g,r,s,b,h,z,c) in enumerate(torch.stack(values).cpu().tolist())]


def score(rows,baseline):
    return np.mean([.5*(r['joint']/b['joint']+r['grip']/b['grip']) for r,b in zip(rows,baseline)])


def balanced(d):
    # Equal family counts, then uniform episode and uniform window within episode.
    ids=d['episode'].cpu().numpy()
    task=d['task'].cpu().numpy()
    pool=[]
    for t in range(10):
        groups=[np.where(ids==ep)[0] for ep in np.unique(ids[task==t])]
        assert groups
        pool.append(groups)
    def sample(rng,n):
        idx=[]
        for groups in pool:
            choice=rng.integers(len(groups),size=n*10)
            start=np.array([g[0] for g in groups])[choice]
            length=np.array([len(g) for g in groups])[choice]
            idx.append((start+rng.integers(length)).reshape(n,10))
        return torch.as_tensor(np.concatenate(idx,1),device=d['x'].device)
    return sample


@torch.no_grad()
def infer(net,d):
    net.eval()
    return torch.cat([net(x,v) for x,v in zip(d['x'].split(256),d['vision'].split(256))])


def loss(net,d,idx,limits):
    mask=d['mask'][idx]
    base=d['base'][idx]
    u=net(d['x'][idx],d['vision'][idx])
    err=((base+u*limits).clamp(d['lo'],d['hi'])-d['expert'][idx])/limits
    per=F.smooth_l1_loss(err,torch.zeros_like(err),reduction='none')
    imitation=.5*(per[:,:,JOINT].mean(-1)+per[:,:,GRIP].mean(-1))
    penalty=.025*u.square().mean(-1)
    jitter=.01*u[:,:,JOINT].diff(dim=1).square().mean(-1)
    return (((imitation+penalty)*mask).sum()+(jitter*mask[:,1:]).sum())/mask.sum()

def fit(train,val,limits,out,epochs,seed,kinds):
    sampler=balanced(train)
    stats=standardize(train,val)
    dev=train['x'].device
    torch.set_float32_matmul_precision('high')
    results=[]
    logs=[]
    def add(name,u):
        rows=metrics(val,u,limits,name)
        results.extend(rows)
        return rows
    baseline=add('base',torch.zeros_like(val['base']))
    tr=train['mask']
    y=train['residual'][tr]/limits
    add('mean',y.mean(0).clamp(-1,1).expand_as(val['base']))
    X=train['x'][tr]
    reg=1e-3*len(X)*torch.eye(X.size(-1),device=dev)
    weights=torch.linalg.solve(X.T@X+reg,X.T@(y-y.mean(0)))
    add('ridge',(val['x']@weights+y.mean(0)).clamp(-1,1))
    torch.save(dict(stats=stats,weight=weights.cpu(),mean=y.mean(0).cpu(),limits=limits.cpu()),out/'ridge.pt')
    del X,y
    csvsave(out/'scores.csv',results)
    for kind in kinds:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=Actor(kind).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001,fused=dev.type=='cuda')
        best=float('inf')
        file=out/f'{kind}.pt'
        for epoch in range(1,epochs+1):
            net.train()
            total=torch.zeros((),device=dev)
            start=time.perf_counter()
            batches=sampler(rng,math.ceil(len(train['x'])/100))
            for idx in batches:
                opt.zero_grad(set_to_none=True)
                obj=loss(net,train,idx,limits)
                obj.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total+=obj.detach()
            u=infer(net,val)
            rows=metrics(val,u,limits,kind)
            current=float(score(rows,baseline))
            if not np.isfinite(current): raise FloatingPointError(kind)
            logs.append(dict(kind=kind,epoch=epoch,loss=total.item()/len(batches),validation_ratio=current,
                seconds=time.perf_counter()-start,mean_saturation=np.mean([r['saturation'] for r in rows])))
            print(seed,kind,epoch,round(current,5),flush=True)
            csvsave(out/'curves.csv',logs)
            if current<best:
                best=current
                best_epoch=epoch
                torch.save(dict(kind=kind,net=net.state_dict(),stats=stats,limits=limits.cpu(),seed=seed,epoch=epoch,
                                checkpoint='final_command_torch/11000',stride=25),file)
            if epoch-best_epoch>=5: break
        net.load_state_dict(torch.load(file,weights_only=True,map_location=dev)['net'])
        u=infer(net,val)
        add(kind,u)
        np.save(out/f'{kind}_validation.npy',u.cpu().numpy())
        csvsave(out/'scores.csv',results)
        with torch.no_grad():
            x,v=val['x'][:1],val['vision'][:1]
            for _ in range(20): net(x,v)
            if dev.type=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(200): net(x,v)
            if dev.type=='cuda': torch.cuda.synchronize()
            latency=(time.perf_counter()-start)*5
        (out/f'{kind}.json').write_text(json.dumps(dict(epoch=best_epoch,score=best,
            parameters=sum(p.numel() for p in net.parameters()),mean_forward_ms=latency)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--kinds',nargs='+',default=['v1','v2','v3'])
    args=ap.parse_args()
    torch.set_num_threads(2)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out=ROOT/'results/mrbc_final'/f'seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    train,val=[load(DATA/f'{k}.npz',dev) for k in ('train','validation')]
    for d in (train,val):
        d.update(lo=torch.tensor(LO,device=dev),hi=torch.tensor(HI,device=dev))
    fit(train,val,torch.tensor(np.load(DATA/'limits.npy'),device=dev),out,args.epochs,args.seed,args.kinds)

