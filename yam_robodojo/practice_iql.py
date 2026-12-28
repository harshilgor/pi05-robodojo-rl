"""Standalone instruction-ID and proprioception IQL for audited action chunks."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from torch import nn

def mlp(n,m):
    return nn.Sequential(nn.Linear(n,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,m))

def fit(roots,out,epochs,resume=None):
    torch.manual_seed(11)
    torch.set_num_threads(3)
    records={}
    for root in roots:
        for f in sorted(root.glob('*.npz')):
            with np.load(f,allow_pickle=False) as z:
                d=dict(z)
            assert str(d['checkpoint']).endswith('/11000') and int(d['layout'])>=20
            key=(str(d['task']),int(d['episode']))
            if key in records: raise ValueError(f'Duplicate episode {key}')
            records[key]=d
    if not records: raise ValueError('Empty replay')
    ids=sorted(set((t,str(d['instruction'])) for (t,_),d in records.items()))
    cat=lambda k:torch.tensor(np.concatenate([d[k] for d in records.values()]),dtype=torch.float32)
    context=torch.cat([torch.eye(len(ids))[ids.index((t,str(d['instruction'])))].expand(len(d['reward']),-1)
                       for (t,_),d in records.items()])
    a,mask=cat('actions'),cat('mask').bool()
    assert mask[:,0].all() and not (mask[:,1:] & ~mask[:,:-1]).any()
    count=mask.sum(1)
    s=torch.cat([cat('state'),cat('previous')],1)
    nxt=torch.cat([cat('next_state'),a[torch.arange(len(s)),count-1]],1)
    sm,sd=s.mean(0),s.std(0,unbiased=False).clamp_min(.02)
    am,ad=a[mask].mean(0),a[mask].std(0,unbiased=False).clamp_min(.02)
    x=torch.cat([(s-sm)/sd,context],1)
    y=torch.cat([(nxt-sm)/sd,context],1)
    actions=((a-am)/ad)*mask.unsqueeze(-1)
    xa=torch.cat([x,actions.flatten(1),mask.float()],1)
    reward,discount=cat('reward')[:,None],cat('discount')[:,None]
    assert (discount[cat('terminated').bool()]==0).all()
    assert all(torch.isfinite(z).all() for z in (x,y,xa,reward,discount))
    q=nn.ModuleList([mlp(xa.size(1),1) for _ in range(2)])
    target=copy.deepcopy(q).requires_grad_(False)
    v,actor=mlp(x.size(1),1),mlp(x.size(1),350)
    opt=torch.optim.AdamW([*q.parameters(),*v.parameters(),*actor.parameters()],lr=.0003)
    start=0
    if resume:
        old=torch.load(resume,weights_only=True,map_location='cpu')
        assert ids==old['meta']['contexts']
        for u,b in zip((sm,sd,am,ad),old['normalization']): torch.testing.assert_close(u,b)
        for net,k in zip((q,target,v,actor),('critics','target','value','actor')):
            net.load_state_dict(old[k])
        opt.load_state_dict(old['optimizer'])
        actor.requires_grad_(False)
        start=old['meta']['epochs']
        assert epochs>start
        for _ in range(start): torch.randperm(len(x))
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(contexts=ids,episodes=[dict(task=t,episode=e,layout=int(d['layout']),source=str(d['source']),
          actions=int(d['mask'].sum())) for (t,e),d in records.items()],chunks=len(s),actions=int(count.sum()),
          seed=11,epochs=epochs,expectile=.7,inverse_temperature=3.,ema=.005,inputs='state, previous command, task/instruction ID')
    if resume:
        assert meta['episodes']==old['meta']['episodes']
        meta.update(frozen_actor_from=str(resume),actor_epochs=start)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(len(records),len(s),int(count.sum()),flush=True)
    with (out/'train.jsonl').open('w') as log:
        for epoch in range(start,epochs):
            stats=[]
            for i in torch.randperm(len(x)).split(64):
                with torch.no_grad():
                    best=torch.minimum(target[0](xa[i]),target[1](xa[i]))
                    boot=reward[i]+discount[i]*v(y[i])
                diff=best-v(x[i])
                value=(torch.where(diff>0,.7,.3)*diff.square()).mean()
                critic=sum((f(xa[i])-boot).square().mean() for f in q)
                w=(3*diff.detach()).exp().clamp(max=100)
                error=(actor(x[i]).reshape(-1,25,14)-actions[i]).square().mean(-1)
                policy=(w[:,0]*(error*mask[i]).sum(1)/count[i]).mean()
                opt.zero_grad()
                (critic+value+policy).backward()
                for model in (q,v,actor):
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for b,c in zip(target.parameters(),q.parameters()): b.lerp_(c,.005)
                stats.append([z.item() for z in (critic,value,policy,w.mean())])
            row=dict(epoch=epoch+1,**dict(zip(['q','v','actor','mean_weight'],np.mean(stats,0).tolist())))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if (epoch+1)%10==0: print(row,flush=True)
    torch.save(dict(actor=actor.state_dict(),critics=q.state_dict(),target=target.state_dict(),
        value=v.state_dict(),optimizer=opt.state_dict(),normalization=(sm,sd,am,ad),meta=meta),out/'iql.pt')
    saved=torch.load(out/'iql.pt',weights_only=True)
    assert all(torch.isfinite(t).all() for k in ('actor','critics','value') for t in saved[k].values())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('roots',type=Path,nargs='+')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--critics-only-from',type=Path)
    args=p.parse_args()
    fit(args.roots,args.out,args.epochs,args.critics_only_from)

