"""Large asymmetric IQL. Critics train exclusively on reward-bearing simulator transitions."""
import argparse,json,copy
import numpy as np
import torch
from torch import nn
from hybrid_data import OUT,FAMILIES,TASKS

def tower(n,w,out,depth):
    layers=[nn.Linear(n,w),nn.LayerNorm(w),nn.SiLU()]
    for _ in range(depth-1):
        layers.extend([nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU()])
    head=nn.Linear(w,out)
    nn.init.normal_(head.weight,std=.001)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers,head)

def eligible(data):
    if 'reward' not in data or 'priv' not in data: raise ValueError('Critic requires scored simulation')
    train=~data['holdout']
    assert np.isfinite(data['reward']).all()
    assert set(data['task'][train])==set(range(10))
    return train

def observed(state,vision,history,context,stats):
    def norm(x,k):
        mu,sd=stats[k]
        return ((x-mu)/sd).clamp(-6,6)
    return torch.cat([norm(state,'state'),norm(vision,'vision'),norm(history,'vision'),context],1)

def draw(task,valid,n,rng):
    groups=[np.flatnonzero((task==k)&valid) for k in np.unique(task[valid])]
    if not groups: raise ValueError('empty group')
    return np.array([rng.choice(groups[k]) for k in rng.integers(len(groups),size=n)])

def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    rng=np.random.default_rng(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dest=OUT/args.name
    dest.mkdir(exist_ok=False)
    def tensor(a):return torch.as_tensor(a,device=device,dtype=torch.float32)
    with np.load(OUT/'sim.npz') as z: sim=dict(z)
    with np.load(OUT/'human.npz') as z: demo=dict(z)
    if args.extended_split:
        # Charger and tubes have only one new exploratory layout, mugs have 22/23.
        sim['holdout'] |= np.isin(sim['task'],[1,4,5]) & (sim['layout']==23)
    keep=eligible(sim)
    indexes=np.flatnonzero(keep)
    stats={}
    for k in ('vision','state','actions','priv'):
        a=tensor(sim[k][keep])
        if k=='actions': a=a[torch.tensor(sim['mask'][keep],device=device)]
        stats[k]=(a.mean(0),a.std(0,unbiased=False).clamp_min(.05 if k=='vision' else .02))
    def prep(d):
        x=observed(*(tensor(d[k]) for k in ('state','vision','history','context')),stats)
        mask=tensor(d['mask'])
        mu,sd=stats['actions']
        a=(tensor(d['actions'])-mu)/sd*mask[:,:,None]
        return x,a,mask
    x,a,m=prep(sim)
    hx,ha,hm=prep(demo)
    nx=observed(*(tensor(sim[k]) for k in ('next_state','next_vision','vision','context')),stats)
    def critic_input(obs,key):
        mu,sd=stats['priv']
        priv=((tensor(sim[key])-mu)/sd).clamp(-6,6)
        if args.mode!='asymmetric':priv=torch.zeros_like(priv)
        if args.mode=='state':
            obs=obs.clone()
            obs[:,28:28+3072]=0
        return torch.cat([obs,priv],1)
    z,nz=critic_input(x,'priv'),critic_input(nx,'next_priv')
    za=torch.cat([z,a.flatten(1),m],1)
    reward,discount=(tensor(sim[k])[:,None] for k in ('reward','discount'))
    q=nn.ModuleList([tower(za.shape[1],args.width,1,5) for _ in range(2)]).to(device)
    target=copy.deepcopy(q).requires_grad_(False)
    v=tower(z.shape[1],args.width,1,5).to(device)
    actor=tower(x.shape[1],768,350,3).to(device)
    params=list(q.parameters())+list(v.parameters())
    opt=torch.optim.AdamW(params,lr=3e-5,weight_decay=.01)
    actopt=torch.optim.AdamW(actor.parameters(),lr=.0002)
    meta=dict(config=vars(args),device=device,critic_parameters=sum(p.numel() for p in params),
        critic_chunks=len(indexes),holdout=int((~keep).sum()),human_chunks=len(hx),actor_inputs=x.shape[1],
        privileged_dim=sim['priv'].shape[1],objectives=['expectile value','discounted twin Q','masked weighted imitation'])
    print(meta,flush=True)
    def minimum(batch):return torch.minimum(target[0](batch),target[1](batch))
    def perform(optimizer,loss,parameters):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
    with (dest/'log.jsonl').open('w') as log:
        for epoch in range(args.epochs):
            losses=[]
            for i in np.array_split(rng.permutation(indexes),int(np.ceil(len(indexes)/128))):
                with torch.no_grad():
                    td=reward[i]+discount[i]*v(nz[i])
                    ref=minimum(za[i])
                diff=ref-v(z[i])
                vl=(torch.where(diff>0,.7,.3)*diff.square()).mean()
                ql=sum((net(za[i])-td).square().mean() for net in q)
                perform(opt,ql+vl,params)
                with torch.no_grad():
                    for b,c in zip(target.parameters(),q.parameters()): b.lerp_(c,.005)
                # 50% human, 30% frozen policy, 20% exploration. Balance tasks inside each pool.
                h=draw(demo['task'],np.ones(len(hx),bool),80,rng)
                j=np.r_[draw(sim['task'],keep & ~sim['exploratory'],48,rng),
                        draw(sim['task'],keep & sim['exploratory'],32,rng)]
                with torch.no_grad():
                    wt=(3*(minimum(za[j])-v(z[j]))).clamp(-4,2).exp().flatten()
                batch=torch.cat([hx[h],x[j]])
                err=(actor(batch).reshape(-1,25,14)-torch.cat([ha[h],a[j]])).square().mean(-1)
                mask=torch.cat([hm[h],m[j]])
                per=(err*mask).sum(1)/mask.sum(1)
                al=(per*torch.cat([torch.ones_like(wt),wt])).mean()
                perform(actopt,al,actor.parameters())
                losses.append([ql.item(),vl.item(),al.item()])
            row=dict(epoch=epoch+1,losses=np.mean(losses,axis=0).tolist())
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if (epoch+1)%5==0: print(row,flush=True)
    with torch.no_grad():
        scores=torch.cat([minimum(b) for b in za.split(128)]).flatten()
        advantage=scores-torch.cat([v(b) for b in z.split(128)]).flatten()
        weights=(3*advantage).clamp(-4,2).exp()
        assert torch.isfinite(weights).all() and torch.isfinite(scores).all()
        meta['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1e6 if device=='cuda' else None
        np.savez(dest/'scores.npz',q=scores.cpu().numpy(),advantage=advantage.cpu().numpy(),
            weights=weights.cpu().numpy(),eligible=keep)
        torch.save(dict(q=q.state_dict(),target=target.state_dict(),value=v.state_dict(),
            actor=actor.state_dict(),stats=stats,meta=meta),dest/'networks.pt')
        (dest/'config.json').write_text(json.dumps(meta,indent=2))
        print(meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--width',type=int,default=2048)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--mode',choices=['asymmetric','visual','state'],default='asymmetric')
    p.add_argument('--extended-split',action='store_true')
    train(p.parse_args())
