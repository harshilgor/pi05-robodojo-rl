"""Validation only. Estimate paired uncertainty by resampling whole episodes within task."""
from mrbc_data import DATA,ROOT,JOINT,GRIP,LO,HI,csvsave
from pathlib import Path
import json
import numpy as np


def analyze(data,output):
    limits=np.load(data/'limits.npy')
    with np.load(data/'validation.npz') as f:
        expert,mask,base,ep,task=[f[k] for k in ('expert','mask','base','episode','task')]
    task_names=json.loads((data/'manifest.json').read_text())['tasks']
    horizon=[]
    per_episode=[]
    results=[]
    rng=np.random.default_rng(2212)
    family_ids=[np.unique(ep[task==t]) for t in range(10)]
    count=len(family_ids[0])
    assert all(len(ids)==count for ids in family_ids)
    samples=rng.integers(count,size=(3000,10,count))
    def compare(name,pred):
        err=np.abs(pred-expert)
        vals=np.stack([err[:,:,JOINT].mean(-1),err[:,:,GRIP].mean(-1)],axis=-1)
        for i in range(25):
            v=vals[:,i][mask[:,i]]
            horizon.append(dict(model=name,offset=i,valid=len(v),joint=v[:,0].mean(),grip=v[:,1].mean()))
        grouped=[]
        for t,ids in enumerate(family_ids):
            group=[]
            for e in ids:
                selected=(ep==e)[:,None]&mask
                v=vals[selected]
                group.append([*v.sum(0,dtype=np.float64),len(v)])
                per_episode.append(dict(model=name,family=task_names[t],episode=e,joint=v[:,0].mean(),grip=v[:,1].mean()))
            grouped.append(group)
        grouped=np.asarray(grouped)
        sums=grouped[np.arange(10)[None,:,None],samples,:].sum(2)
        totals=grouped.sum(1)
        return totals[:,:2]/totals[:,2:],sums[:,:,:2]/sums[:,:,2:]
    ref,boot=compare('frozen',base)
    for label,path in [('frozen',None)]+[(p.stem,p) for p in sorted(output.glob('*_validation.npy'))]:
        if path is None:
            obs,b=ref,boot
        else:
            delta=np.load(path)*limits
            obs,b=compare(label,np.clip(base+delta,LO,HI))
        for j,key in enumerate(('joint','grip')):
            imp=100*(1-obs[:,j].mean()/ref[:,j].mean())
            dist=100*(1-b[:,:,j].mean(1)/boot[:,:,j].mean(1))
            low,high=np.quantile(dist,[.025,.975]) if count>1 else (None,None)
            results.append(dict(model=label,metric=key,mae=obs[:,j].mean(),improvement_pct=imp,low=low,high=high,
                                families_helped=int((obs[:,j]<ref[:,j]).sum())))
    csvsave(output/'horizon.csv',horizon)
    csvsave(output/'episodes.csv',per_episode)
    csvsave(output/'paired.csv',results)


if __name__=='__main__':
    import sys
    if '--preview' in sys.argv:
        out=ROOT/'results/mrbc_preview'
        analyze(out/'dataset',out)
    else:
        for out in sorted((ROOT/'results/mrbc_final').glob('seed*')):
            analyze(DATA,out)
