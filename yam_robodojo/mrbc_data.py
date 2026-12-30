"""Build the split-safe 25-tick residual learning tensors and baseline error tables."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'results/mrbc_final/cache'
DATA=ROOT/'data/residual_learning'
JOINT=[j for j in range(14) if j%7!=6]
GRIP=[6,13]
LO=np.array([-2.61799,0,0,-1.69297,-1.5708,-2.0944,0]*2,np.float32)
HI=np.array([3.14159,3.66519,3.14159,1.5708,1.5708,2.0944,1]*2,np.float32)


def csvsave(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(cache=CACHE,dest=DATA,preview=False):
    from src.dataset import ROBODOJO_REVISION,read_robodojo_episodes,split_robodojo_episodes
    from src.utils import read_config
    cfg=read_config(ROOT/'configs/final_command.yaml')['pi05']
    splits=split_robodojo_episodes(read_robodojo_episodes(ROOT/cfg['dataset']),**cfg['dataset_split'])
    meta=json.loads((cache/'manifest.json').read_text())
    check=json.loads((cache/'verified.json').read_text())
    assert meta['checkpoint']==check['checkpoint'] and check['checkpoint'].endswith('/11000')
    assert meta['revision']==ROBODOJO_REVISION and check['averaged'] and check['samples']==4
    episodes={e['id']:e for e in meta['episodes']}
    assert len(episodes)==500
    dest.mkdir(parents=True,exist_ok=True)
    tasks=sorted({e['task'] for e in episodes.values()})
    summary=[]
    stats=[]
    for split,items in splits.items():
        if preview:
            if split=='test': continue
            items=[e for e in items if (cache/(str(e['episode_index']).zfill(3)+'.npz')).exists()]
        rows=[]
        for e in sorted(items,key=lambda r:r['episode_index']):
            number=e['episode_index']
            m=episodes[number]
            assert m['split']==split and m['length']==e['length'] and m['task']==e['task_family']
            with np.load(cache/f'{number:03}.npz') as f:
                r=dict(f)
            assert all(np.isfinite(a).all() for a in r.values())
            np.testing.assert_array_equal(r['frame'],np.arange(0,m['length'],25))
            np.testing.assert_array_equal(r['valid'],np.minimum(m['length']-r['frame'],25))
            n=len(r['frame'])
            assert r['pred'].shape==(n,50,14) and r['expert'].shape==(n,25,14) and r['vision'].shape==(n,1536)
            np.testing.assert_allclose(r['prev'][0],r['state'][0])
            np.testing.assert_allclose(r['prev'][1:],r['expert'][:-1,-1])
            r['episode']=np.full(n,number)
            r['task']=np.full(n,tasks.index(m['task']))
            rows.append(r)
        d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        mask=np.arange(25)[None,:]<d['valid'][:,None]
        pred=d['pred'][:,:25]
        d['base']=np.clip(pred,LO,HI)
        d['mask']=mask
        d['residual']=np.where(mask[:,:,None],d['expert']-d['base'],0.)
        np.savez(dest/f'{split}.npz',**d)
        print(split,len(items),len(mask),mask.sum(),flush=True)
        if split=='test':
            continue
        err=np.abs(d['residual'])
        for t in [-1]+list(range(len(tasks))):
            chosen=mask if t==-1 else mask & (d['task']==t)[:,None]
            v=err[chosen]
            raw=np.abs(pred-d['expert'])[chosen]
            noise=d['sigma'][chosen.any(1)]
            name='all' if t==-1 else tasks[t]
            summary.append(dict(split=split,task=name,ticks=len(v),joint_mae=v[:,JOINT].mean(),
                grip_mae=v[:,GRIP].mean(),raw_joint=raw[:,JOINT].mean(),raw_grip=raw[:,GRIP].mean(),
                old_joint_limit_exceeded=(v[:,JOINT]>.015).mean(),old_grip_limit_exceeded=(v[:,GRIP]>.04).mean(),
                joint_sigma_50=noise[:,JOINT].mean(),grip_sigma_50=noise[:,GRIP].mean()))
            for j in range(14):
                a=v[:,j]
                stats.append(dict(split=split,task=name,channel=j,mae=a.mean(),bias=d['residual'][chosen][:,j].mean(),
                    median=np.median(a),p90=np.quantile(a,.9),p99=np.quantile(a,.99)))
        csvsave(dest/f'{split}_horizon.csv',[dict(offset=i,joint_mae=err[mask[:,i],i][:,JOINT].mean(),
            grip_mae=err[mask[:,i],i][:,GRIP].mean()) for i in range(25)])
        if split=='train':
            # Fixed per-channel bounds from training only. Offline candidates, not deployment limits.
            bounds=np.clip(np.quantile(err[mask],.75,axis=0),[.015]*6+[.04]+[.015]*6+[.04],
                           ([.10]*6+[.25])*2)
            np.save(dest/'limits.npy',bounds.astype(np.float32))
    csvsave(dest/'baseline.csv',summary)
    csvsave(dest/'channels.csv',stats)
    (dest/'manifest.json').write_text(json.dumps(dict(**meta,tasks=tasks,reference=check['reference']),indent=2))


if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    prepare()
