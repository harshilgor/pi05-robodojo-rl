"""Charger branching and counterbalanced validation in the Isaac environment."""
import gzip,json,os,sys,traceback
from pathlib import Path
import run_yam as y
import numpy as np
from practice import jpeg
from practice_core import matches,milestone
from yam_tasks import YamTaskEnv
from skill_trace import observe
from explore import perturb
from reward_climb import score

def main():
    a=y.args
    assert a.task_name=='plug_in_charger' and a.execute==25
    root=a.out
    name=os.environ['TRIAL']
    if (root/(name+'.json.gz')).exists():return
    branch=name.startswith('branch')
    layout=20 if branch else int(name[-1])
    variant='candidate' if name.startswith('candidate') else 'teacher'
    idx=int(name[-1])
    seed=31300 if branch else 41000+layout
    sim=y.build_env()
    y.support_weight(sim,a.weight_support)
    env=YamTaskEnv(sim,y)
    client=y.Pi05Client('')
    client.connection.send(dict(command='select',variant=variant))
    assert client.connection.recv()==variant
    obs,info=env.reset(seed=seed,options=dict(layout=layout,domain=dict(
        split='train' if branch else 'validation',mode='exposure' if branch or layout else 'baseline',seed=seed)))
    labels=info['labels']
    def snap():
        return dict(info,state=obs['state'].tolist(),**observe(sim,info['family'],labels))
    rows=[snap()]
    def step(action):
        nonlocal obs,info
        obs,_,done,truncated,info=env.step(action)
        rows.append(dict(snap(),terminated=done,truncated=truncated))
        return done or truncated
    prefix=0
    if branch:
        path=Path.home()/'sim/practice1/report/plug_in_charger/0.json.gz'
        with gzip.open(path,'rt') as f: ref=json.load(f)
        prefix=900
        assert ref['summary']['layout']==20 and ref['summary']['source']=='reset'
        for old in ref['rows'][1:prefix+1]:
            if step(np.array(old['applied_action'],np.float32)):raise RuntimeError('prefix ended')
        if not matches(rows,ref['rows'][prefix]) or milestone(rows)!=1:
            raise RuntimeError('unstable physical handoff')
    client.instruction=obs['instruction']
    previous=np.array(rows[-1].get('applied_action',obs['state']),np.float32)
    images={}
    for t in range(450 if branch else 750):
        if t%25==0:
            if branch:
                for k,v in obs['images'].items(): images[f'{t}_{k}']=jpeg(v)
            noise=seed*10000+(idx*1000 if branch else 0)+t
            raw={'vision':{c:{'color':obs['images'][k]} for c,k in y.CAMERAS.items()}}
            chunk=client(raw,obs['state'],seed=noise,previous_action=previous)
            assert client.metadata['samples']==4 and client.checkpoint.endswith('/11000')
            assert chunk.shape==(50,14) and np.isfinite(chunk).all()
            if branch and idx: chunk,_=perturb(chunk,noise+67)
        end=step(chunk[t%25])
        previous=np.array(rows[-1]['applied_action'],np.float32)
        if end:break
    if not end:rows[-1].update(reason='cap',truncated=True)
    if branch:np.savez(root/(name+'.npz'),**images)
    summary=score(rows,prefix)
    temp=root/(name+'.tmp')
    with gzip.open(temp,'wt') as f:
        json.dump(dict(name=name,prefix=prefix,layout=layout,variant=variant,seed=seed,
            instruction=client.instruction,checkpoint=client.checkpoint,rows=rows,stats=summary),f,allow_nan=False)
    temp.replace(root/(name+'.json.gz'))
    print('SAVED',name,summary['net'],summary['peak'],flush=True)
    client.connection.close()
    env.close()

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)

