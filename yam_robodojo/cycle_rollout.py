"""Charger branching and counterbalanced validation in the Isaac environment."""
import gzip,json,os,sys,traceback
from pathlib import Path
# Resume a partial group in two native slots. Isolate Isaac failures in the child.
if __name__=='__main__' and os.getenv('VECTOR')=='1' and os.environ['TRIAL'].startswith('branch'):
    import subprocess,time
    index=int(os.environ['TRIAL'][6:])
    out=Path(sys.argv[sys.argv.index('--out')+1])
    if index%3==1 and not json.loads(os.environ['SPEC']).get('parent') and not any(
        (out/f'branch{k:03}{suffix}').exists() for k in (index,index+1) for suffix in ('.skip','.json.gz')):
        start=time.monotonic()
        p=subprocess.run([sys.executable,str(Path(__file__).with_name('vector_rollout.py')),*sys.argv[1:]])
        print('PARTIAL_VECTOR',index,p.returncode,time.monotonic()-start,flush=True)
        if (out/f'branch{index:03}.json.gz').exists():sys.exit(0)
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
    assert a.task_name in ('plug_in_charger','hang_mugs') and a.execute==25
    root=a.out
    name=os.environ['TRIAL']
    if (root/(name+'.json.gz')).exists():return
    branch=name.startswith('branch')
    spec=json.loads(os.environ['SPEC'])
    layout,idx,seed=spec['layout'],spec['idx'],spec['seed']
    variant='candidate' if name.startswith('candidate') else 'teacher'
    sim=y.build_env()
    y.support_weight(sim,a.weight_support)
    env=YamTaskEnv(sim,y)
    client=y.Pi05Client('')
    client.connection.send(dict(command='select',variant=variant))
    assert client.connection.recv()==variant
    obs,info=env.reset(seed=seed,options=dict(layout=layout,domain=dict(
        split='train' if branch else 'validation',mode=('combined' if a.task_name=='hang_mugs' else 'exposure') if branch or layout else 'baseline',seed=seed,explore=branch)))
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
    if spec.get('parent'):
        with gzip.open(spec['parent'],'rt') as f:ref=json.load(f)
        prefix=spec['prefix']
        assert ref['layout']==layout and ref['seed']==seed
        for old in ref['rows'][1:prefix+1]:
            if step(np.array(old['applied_action'],np.float32)):raise RuntimeError('prefix ended')
        if not matches(rows,ref['rows'][prefix]) or milestone(rows)<1:
            raise RuntimeError('unstable physical handoff')
    client.instruction=obs['instruction']
    previous=np.array(rows[-1].get('applied_action',obs['state']),np.float32)
    images={}
    for t in range(min(env.max_steps-prefix,1250) if branch else env.max_steps):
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
        json.dump(dict(name=name,parent=spec.get("parent",""),prefix=prefix,layout=layout,variant=variant,seed=seed,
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

