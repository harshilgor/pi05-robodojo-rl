"""Frozen vs supervised V1. Run inside Isaac with verified baseline_server.py."""
import os,sys,json,gzip,traceback
from pathlib import Path
import run_yam as yam
import torch
import numpy as np
from PIL import Image
from yam_tasks import YamTaskEnv
from skill_trace import observe
from mrbc_infer import Correction

def main():
    a=yam.args
    mode=os.environ['ARM_MODE']
    assert mode in ('base','v1') and a.policy=='pi05_finetuned' and a.execute==25
    actor=Correction(Path(__file__).with_name('v1.pt'))
    assert actor.net.kind=='v1'
    sim=yam.build_env()
    yam.support_weight(sim,a.weight_support)
    env=YamTaskEnv(sim,yam)
    client=yam.Pi05Client('')
    for layout in (0,1):
        stem=f'{a.task_name}_{mode}_{layout}'
        path=a.out/(stem+'.jsonl.gz')
        if path.exists(): continue
        for attempt in range(3):
            try:
                obs,info=env.reset(seed=layout,options=dict(layout=layout,
                    domain=dict(split='validation',mode='baseline',seed=42)))
                break
            except yam.UnStableError:
                if attempt==2: raise
        client.instruction=obs['instruction']
        previous=obs['state'].copy()
        labels=info['labels']
        def snapshot():
            return dict(info,state=obs['state'].tolist(),**observe(sim,info['family'],labels))
        def photo(i):
            Image.fromarray(obs['images']['topdown_left']).save(a.out/f'{stem}_{i:04}.jpg',quality=78)
        photo(0)
        temp=path.with_suffix('.partial')
        with gzip.open(temp,'wt',compresslevel=2) as log:
            def save(row):
                log.write(json.dumps(row,allow_nan=False)+'\n')
            save(dict(snapshot(),mode=mode,policy=a.policy,execute=25,instruction=client.instruction,
                      weight_support=a.weight_support))
            for t in range(env.max_steps):
                replan=None
                if t%25==0:
                    raw={'vision':{c:{'color':obs['images'][k]} for c,k in yam.CAMERAS.items()}}
                    seed=layout*100000+t
                    p=client(raw,obs['state'],seed=seed,previous_action=previous).astype(np.float32)
                    assert client.checkpoint.endswith('final_command_torch/11000') and client.metadata['averaged'] and client.metadata['samples']==4
                    assert p.shape==(50,14) and np.isfinite(p).all()
                    base=p[:25].clip(env.action_space.low,env.action_space.high)
                    cmd=base
                    if mode=='v1':
                        cmd,u=actor.predict(obs['state'][None],previous[None],p[None])
                        cmd=cmd[0].numpy()
                        assert np.isfinite(cmd).all() and (np.abs(cmd-base)<=actor.limits.numpy()+1e-6).all()
                    replan=dict(client.metadata,previous=previous.tolist(),seed=seed)
                obs,_,term,trunc,info=env.step(cmd[t%25])
                previous=np.asarray(info['applied_action'],np.float32)
                save(dict(snapshot(),checkpoint=client.checkpoint,replan=replan,terminated=term,truncated=trunc,
                          base=base[t%25].tolist()))
                if (t+1)%100==0 or term or trunc:
                    photo(t+1)
                    print('PROGRESS',stem,t+1,info['reason'],flush=True)
                if term or trunc: break
        temp.replace(path)
    client.connection.close()

if __name__=='__main__':
    status=0
    try: main()
    except BaseException:
        traceback.print_exc()
        status=1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
