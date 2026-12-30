"""Paired validation on the frozen policy and standalone actor."""
import json,os,sys,traceback
from pathlib import Path
import run_yam as y
import numpy as np
import torch
from yam_tasks import YamTaskEnv
from skill_trace import observe
from yam_rewards import potential
from practice_iql import mlp

def main():
    torch.set_num_threads(1)
    a=y.args
    ck=torch.load(Path(__file__).with_name('eval.pt'),map_location='cpu',weights_only=True)
    ids=ck['meta']['contexts']
    sm,sd,am,ad=ck['normalization']
    actor=mlp(28+len(ids),350)
    actor.load_state_dict(ck['actor'])
    actor.eval()
    sim=y.build_env()
    y.support_weight(sim,a.weight_support)
    env=YamTaskEnv(sim,y)
    client=y.Pi05Client('')
    root=a.out/a.task_name
    root.mkdir(parents=True,exist_ok=True)
    def snap():
        f=dict(info,state=obs['state'].tolist(),**observe(sim,info['family'],labels))
        if info['family'] in ('13','17'): f['remaining']=len(sim.reward_manager.check_list[0])
        return f
    for layout in (0,1):
        for policy in (('iql','pi') if not layout else ('pi','iql')):
            path=root/f'{layout}_{policy}.json'
            if path.exists(): continue
            seed=7820+layout
            mode='exposure' if layout else 'baseline'
            obs,info=env.reset(seed=seed,options=dict(layout=layout,domain=dict(split='validation',mode=mode,seed=seed)))
            labels=info['labels']
            first=snap()
            prev=obs['state'].copy()
            client.instruction=obs['instruction']
            key=(a.task_name,client.instruction)
            ctx=torch.tensor([float(pair==key) for pair in ids])
            unknown=not ctx.any().item()
            if unknown:
                ctx=torch.tensor([float(t==a.task_name) for t,_ in ids])
                assert ctx.sum()>0
                ctx/=ctx.sum()
            rows=[]
            for i in range(500):
                if i%25==0:
                    if policy=='pi':
                        raw={'vision':{c:{'color':obs['images'][k]} for c,k in y.CAMERAS.items()}}
                        chunk=client(raw,obs['state'],seed=seed*100000+i,previous_action=prev)
                        assert client.checkpoint.endswith('/11000') and client.metadata['averaged'] and client.metadata['samples']==4
                    else:
                        s=torch.tensor(np.r_[obs['state'],prev],dtype=torch.float32)
                        with torch.no_grad():
                            chunk=(actor(torch.cat([(s-sm)/sd,ctx])).reshape(25,14)*ad+am).numpy()
                    assert np.isfinite(chunk).all()
                obs,_,done,trunc,info=env.step(chunk[i%25])
                prev=np.array(info['applied_action'],np.float32)
                f=snap()
                rows.append(dict(p=potential(f,first),events=f['events'],state=f['state'],cmd=info['applied_action'],clip=info['clipped_indices']))
                if done or trunc: break
            result=dict(task=a.task_name,policy=policy,layout=layout,mode=mode,seed=seed,
                instruction=client.instruction,unknown=unknown,start=first,initial=potential(first,first),
                reason=info['reason'] if done or trunc else 'cap',success=info['success'],rows=rows)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
            print('SAVED',path,len(rows),flush=True)
    client.connection.close()
    env.close()

if __name__=='__main__':
    try: main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)

