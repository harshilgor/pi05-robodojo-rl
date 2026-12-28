"""Synchronous native RoboDojo scenes, independent replay files. Training only."""
import sys,os,time,json,gzip,traceback
from pathlib import Path
import run_yam as y
import numpy as np
import yam_domain as domain
from yam_tasks import YamTaskEnv
from practice import jpeg
from practice_core import matches
from skill_trace import observe
from explore import perturb
from reward_climb import score

def main():
    a=y.args
    root=a.out
    spec=json.loads(os.environ['SPEC'])
    group=int(os.environ['TRIAL'][6:])//3
    offset=int(os.environ['TRIAL'][6:])%3
    slots=3-offset
    assert slots>=2
    blocked=set()
    layout,seed=spec['layout'],spec['seed']
    assert not spec.get('parent') and domain.split(layout)=='train'
    sim=y.build_env(slots)
    y.support_weight(sim,a.weight_support)
    env=YamTaskEnv(sim,y)
    assert sim.num_envs==slots and layout in domain.select(env,'train')
    sim.reset(seed=[layout]*slots)
    if any(sim.end_flag):raise RuntimeError('Invalid reset')
    labels=sim.reward_manager.func_parser.get_label_by_prefix('')
    prompts=[sim.gen_instruction(i)[0].strip() for i in range(slots)]
    if not all(prompts) or len(set(prompts))!=1:raise ValueError('Inconsistent prompts')
    variant=domain.exploration_plan(a.task_name,layout,seed,prompts[0])
    undo=[]
    for i in range(slots):
        if not set(env.task.labels.split())<=set(labels[i]):raise ValueError('Scene labels missing')
        if variant['colors']:undo.append(domain.paint(sim,variant['colors'],i))
    sim.run_reward()
    if not all(sim.reward_manager.check_list[i] for i in range(slots)):raise ValueError('No native checks')
    sim.step_lim=env.max_steps
    def snapshot(i,t,reason):
        return dict(task=a.task_name,family=env.task.family,layout=layout,step=t,reason=reason,success=reason=='success',
            state=np.asarray(y.measured_state(sim,i),np.float32).tolist(),**observe(sim,env.task.family,labels[i],i))
    rows=[[dict(snapshot(i,0,'reset'),domain=variant,labels=sorted(labels[i]))] for i in range(slots)]
    if not all(matches(rows[0],r[0]) for r in rows):raise ValueError('Unmatched scene starts')
    client=y.Pi05Client('')
    conn=client.connection
    conn.send(dict(command='select',variant='teacher'))
    assert conn.recv()=='teacher'
    active=list(range(slots))
    images=[{} for i in active]
    chunks={}
    started=time.monotonic()
    for t in range(1250):
        if not active:break
        if t%25==0:
            observations=sim.get_obs_batch(env_idx_list=active)
            requests=[]
            for i,raw in zip(active,observations,strict=True):
                assert raw['env_idx']==i
                frames={k:np.ascontiguousarray(raw['vision'][cam]['color'][...,:3],dtype=np.uint8) for cam,k in y.CAMERAS.items()}
                frames=domain.expose(dict(images=frames),variant)['images']
                for k,v in frames.items():
                    if v.shape!=(360,640,3):raise ValueError(v.shape)
                    images[i][f'{t}_{k}']=jpeg(v)
                prev=rows[i][-1]
                noise=seed*10000+((3*group+i+offset)*1000 if i+offset else 0)+t
                requests.append(dict(images={k:(v.shape[0],v.shape[1],v.tobytes()) for k,v in frames.items()},
                    state=prev['state'],previous_action=prev.get('applied_action',prev['state']),seed=noise,
                    weights='finetuned',instruction=prompts[i]))
            def predict(items):
                nonlocal reply
                n=len(items)
                if n>1 and n not in blocked:
                    conn.send(dict(command='batch',requests=items))
                    reply=conn.recv()
                    if 'error' not in reply:
                        assert reply['checkpoint'].endswith('/11000')
                        return list(reply['actions'])
                    if reply['error']!='Serial prediction mismatch':raise RuntimeError(reply['error'])
                    print('Switching to smaller batches',n,flush=True)
                    blocked.add(n)
                if n>1:return predict(items[:-1])+predict(items[-1:])
                conn.send(items[0])
                reply=conn.recv()
                if 'error' in reply:raise RuntimeError(reply['error'])
                assert reply['checkpoint'].endswith('/11000')
                return [np.asarray(reply['actions'],dtype=np.float32)]
            reply=None
            for i,req,c in zip(active,requests,predict(requests),strict=True):
                chunks[i]=perturb(c,req['seed']+67)[0] if i+offset else c
        commands={i:np.asarray(chunks[i][t%25],np.float32) for i in active}
        clipped={i:np.clip(v,env.action_space.low,env.action_space.high) for i,v in commands.items()}
        sim.take_action_batch([y.to_action(clipped[i]) for i in active],env_idx_list=active)
        if sim.unstable_envs:raise RuntimeError('Unstable batch')
        for i in active.copy():
            if sim.take_action_cnt[i]!=t+1:raise RuntimeError('Missed action')
            done=bool(sim.end_flag[i])
            cap=t==1249 and not done
            reason=('success' if sim.success[i] else 'native_failure') if done else 'cap' if cap else 'running'
            rows[i].append(dict(snapshot(i,t+1,reason),applied_action=clipped[i].tolist(),
                clipped_indices=np.flatnonzero(commands[i]!=clipped[i]).tolist(),terminated=done,truncated=cap))
            if done:active.remove(i)
    conn.close()
    for i,r in enumerate(rows):
        name=f'branch{group*3+i+offset:03}'
        stats=score(r)
        if (root/(name+'.json.gz')).exists():raise FileExistsError(name)
        np.savez(root/(name+'.npz'),**images[i])
        tmp=root/(name+'.tmp')
        with gzip.open(tmp,'wt') as f:
            json.dump(dict(name=name,slot=i,slots=slots,blocked=sorted(blocked),parent='',prefix=0,layout=layout,variant='teacher',
                seed=seed,instruction=prompts[i],checkpoint=reply['checkpoint'],rows=r,stats=stats),f,allow_nan=False)
        tmp.replace(root/(name+'.json.gz'))
    print('GROUP SAVED',sum(len(r)-1 for r in rows),time.monotonic()-started,flush=True)
    for fn in reversed(undo):fn()

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)

