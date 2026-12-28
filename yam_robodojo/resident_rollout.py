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

import shutil,subprocess
from engine import save

def batch(sim,env,jobs):
    a=y.args
    root=a.out
    slots=len(jobs)
    allowed=domain.select(env,'train')
    if not all(j['layout'] in allowed for j in jobs):raise ValueError('Non-training layout')
    sim.reset(seed=[j['layout'] for j in jobs])
    if any(sim.end_flag):raise RuntimeError('Invalid reset')
    labels=sim.reward_manager.func_parser.get_label_by_prefix('')
    prompts=[sim.gen_instruction(i)[0].strip() for i in range(slots)]
    if not all(prompts) or len(set(prompts))!=1:raise ValueError('Inconsistent prompts')
    variants=[domain.exploration_plan(a.task_name,j['layout'],j['seed'],prompts[i]) for i,j in enumerate(jobs)]
    undo=[]
    for i in range(slots):
        if not set(env.task.labels.split())<=set(labels[i]):raise ValueError('Scene labels missing')
        if variants[i]['colors']:undo.append(domain.paint(sim,variants[i]['colors'],i))
    sim.run_reward()
    if not all(sim.reward_manager.check_list[i] for i in range(slots)):raise ValueError('No native checks')
    sim.step_lim=env.max_steps
    def snapshot(i,t,reason):
        return dict(task=a.task_name,family=env.task.family,layout=jobs[i]['layout'],step=t,reason=reason,success=reason=='success',
            state=np.asarray(y.measured_state(sim,i),np.float32).tolist(),**observe(sim,env.task.family,labels[i],i))
    rows=[[dict(snapshot(i,0,'reset'),domain=variants[i],labels=sorted(labels[i]))] for i in range(slots)]
    if not all(matches(rows[i-i%3],r[0]) for i,r in enumerate(rows)):raise ValueError('Unmatched scene starts')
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
                frames=domain.expose(dict(images=frames),variants[i])['images']
                for k,v in frames.items():
                    if v.shape!=(360,640,3):raise ValueError(v.shape)
                    images[i][f'{t}_{k}']=jpeg(v)
                prev=rows[i][-1]
                noise=jobs[i]['seed']*10000+(jobs[i]['index']*1000 if i%3 else 0)+t
                requests.append(dict(images={k:(v.shape[0],v.shape[1],v.tobytes()) for k,v in frames.items()},
                    state=prev['state'],previous_action=prev.get('applied_action',prev['state']),seed=noise,
                    weights='finetuned',instruction=prompts[i]))
            for i,req in zip(active,requests,strict=True):
                conn.send(req)
                reply=conn.recv()
                if 'error' in reply:raise RuntimeError(reply['error'])
                assert reply['checkpoint'].endswith('/11000')
                c=np.asarray(reply['actions'],np.float32)
                if c.shape!=(50,14) or not np.isfinite(c).all():raise ValueError('Invalid actions')
                chunks[i]=perturb(c,req['seed']+67)[0] if i%3 else c
            if t%100==0:
                save(root/'live.json',dict(pid=os.getpid(),slots=len(active),step=t,utc=time.time(),name=jobs[0]['name']))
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
        name=jobs[i]['name']
        stats=score(r)
        if (root/(name+'.json.gz')).exists():raise FileExistsError(name)
        np.savez(root/(name+'.npz'),**images[i])
        tmp=root/(name+'.tmp')
        with gzip.open(tmp,'wt') as f:
            json.dump(dict(name=name,slot=i,slots=slots,worker=os.getpid(),parent='',prefix=0,layout=jobs[i]['layout'],variant='teacher',
                seed=jobs[i]['seed'],instruction=prompts[i],checkpoint=reply['checkpoint'],rows=r,stats=stats),f,allow_nan=False)
        tmp.replace(root/(name+'.json.gz'))
    print('GROUP SAVED',sum(len(r)-1 for r in rows),time.monotonic()-started,flush=True)
    for fn in reversed(undo):fn()

    return sum(len(r)-1 for r in rows)

def main():
    root=y.args.out
    plans=json.loads(os.environ['PLANS'])
    slots=len(plans[0])
    assert slots%3==0 and all(len(j)==slots for j in plans)
    sim=y.build_env(slots)
    y.support_weight(sim,y.args.weight_support)
    env=YamTaskEnv(sim,y)
    assert sim.num_envs==slots
    for j,jobs in enumerate(plans):
        if shutil.disk_usage(root).free<1024**3:raise RuntimeError('Disk low')
        start=time.time()
        count=batch(sim,env,jobs)
        record=dict(worker=os.getpid(),reset=j,slots=slots,start=start,end=time.time(),count=count,first=jobs[0]['name'])
        save(root/(jobs[0]['name']+'.timing'),record)
        print('SAVED',record,flush=True)
        if j+1<len(plans):
            for _ in range(2400):
                signal=root/(jobs[0]['name']+'.ack')
                if signal.exists():
                    if signal.read_text().strip()!='go':return
                    break
                time.sleep(.1)
            else:raise TimeoutError('No controller response')
if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)

