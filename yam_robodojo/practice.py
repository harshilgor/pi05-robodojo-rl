"""Collection only. Invoke from RoboDojo via practice.sh."""
import sys,os,traceback,json,gzip,shutil
from pathlib import Path
import run_yam as y
import numpy as np
from yam_tasks import YamTaskEnv
from yam_domain import select
from skill_trace import observe
from yam_rewards import Progress
from practice_core import plan,matches,milestone,candidates


def jpeg(v):
    from io import BytesIO
    from PIL import Image
    buf=BytesIO()
    Image.fromarray(v).save(buf,format='JPEG',quality=95)
    return np.frombuffer(buf.getvalue(),dtype=np.uint8)


def main():
    a=y.args
    assert a.policy=='pi05_finetuned' and a.execute==25
    sim=y.build_env()
    y.support_weight(sim,a.weight_support)
    env=YamTaskEnv(sim,y)
    explore=os.getenv('EXPLORATORY')=='1'
    layouts=select(env,'train')
    if env.task.family=='05': layouts=[i for i in layouts if i in (22,23)]
    if explore: layouts=list(reversed(layouts))
    client=y.Pi05Client('')
    root=a.out/a.task_name
    root.mkdir(parents=True,exist_ok=True)
    state=root/'state.json'
    db=json.loads(state.read_text()) if state.exists() else dict(history=[],bank=[],rejected=[])
    def commit():
        p=state.with_suffix('.tmp')
        p.write_text(json.dumps(db,allow_nan=False))
        p.replace(state)
    def snapshot():
        frame=dict(info,state=obs['state'].tolist(),**observe(sim,info['family'],labels))
        if info['family'] in ('13','17'):
            frame['remaining']=len(sim.reward_manager.check_list[0])
        return frame
    def step(cmd,phase):
        nonlocal obs,info
        obs,_,done,timeout,info=env.step(cmd)
        f=dict(snapshot(),terminated=done,truncated=timeout,phase=phase)
        rows.append(f)
        return done or timeout
    for i in range(len(db['history']),int(os.getenv('PRACTICE_EPISODES','3'))):
        if shutil.disk_usage(root).free<180000000: raise OSError('Disk reserve reached')
        seed=(7100+int(env.task.family)*100 if explore else 1000)+i
        for attempt in range(6):
            b=plan(db['history'],db['bank'],layouts,i)
            if explore:
                b=plan(db['history'],[],layouts[attempt%len(layouts):]+layouts[:attempt%len(layouts)],i)
            layout=b['layout']
            prefix=b.get('step',0)
            mode='baseline' if i==0 else ('combined' if env.task.family=='05' else 'exposure')
            try:
                obs,info=env.reset(seed=seed,options=dict(layout=layout,domain=dict(split='train',mode=mode,seed=seed,explore=explore)))
            except y.UnStableError:
                if attempt==5: raise
                continue
            labels=info['labels']
            rows=[snapshot()]
            scorer=Progress(rows[0],.997)
            if prefix:
                with gzip.open(root/f"{b['episode']}.json.gz",'rt') as f: parent=json.load(f)
                for old in parent['rows'][1:prefix+1]:
                    if step(np.array(old['applied_action'],np.float32),'prefix'): break
                    scorer.step(rows[-1])
                if (rows[-1]['terminated'] or rows[-1]['truncated'] or not matches(rows,parent['rows'][prefix])
                        or milestone(rows)!=b['level']):
                    db['rejected'].append(b['id'])
                    b['invalid']=True
                    commit()
                    continue
            break
        else: raise RuntimeError('No stable start')
        client.instruction=obs['instruction']
        previous=np.asarray(rows[-1].get('applied_action',obs['state']),np.float32)
        budget=min(env.max_steps-prefix,int(os.getenv('PRACTICE_STEPS','1250')))
        images={}
        for t in range(budget):
            if t%25==0:
                if shutil.disk_usage(root).free<120000000: raise OSError('Disk guard')
                for key,v in obs['images'].items(): images[f'{t}_{key}']=jpeg(v)
                raw={'vision':{c:{'color':obs['images'][k]} for c,k in y.CAMERAS.items()}}
                noise=seed*100000+t
                chunk=client(raw,obs['state'],seed=noise,previous_action=previous)
                assert client.checkpoint.endswith('final_command_torch/11000') and client.metadata['averaged'] and client.metadata['samples']==4
                assert chunk.shape==(50,14) and np.isfinite(chunk).all()
                if explore:
                    from explore import perturb
                    mode=rows[0]['domain']['mode']
                    chunk,peak_noise=perturb(chunk,noise+67)
            end=step(chunk[t%25],'policy')
            f=rows[-1]
            if explore and t%25==0: f.update(perturbation=peak_noise,perturb_seed=noise+67)
            if t%25==0: f.update(noise=noise,previous=previous.tolist())
            if t+1==budget and not end:
                f.update(truncated=True,reason='collector_limit')
            f.update(scorer.step(f))
            previous=np.array(f['applied_action'],np.float32)
            if end: break
        for key,v in obs['images'].items(): images[f'{t+1}_{key}']=jpeg(v)
        summary=dict(episode=i,layout=layout,source=b['id'],stage=b['level'],prefix=prefix,
                     task=a.task_name,success=f['success'],reason=f['reason'],steps=t+1,
                     peak=max(sum(r['potential'].values()) for r in rows[prefix+1:]),seed=seed,mode=mode)
        if explore: summary.update(origin='exploratory')
        np.savez_compressed(root/f'{i}.npz',**images)
        with gzip.open(root/f'{i}.json.gz','wt') as stream:
            json.dump(dict(summary=summary,checkpoint=client.checkpoint,instruction=client.instruction,
                           rows=rows,gamma=.997),stream,allow_nan=False)
        if not prefix: db['bank'].extend(candidates(rows,i))
        db['history'].append(summary)
        commit()
        print('PRACTICE',summary,flush=True)
    client.connection.close()
    env.close()


if __name__=='__main__':
    code=0
    try: main()
    except BaseException:
        traceback.print_exc()
        code=1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
