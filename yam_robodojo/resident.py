"""Persistent same-task groups. Run under the OpenPI environment with the shared server."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,sys,time,subprocess,shutil
from engine import save,summarize,replay,trigger
D=Path(__file__).resolve().parent
H=Path.home()

def make_plans(root,task,width):
    if width not in (3,6,9,12):raise ValueError(width)
    groups=[]
    for group in range(100):
        ids=range(group*3,group*3+3)
        if any((root/f'branch{k:03}{ext}').exists() for k in ids for ext in ('.json.gz','.skip')):continue
        p=root/f'plan{group}.json'
        spec=json.loads(p.read_text()) if p.exists() else dict(layout=20+(group+(2 if task=='hang_mugs' else 0))%10,seed=51000+group,idx=0)
        if spec.get('parent'):continue
        groups.append([dict(index=i,name=f'branch{i:03}',layout=spec['layout'],seed=spec['seed']) for i in ids])
    n=width//3
    return [sum(groups[j:j+n],[]) for j in range(0,len(groups)-n+1,n)]

def next_width(rates,free,failed):
    candidates=[k for k in (3,6,9,12) if k not in failed]
    if not candidates:return 0
    good={w:sum(v)/len(v) for w,v in rates.items() if w in candidates and v}
    if not good:return min(candidates)
    best=max(good,key=good.get)
    top=max(good)
    if best==top and top+3 in candidates and free>3600 and len(rates[top])>=2:return top+3
    return best

def run(c):
    root=c.R
    task=c.task
    rows=[]
    known=set()
    begin=time.time()
    initial={str(p) for p in root.glob('branch*.json.gz')}
    def check():
        for p in sorted(root.glob('branch*.json.gz')):
            if p.name in known:continue
            row=summarize(p)
            if row['start']['task']!=task or not p.with_name(p.name[:-8]+'.npz').exists():raise ValueError('Bad replay')
            rows.append(row)
            known.add(p.name)
        windows=replay(rows)
        counts,ready=trigger(rows,windows)
        c.status('collect',task=task,actions_per_min=round(60*sum(r['steps'] for r in rows if r['file'] not in initial)/max(time.time()-begin,1),1),**counts)
        if ready:save(root/'mix.json',dict(new=windows,old=[]))
        return ready
    if check():return
    rates={}
    failed=set()
    width=3
    errors=0
    while width:
        plans=make_plans(root,task,width)
        if not plans or shutil.disk_usage(root).free<1100*1024**2:return
        stamp=int(time.time())
        name=plans[0][0]['name']
        print('LAUNCH',task,width,name,flush=True)
        with TemporaryDirectory(prefix='resident') as tmp,(root/(name+'.resident.log')).open('w') as log:
            env=dict(os.environ,TMPDIR=tmp,PLANS=json.dumps(plans),PYTHONPATH=str(H/'sim/deps'),OMNI_KIT_ACCEPT_EULA='YES',PYTHONUNBUFFERED='1')
            cmd=[H/'pi05-isaac/.venv/bin/python',D/'resident_rollout.py','--headless','--enable_cameras','--task_name',task,'--policy','pi05_finetuned','--execute','25','--layouts','30','--out',root]
            p=subprocess.Popen(cmd,cwd=H/'sim/RoboDojo',env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                free=99999
                for i,jobs in enumerate(plans):
                    key=jobs[0]['name']
                    marker=root/(key+'.timing')
                    started=time.time()
                    while not marker.exists() and p.poll() is None:
                        if time.time()-started>2600:raise TimeoutError('No progress')
                        if time.time()-started>45:
                            value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],timeout=10,text=True)
                            free=min(free,int(value.strip()))
                            if free<520:break
                        time.sleep(4)
                    if not marker.exists():
                        print('FAILED',key,p.poll(),free,flush=True)
                        errors+=1
                        failed.update(w for w in (3,6,9,12) if w>=width)
                        if width==3 and errors<=2:
                            for job in jobs:(root/(job['name']+'.skip')).write_text('Resident reset failed. See '+name+'.resident.log')
                            failed.discard(3)
                        width=next_width(rates,0,failed)
                        break
                    rec=json.loads(marker.read_text())
                    if rec['worker']!=p.pid:raise ValueError('Stale timing')
                    rate=rec['count']*3600/(rec['end']-rec['start'])
                    rates.setdefault(width,[]).append(rate)
                    done=check()
                    target=next_width(rates,free,failed)
                    print('RATE',width,rate,'free',free,'next',target,flush=True)
                    save(root/'tuning.json',dict(rates=rates,free=free,next=target,worker=p.pid))
                    expired=time.time()-begin>12600
                    stop=expired or done or target!=width or i+1==len(plans)
                    ack=root/(key+'.ack')
                    ack.with_suffix('.ack.tmp').write_text('stop' if stop else 'go')
                    ack.with_suffix('.ack.tmp').replace(ack)
                    if stop:
                        p.wait(timeout=60)
                        if expired or done or i+1==len(plans):return
                        width=target
                        break
            finally:
                if p.poll() is None:
                    p.terminate()
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
    if not rates:raise RuntimeError('No successful vector width')

