"""Run under the OpenPI interpreter, with a hard external deadline."""
from engine import *
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import subprocess,sys,time,shutil,html,fcntl
D=Path(__file__).resolve().parent
H=Path.home()
base=H/'sim/RoboDojo'
task=os.getenv('LEARN_TASK','plug_in_charger')
root=D/('runs' if task=='plug_in_charger' else 'mugs')
root.mkdir(exist_ok=True)
def load(p,default=None):
    return json.loads(p.read_text()) if p.exists() else default

def status(stage,**values):
    info=dict(stage=stage,cycle=R.name,utc=time.strftime('%FT%TZ',time.gmtime()),**values)
    print(info,flush=True)
    save(root/'status.json',info)
    page='<meta http-equiv="refresh" content="60"><style>body{font:20px system-ui;margin:5%;color:#164043}pre{background:#eef6f2;padding:2em}</style><h1>Robot learning</h1>'
    (root/'index.html').write_text(page+'<pre>'+html.escape(json.dumps(info,indent=2))+'</pre>')

def trial(name,spec):
    path=R/(name+'.json.gz')
    if not path.exists():
        if shutil.disk_usage(D).free<450*1024**2:raise RuntimeError('Disk low')
        print(name,spec,flush=True)
        env=dict(os.environ,TRIAL=name,SPEC=json.dumps(spec),PYTHONPATH=str(H/'sim/deps'),OMNI_KIT_ACCEPT_EULA='YES',PYTHONUNBUFFERED='1')
        with TemporaryDirectory(prefix='charger') as tmp,(R/(name+'.log')).open('w') as log:
            env['TMPDIR']=tmp
            cmd=[H/'pi05-isaac/.venv/bin/python',D/'cycle_rollout.py','--headless','--enable_cameras','--task_name',task,'--policy','pi05_finetuned','--execute','25','--layouts','30','--out',R]
            with (D/'scene.lock').open('a') as lock:
                if os.getenv('VECTOR')=='1' and int(os.getenv('WORKERS','2'))==1:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    first=int(name[6:]) if name.startswith('branch') else -1
                    if first%3==0 and not spec.get('parent') and not (R/'vector.disabled').exists() and all(
                            not (R/f'branch{j:03}{suffix}').exists() for j in range(first,first+3) for suffix in ('.json.gz','.skip')):
                        started=time.monotonic()
                        with (R/(name+'.vector.log')).open('w') as vec:
                            p=subprocess.run([cmd[0],D/'vector_rollout.py',*cmd[2:]],cwd=base,env=env,timeout=2400,stdout=vec,stderr=subprocess.STDOUT)
                        elapsed=time.monotonic()-started
                        print('VECTOR',name,p.returncode,elapsed,flush=True)
                        if p.returncode or not path.exists():(R/'vector.disabled').write_text(name)
                if not path.exists():
                    p=subprocess.run(cmd,cwd=base,env=env,timeout=1400,stdout=log,stderr=subprocess.STDOUT)
                else:p=subprocess.CompletedProcess(cmd,0)
        if p.returncode:
            tail=(R/(name+'.log')).read_text(errors='replace')[-4000:]
            if any(k in tail for k in ['UnStableError','unstable physical handoff','prefix ended','tmp.usd','ArticulationRootAPI']):
                (R/(name+'.skip')).write_text(tail)
                return None
            raise RuntimeError(tail)
    r=summarize(path)
    if r['start']['task']!=task or r['layout']!=spec['layout'] or r['seed']!=spec['seed']:raise ValueError('Wrong rollout')
    return r

def collect(g):
    rows=[]
    started=time.monotonic()
    previous={str(path) for path in R.glob('branch*.json.gz')}
    order=list(range(100))
    # Fill one fresh vector batch before resuming any partial group.
    if os.getenv('VECTOR')=='1':
        for j in range(99):
            found=sum(any((R/f'branch{k:03}{suffix}').exists() for suffix in ('.json.gz','.skip')) for k in range(3*j,3*j+3))
            if found in (1,2) and not (R/f'plan{j+1}.json').exists():
                order[j:j+2]=[j+1,j]
                break
    for number,group in enumerate(order):
        i=group*3
        group,idx=divmod(i,3)
        name=f'branch{i:03}'
        spec=dict(layout=20+(group+(2 if task=='hang_mugs' else 0))%10,seed=51000+g*1000+group,idx=idx)
        planfile=R/f'plan{group}.json'
        if idx==0 and not planfile.exists():
            if group>=20 and group%3:
                eligible=[r for r in rows if not r['prefix'] and r['level']>=1 and r['layout']==spec['layout']]
                if eligible:
                    parent=max(eligible,key=lambda r:r['level'])
                    bank=candidates(read(parent['file'])['rows'],0)
                    if bank:spec.update(parent=parent['file'],prefix=bank[-1]['step'],seed=parent['seed'])
            save(planfile,spec)
        def run(j):
            key=f'branch{i+j:03}'
            if (R/(key+'.skip')).exists():return None
            return trial(key,dict(load(planfile),idx=j+group*3 if j else 0))
        with ThreadPoolExecutor(int(os.getenv('WORKERS','2'))) as pool:
            rows.extend(r for r in pool.map(run,range(3)) if r)
        i+=2
        if i%3==2:
            windows=replay(rows)
            counts,ready=trigger(rows,windows)
            status('collect',task=task,attempts=(number+1)*3,actions_per_min=round(60*sum(r['steps'] for r in rows if r['file'] not in previous)/max(1,time.monotonic()-started),1),**counts)
            if number>=2 and not rows:raise RuntimeError('No stable starts')
            if ready:
                old=[]
                for path in sorted(root.glob('gen*/mix.json')):
                    if path.parent!=R:old.extend(load(path)['new'])
                save(R/'mix.json',dict(new=windows,old=old))
                return
            if '--collect' in sys.argv and (D/('mugs' if task=='plug_in_charger' else 'runs')/'gen0/mix.json').exists():return
    raise RuntimeError('No training trigger after 300 attempts')

def evaluate(g,confirm):
    pairs=[]
    for i in range(80 if confirm else 40):
        seed=100000+g*1000+int(confirm)*100+i
        spec=dict(seed=seed,layout=i%10,idx=0)
        names=['teacher'+str(seed),'candidate'+str(seed)]
        if any((R/(n+'.skip')).exists() for n in names):continue
        if i%2:names.reverse()
        rows=[trial(name,spec) for name in names]
        if None in rows:continue
        if i%2:rows.reverse()
        try:pairs.append(pair(*rows))
        except ValueError:continue
        decision=gate(pairs,confirm)
        status('confirm' if confirm else 'screen',pairs=len(pairs),decision=decision)
        if decision!='pending':
            save(R/('confirmation.json' if confirm else 'screen.json'),dict(decision=decision,pairs=pairs))
            return decision
    raise RuntimeError('Insufficient matched pairs')

def cycle(g):
    if not (R/'mix.json').exists():collect(g)
    if not (R/'candidate.pt').exists():
        status('train')
        subprocess.run([sys.executable,D/'cycle_server.py','fit'],check=True,timeout=5400)
    if not load(R/'fit.json')['retention']:return 'reject'
    if evaluate(g,False)=='confirm':return evaluate(g,True)
    return 'reject'

def main():
    global R
    if '--collect' in sys.argv:
        R=root/'gen0'
        R.mkdir(exist_ok=True)
        if not (R/'source.json').exists():save(R/'source.json',None)
        if load(R/'source.json') or (R/'candidate.pt').exists():raise ValueError('Expected original policy')
        if not (R/'mix.json').exists():
            if os.getenv('RESIDENT')=='1':
                import resident
                resident.run(sys.modules[__name__])
            else:collect(0)
        return
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if '--rollback' in sys.argv:
            publish(root,None,'rollback')
            return
        for g in range(int(os.getenv('GENERATIONS','5'))):
            R=root/f'gen{g}'
            R.mkdir(exist_ok=True)
            if (R/'done.json').exists():continue
            current=load(root/'policy.json',[None])[-1]
            if not (R/'source.json').exists():save(R/'source.json',current)
            if load(R/'source.json')!=current:
                if current and current['file']==str(R/'candidate.pt') and load(R/'confirmation.json',{}).get('decision')=='promote':
                    save(R/'done.json','promote')
                    continue
                raise RuntimeError('Policy changed during generation')
            os.environ['CYCLE']=str(R)
            with (R/'server.log').open('w') as log:
                p=subprocess.Popen([sys.executable,'-u',D/'cycle_server.py'],stdout=log,stderr=subprocess.STDOUT)
                try:
                    for _ in range(150):
                        if p.poll()!=None:raise RuntimeError('Server failed')
                        if 'READY' in (R/'server.log').read_text():break
                        time.sleep(3)
                    else:raise TimeoutError('Server')
                    decision=cycle(g)
                    if decision=='promote':publish(root,R/'candidate.pt',decision)
                    save(R/'done.json',decision)
                    status(decision)
                finally:
                    p.terminate()
                    p.wait(timeout=60)
if __name__=='__main__':main()

