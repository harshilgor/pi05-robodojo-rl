"""Read-only dashboard snapshot. Serve completed camera observations only."""
import base64,io,json,gzip,re,time,statistics
from pathlib import Path
from cycle_scores import physical
from PIL import Image
import numpy as np
D=Path(__file__).resolve().parent

def footage(path):
    frames=[]
    with np.load(path.with_name(path.name[:-8]+'.npz')) as f:
        for key in sorted((k for k in f.files if k.endswith('_topdown_left')),key=lambda k:int(k.split('_')[0])):
            img=Image.open(io.BytesIO(f[key].tobytes()))
            img.thumbnail((384,216))
            buf=io.BytesIO()
            img.save(buf,'JPEG',quality=74)
            frames.append([int(key.split('_')[0]),base64.b64encode(buf.getvalue()).decode()])
    return frames

def read(path,default=None):
    if path.exists():return json.loads(path.read_text())
    return default

def task(root):
    paths=sorted(root.glob('gen*/branch*.json.gz'),key=lambda p:p.stat().st_mtime)
    episodes=[]
    for p in paths:
        with gzip.open(p,'rt') as f:d=json.load(f)
        s=d['stats']
        episodes.append(dict(name=p.parent.name+'/'+d['name'],layout=d['layout'],actions=s['steps'],slots=d.get('slots',1),
            reward=round(s['net'],6),success=int(s['success']),lift=physical(d),time=int(p.stat().st_mtime),
            trace=np.cumsum(s['tick_reward']).round(5)[::25].tolist()+[round(s['net'],5)]))
    clips={}
    if paths:
        for i in {len(paths)-1,max(range(len(paths)),key=lambda j:episodes[j]['reward'])}:
            clips[episodes[i]['name']]=footage(paths[i])
    trials=[]
    for p in sorted(root.glob('gen*/teacher*.json.gz')):
        other=p.with_name(p.name.replace('teacher','candidate'))
        if not other.exists():continue
        with gzip.open(p,'rt') as f:a=json.load(f)
        with gzip.open(other,'rt') as f:b=json.load(f)
        from practice_core import matches
        if a['rows'][0]['domain']==b['rows'][0]['domain'] and matches([a['rows'][0]],b['rows'][0]):
            trials.append([a['stats']['success'],b['stats']['success'],physical(a),physical(b)])
    progress=[]
    logs=sorted(root.glob('gen*/branch*.log'),key=lambda p:p.stat().st_mtime,reverse=True)
    for p in logs[:3]:
        if time.time()-p.stat().st_mtime>70:continue
        if p.with_name(p.name.split('.')[0]+'.json.gz').exists():continue
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-4096))
            steps=re.findall(rb'env(\d+) step: \x1b\[92m(\d+)',f.read())
        if steps:
            progress=[p.name.split('.')[0],len(set(k for k,v in steps)),int(steps[-1][1])]
            break
    live=read(root/'gen0/live.json')
    if live and time.time()-live['utc']<120 and not (root/('gen0/'+live['name']+'.timing')).exists():
        progress=[live['name'],live['slots'],live['step']]
    return dict(episodes=episodes,clips=clips,trials=trials,progress=progress,
        phase=read(root/'status.json',{}),promotions=len(read(root/'policy.json',[None]))-1,
        fitted=len(list(root.glob('gen*/candidate.pt'))),fallback=any(root.glob('gen*/vector.disabled')))

def snapshot():
    gpu=[list(map(float,l.split(',')[1:3])) for l in (D/'gpu.csv').read_text().splitlines()[-30:] if l.count(',')==3]
    tasks=[task(D/k) for k in ['runs','mugs']]
    times=[e['time'] for t in tasks for e in t['episodes']]
    batches=[]
    for folder in ['runs','mugs']:
        for line in (D/folder/'campaign.log').read_text().splitlines():
            if not line.startswith('VECTOR '):continue
            _,branch,code,elapsed=line.split()
            n=int(branch[6:])
            eps=[e for t in [tasks[int(folder=='mugs')]] for e in t['episodes'] if e['slots']==3 and e['name'].split('/')[-1] in {f'branch{j:03}' for j in range(n,n+3)}]
            if code=='0' and len(eps)==3:batches.append([sum(e['actions'] for e in eps),float(elapsed)])
        for log in (D/folder/'gen0').glob('branch*.log'):
            with log.open('rb') as f:
                f.seek(max(0,log.stat().st_size-512))
                match=re.search(rb'PARTIAL_VECTOR (\d+) 0 ([0-9.]+)',f.read())
            if match:
                n=int(match[1])
                eps=[e for e in tasks[int(folder=='mugs')]['episodes'] if e['slots']==2 and e['name'].split('/')[-1] in {f'branch{j:03}' for j in (n,n+1)}]
                if len(eps)==2:batches.append([sum(e['actions'] for e in eps),float(match[2])])
        worker=None
        for marker in sorted((D/folder/'gen0').glob('*.timing')):
            info=read(marker)
            batches.append([info['count'],info['end']-info['start']])
    return dict(utc=int(time.time()),tasks=tasks,gpu=gpu,batches=batches)
if __name__=='__main__':print('window.updateRun('+json.dumps(snapshot(),separators=(',',':'),allow_nan=False)+');')

