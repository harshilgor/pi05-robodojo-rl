"""Compare completed simulator collection, including scene startup and serialization."""
import gzip,json
from datetime import datetime,timezone
from pathlib import Path
D=Path(__file__).resolve().parent

def measure(paths,start,stop):
    count=0
    episodes=[]
    for path in paths:
        with gzip.open(path,'rt') as f:d=json.load(f)
        assert d['rows'][0]['domain']['split']=='train'
        assert d['stats']['steps']==len(d['rows'])-1-d['prefix']
        assert path.with_name(path.name[:-8]+'.npz').is_file()
        count+=d['stats']['steps']
        episodes.append((d['name'],d.get('slot'),d['stats']['success'],round(d['stats']['net'],4)))
    gpu=[]
    for line in (D/'gpu.csv').read_text().splitlines():
        t,usage,mem,power=line.split(',')
        ts=datetime.strptime(t,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
        if start<=ts<=stop:gpu.append((int(usage),int(mem)))
    return dict(episodes=episodes,actions=count,seconds=round(stop-start,1),actions_hour=round(count*3600/(stop-start)),
        gpu_avg=round(sum(u for u,m in gpu)/len(gpu),1) if gpu else None,
        peak_mib=max((m for u,m in gpu),default=None))

if __name__=='__main__':
    baseline=[D/f'{folder}/gen0/branch{i:03}.json.gz' for folder,idx in [('runs',3),('mugs',0)] for i in (idx,idx+1)]
    start=datetime.fromisoformat('2026-12-24T14:30:47+00:00').timestamp()
    print('previous',measure(baseline,start,max(p.stat().st_mtime for p in baseline)))
    for directory in ('runs','mugs'):
        for gen in (D/directory).glob('gen*'):
            for line in (D/directory/'campaign.log').read_text().splitlines():
                if not line.startswith('VECTOR '):continue
                _,name,code,elapsed=line.split()
                if int(code):continue
                i=int(name[6:])
                paths=[gen/f'branch{j:03}.json.gz' for j in range(i,i+3)]
                end=(gen/(name+'.vector.log')).stat().st_mtime
                print(directory,measure(paths,end-float(elapsed),end))

