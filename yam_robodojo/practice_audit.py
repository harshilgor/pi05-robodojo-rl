"""Validate complete policy episodes, then expose only autonomous action chunks."""
import csv,gzip,json,sys
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
from practice_core import matches,milestone
from yam_rewards import Progress

CAM=('topdown_left','wrist_left_left','wrist_right_left')


def read(path):
    with gzip.open(path,'rt') as f: return json.load(f)


def frames(archive,t):
    result={}
    for key in CAM:
        with Image.open(BytesIO(archive[f'{t}_{key}'].tobytes())) as pic:
            result[key]=np.array(pic.convert('RGB'))
    return result


def chunks(path):
    data=read(path)
    s=data['summary']
    rows=data['rows']
    start=s['prefix']
    with np.load(path.parent/f"{s['episode']}.npz") as archive:
        for t in range(0,s['steps'],25):
            j=min(t+25,s['steps'])
            part=rows[start+t+1:start+j+1]
            yield dict(images=frames(archive,t),next_images=frames(archive,j),
                instruction=data['instruction'],state=rows[start+t]['state'],previous=part[0]['previous'],
                actions=np.array([r['applied_action'] for r in part]),next_state=part[-1]['state'],
                reward=sum(data['gamma']**i*r['reward'] for i,r in enumerate(part)),
                discount=0 if part[-1]['terminated'] else data['gamma']**len(part),
                terminated=part[-1]['terminated'],truncated=part[-1]['truncated'],offset=t)


def audit(root):
    verified=json.loads((root/'verified.json').read_text())
    assert verified['checkpoint'].endswith('/11000') and verified['averaged'] and verified['samples']==4
    summaries=[]
    index=[]
    for state in sorted(root.glob('*/state.json')):
        db=json.loads(state.read_text())
        for s in db['history']:
            path=state.parent/f"{s['episode']}.json.gz"
            data=read(path)
            rows=data['rows']
            n=s['prefix']
            assert s==data['summary'] and len(rows)==1+n+s['steps']
            assert data['checkpoint']==verified['checkpoint']
            assert s['layout']>=20 and rows[0]['domain']['split']=='train'
            assert rows[-1]['success']==s['success'] and (rows[-1]['terminated'] or rows[-1]['truncated'])
            if n:
                parent=read(state.parent/(s['source'].split('-')[0]+'.json.gz'))
                assert matches(rows[:n+1],parent['rows'][n]) and milestone(rows[:n+1])==s['stage']
                for r,old in zip(rows[1:n+1],parent['rows'][1:n+1]):
                    assert r['phase']=='prefix' and r['applied_action']==old['applied_action']
            scorer=Progress(rows[0],data['gamma'])
            for t,r in enumerate(rows[1:],1):
                result=scorer.step(r)
                if t<=n: continue
                assert r['phase']=='policy' and abs(result['reward']-r['reward'])<1e-7
                assert np.isfinite(r['state']+r['applied_action']).all()
                if (t-n-1)%25==0:
                    np.testing.assert_allclose(r['previous'],rows[t-1].get('applied_action',rows[t-1]['state']),atol=1e-6)
                    assert r['noise']==s['seed']*100000+t-n-1
            group=('assisted' if n else 'reset')+('_success' if s['success'] else '_incomplete')
            for c in chunks(path):
                index.append(dict(path=path.relative_to(root).as_posix(),offset=c['offset'],length=len(c['actions']),
                    group=group,task=s['task'],reward=c['reward'],discount=c['discount']))
            p=rows[n+1:]
            rec=dict(**s,group=group,peak_lift=max(r['potential']['lift'] for r in p),
                peak_carry=max(r['potential']['carry'] for r in p),
                inserted=sum(bool(r['events'].get('inserted')) for r in p),
                start_potential=sum(scorer_start(rows,n)),end_potential=sum(p[-1]['potential'].values()))
            summaries.append(rec)
            print(s['task'],s['episode'],s['layout'],s['stage'],s['reason'],s['steps'],round(s['peak'],4))
        print('Rejected starts',db['rejected'])
    assert summaries
    for name,items in [('episodes',summaries),('chunks',index)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=items[0])
            w.writeheader()
            w.writerows(items)
    print(len(index),'chunks',sum(x['length'] for x in index),'policy actions')


def scorer_start(rows,n):
    from yam_rewards import potential
    return potential(rows[n],rows[0]).values()


if __name__=='__main__':
    audit(Path(sys.argv[1]))
