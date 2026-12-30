"""Join raw replay, three-camera features and expert actions without inventing rewards."""
import json,hashlib,gzip,re
from pathlib import Path
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/hybrid'
H=ROOT/'data/residual_learning'
TASKS=dict(zip('03 05 13 17 20 21 28 34 35 39'.split(),
    'pack_objects_into_box hang_mugs cover_blocks press_by_number plug_in_charger insert_tubes classify_objects play_stacking_toy align_blocks classify_objects_by_language'.split()))
FAMILIES=list(TASKS)
LABELS=('box car electric_toothbrush hammer shoe cup_holder mug0 mug1 mug2 blue green red cup0 cup1 cup2 '
    'button0 button1 button2 num0 num1 charger socket slot tube0 tube1 tube2 basket0 basket1 basket2 '
    'stack_base target cube0 cube1 cube2').split()+[f'block{i}' for i in range(10)]+[f'cat{i}_{j}' for i in range(3) for j in range(10)]

def context(family,prompt):
    words=re.findall('[a-z0-9_]+',prompt.lower())
    v=np.zeros(256,np.float32)
    for text in words+[a+' '+b for a,b in zip(words,words[1:])]:
        key=hashlib.sha256(text.encode()).digest()
        v[key[0]]+=1 if key[1]%2 else -1
    return np.r_[np.eye(10,dtype=np.float32)[FAMILIES.index(family)],v/max(np.linalg.norm(v),1)]

def privileged(row):
    # No future observations, score, terminal flag, source, seed or layout.
    hands=np.array(row['hands'],np.float32)
    slots=np.zeros((len(LABELS),10),np.float32)
    for k,pose in row['objects'].items():
        j=LABELS.index(k)
        slots[j]=np.r_[pose,np.linalg.norm(hands-pose[:3],axis=1),1]
    events=row['events']
    return np.r_[hands.flatten(),slots.flatten(),float(events.get('aligned',False)),
        len(events.get('pushed',[])),len(events.get('lifted',[])),len(events.get('inserted',[])),
        row.get('remaining',-1)].astype(np.float32)

def human():
    meta=json.loads((H/'manifest.json').read_text())
    assert meta['checkpoint'].endswith('/11000') and meta['ema'] and meta['stride']==25
    train={e['id']:e for e in meta['episodes'] if e['split']=='train'}
    with np.load(H/'train.npz') as z:
        data={k:z[k] for k in ['vision','expert','prev','state','frame','mask','task','episode','valid']}
    assert set(data['episode'])==set(train) and len(train)==400
    contexts=[]
    for i,t in zip(data['episode'],data['task']):
        assert meta['tasks'][t]==train[i]['task']
        contexts.append(context(train[i]['task'][-2:],train[i]['instruction']))
    assert np.array_equal(data['mask'],np.arange(25)<data['valid'][:,None])
    assert data['mask'].sum()==sum(e['length'] for e in train.values())
    prev=np.arange(len(contexts))-1
    first=data['frame']==0
    prev[first]+=1
    assert np.all(data['episode'][prev]==data['episode'])
    assert np.all(data['frame'][prev]==np.maximum(0,data['frame']-25))
    return dict(vision=data['vision'],history=data['vision'][prev],context=np.stack(contexts),
        state=np.c_[data['state'],data['prev']],actions=data['expert'],mask=data['mask'],
        task=data['task'],episode=data['episode'],offset=data['frame']),meta

def simulation(report,source,features,checkpoint):
    for path in sorted((report/'replay').glob('*.npz')):
        with np.load(path) as z: d=dict(z)
        key=source+'_'+path.stem
        task=str(d['task'])
        i=int(d['episode'])
        folder=report/task
        log=json.loads(gzip.decompress((folder/f'{i}.json.gz').read_bytes()))
        s=log['summary']
        rows=log['rows']
        fam=rows[0]['family']
        assert TASKS[fam]==task and s['layout']>=20 and rows[0]['domain']['split']=='train'
        assert s.get('origin','auto')==('exploratory' if source=='explore' else 'auto')
        assert str(d['checkpoint'])==checkpoint==log['checkpoint']
        with np.load(features/f'{key}.npz') as z:
            visual=z['vision']
            assert str(z['checkpoint'])==checkpoint
            assert str(z['sha'])==hashlib.sha256((folder/f'{i}.npz').read_bytes()).hexdigest()
            times=z['offsets']
        assert np.array_equal(times[:-1],d['offset']) and np.array_equal(times[1:],d['next_offset'])
        assert visual.shape==(len(times),1536)
        priv=np.stack([privileged(rows[s['prefix']+t]) for t in times])
        n=len(times)-1
        mask=d['mask']
        final=d['actions'][np.arange(n),mask.sum(1)-1]
        assert not (d['terminated'] & d['truncated']).any()
        np.testing.assert_allclose(d['discount'],np.where(d['terminated'],0.,.997**mask.sum(1)))
        if source=='explore':
            assert rows[0]['domain']['version']==2
            assert all('perturbation' in rows[s['prefix']+t+1] for t in times[:-1])
        yield dict(vision=visual[:-1],history=visual[np.maximum(0,np.arange(n)-1)],next_vision=visual[1:],
            state=np.c_[d['state'],d['previous']],next_state=np.c_[d['next_state'],final],
            actions=d['actions'],mask=mask,priv=priv[:-1],next_priv=priv[1:],reward=d['reward'],
            discount=d['discount'],terminated=d['terminated'],truncated=d['truncated'],
            context=np.tile(context(fam,log['instruction']),(n,1)),task=np.full(n,FAMILIES.index(fam)),
            episode=np.full(n,i),layout=np.full(n,s['layout']),offset=times[:-1],
            exploratory=np.full(n,source=='explore')),dict(key=key,task=task,layout=s['layout'],
            success=s['success'],reason=s['reason'],actions=s['steps'],chunks=n,source=source,
            domain=rows[0]['domain'],instruction=log['instruction'],prefix=s['prefix'])

def build():
    expert,meta=human()
    features=OUT/'report/features'
    records=[]
    info=[]
    for folder,source in [(ROOT/'results/practice1/report','auto'),(ROOT/'results/practice2/report','auto'),(OUT/'report','explore')]:
        for record,summary in simulation(folder,source,features,meta['checkpoint']):
            records.append(record)
            info.append(summary)
    assert len({s['key'] for s in info})==len(records)
    sims={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    assert set(sims['task'][sims['exploratory']])==set(range(10))
    # Reserve layout 21 where it exists. Do not split assisted starts away from their parents.
    sims['holdout']=sims['layout']==21
    assert all(np.isfinite(a).all() for data in (expert,sims) for a in data.values())
    for name,d in [('human',expert),('sim',sims)]:
        np.savez(OUT/(name+'.npz'),**d)
    summary=dict(checkpoint=meta['checkpoint'],revision=meta['revision'],tasks=TASKS,labels=LABELS,
        human=dict(episodes=len(set(expert['episode'])),chunks=len(expert['task']),actions=int(expert['mask'].sum()),
            reward_available=False),sim=info)
    (OUT/'manifest.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary['human'])
    for src in ['auto','explore']:
        print(src,[sum(s[k] for s in info if s['source']==src) for k in ['chunks','actions','success']])
    print('held out',sims['holdout'].sum())

if __name__=='__main__':build()
