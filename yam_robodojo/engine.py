"""Durable charger replay and promotion rules. Run from the campaign directory."""
import json, math, os, gzip, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from climb_report import read,control_stats
from reward_climb import positive,score
from practice_core import matches,candidates
from yam_domain import split

def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,indent=1))
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def summarize(path):
    d=read(path)
    rows=d['rows']
    first=rows[0]
    p=d['prefix']
    s=score(rows,p)
    if first['layout']!=d['layout'] or first['family'] not in ('05','20') or first['domain']['split']!=split(d['layout']):
        raise ValueError('Invalid scene')
    if first['family']=='05':
        # Count continuous hold of one mug only. Switching between mugs cannot extend it.
        def per_mug(label):
            return control_stats(dict(d,rows=[dict(r,objects={'charger':r['objects'][label]}) for r in rows]))
        mugs=[per_mug(f'mug{i}') for i in range(3)]
        controls=max(mugs,key=lambda m:m['longest_lift']).copy()
        controls['lift_last10']=any(m['lift_last10'] for m in mugs)
    else:controls=control_stats(d)
    level=4 if s['success'] else max([0]+[x['level'] for x in candidates(rows,path.stem) if x['step']>p])
    windows=[]
    if s['reason']!='native_failure':
        for c in positive(s):
            j=p+c['t']
            if sum(bool(r['clipped_indices']) for r in rows[j+1:j+26])<=12:
                windows.append([c['t'],c['utility']])
    return dict(file=str(path),layout=d['layout'],seed=d['seed'],parent=d.get('parent',''),variant=d['variant'],
                start=rows[p],prefix=p,success=s['success'],level=level,steps=s['steps'],net=s['net'],
                failure=s['reason']=='native_failure',windows=windows,**controls)

def replay(records):
    groups=defaultdict(list)
    for r in records:
        if split(r['layout'])!='train' or r['variant']!='teacher':raise ValueError('Replay contamination')
        groups[r['start']['task'],r['layout'],r['seed'],r['prefix'],r['parent']].append(r)
    out=[]
    for group in groups.values():
        for r in group:
            peers=[x for x in group if matches([x['start']],r['start'])]
            if len(peers)<2 or r['failure']:continue
            for t,u in r['windows']:
                values=[dict(x['windows']).get(t,0.) for x in peers]
                advantage=u-float(np.median(values))
                if advantage<0 and not r['success']:continue
                w=math.exp(min(2.,max(-2.,advantage/.025)))
                out.append([r['file'],t,min(10.,w*(2 if r['success'] else 1))])
    return out

def trigger(rows,windows):
    usable={w[0] for w in windows}
    good=[r for r in rows if r['file'] in usable]
    wins=len({r['layout'] for r in good if r['success']})
    counts=dict(actions=sum(r['steps'] for r in rows),episodes=len(rows),windows=len(windows),
                layouts=len({r['layout'] for r in rows}),domains=len({(r['layout'],r['seed']) for r in rows}),
                wins=wins,skill=max([0]+[r['level'] for r in good]))
    a,n,w,l,d,_,s=counts.values()
    return counts,wins>=5 or (a>=50000 and n>=50 and w>=250 and l>=10 and d>=20 and s>=2)

def pair(a,b):
    if (a['variant'],b['variant'])!=('teacher','candidate') or split(a['layout'])!='validation' or a['prefix'] or b['prefix']:
        raise ValueError('Invalid evaluation')
    if a['start']['domain']!=b['start']['domain'] or not matches([a['start']],b['start']):
        raise ValueError('Different starts')
    return a,b

def gate(pairs,confirm=False):
    if len({(a['layout'],a['seed']) for a,b in pairs})< (50 if confirm else 20):return 'pending'
    def delta(key):return sum(b[key]-a[key] for a,b in pairs)
    if delta('failure')>0 or delta('clip_ticks')>0 or delta('success')<0:return 'reject'
    if any(a['success'] and not b['success'] for a,b in pairs):return 'reject'
    if sum(a['lift_last10'] and not b['lift_last10'] for a,b in pairs)>sum(b['lift_last10'] and not a['lift_last10'] for a,b in pairs):return 'reject'
    base=sum(a['level'] for a,b in pairs)
    if delta('level')<max(1,.10*base):return 'reject'
    key='success' if any(a['success'] or b['success'] for a,b in pairs) else 'level'
    wins=sum(b[key]>a[key] for a,b in pairs)
    n=wins+sum(b[key]<a[key] for a,b in pairs)
    prob=sum(math.comb(n,i) for i in range(wins,n+1))/2**n
    if prob>(.05 if confirm else .25):return 'reject'
    return 'promote' if confirm else 'confirm'

def publish(root,model,decision):
    state=root/'policy.json'
    history=json.loads(state.read_text()) if state.exists() else [None]
    if decision=='rollback':
        if len(history)<2:raise ValueError('At original')
        history.pop()
    elif decision=='promote':
        history.append(dict(file=str(model.resolve()),sha=digest(model)))
    else:raise ValueError('Unapproved')
    save(state,history)

