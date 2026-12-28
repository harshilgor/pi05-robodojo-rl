"""Recompute dense rewards from stored telemetry and audit selected training samples."""
import json,gzip,csv,sys
from pathlib import Path
from reward_climb import score,positive,paired_result
from practice_core import matches
import numpy as np

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def audit(path):
    raw=read(path)
    stats=score(raw['rows'],raw['prefix'])
    first=raw['rows'][0]
    assert first['domain']['split']==('train' if raw['name'].startswith('branch') else 'validation')
    assert np.isclose(stats['net'],raw['stats']['net'])
    return raw,stats

def control_stats(raw):
    rows=raw['rows'][raw['prefix']+1:]
    z0=raw['rows'][0]['objects']['charger'][2]
    held=[]; peak=0;run=0
    for row in rows:
        obj=np.array(row['objects']['charger'][:3])
        distance=np.linalg.norm(np.array(row['hands'])-obj,axis=1)
        grip=np.array(row['state'])[[6,13]]
        ok=obj[2]-z0>=.03 and np.any((distance<.09)&(grip<.85))
        run=run+1 if ok else 0
        peak=max(run,peak)
        held.append(ok)
    return dict(longest_lift=peak,lift_ticks=sum(map(int,held)),lift_last10=bool(len(held)>=10 and all(held[-10:])),
        clip_ticks=sum(bool(r['clipped_indices']) for r in rows))

def main(root):
    report=root/'report'
    episodes={}
    for p in sorted(report.glob('*.json.gz')):
        raw,s=audit(p)
        episodes[raw['name']]=(raw,s)
        print(raw['name'],s['reason'],s['steps'],round(s['net'],5),round(s['peak']['lift'],4),round(s['peak']['transport'],4))
    train=json.loads((report/'training.json').read_text())
    rejected=[]
    changed=[]
    for w in train['windows']:
        raw,s=episodes[w['branch']]
        assert raw['layout']==20 and raw['variant']=='teacher' and w['branch'].startswith('branch')
        c=next((c for c in positive(s) if c['t']==w['t']),None)
        if not c:rejected.append(w)
        else:
            ranking=json.loads((report/'ranking.json').read_text())
            rank=next(i for i,v in enumerate(ranking) if v['name']==w['branch'])
            if not np.isclose(w['weight'],c['weight']/(rank+1)):changed.append(w)
    pairs=[]
    rows=[]
    missing=[]
    for layout in range(4 if root.name!='climb1' else 2):
        if not all(k+str(layout) in episodes for k in ('teacher','candidate')):
            missing.append(layout)
            continue
        a,b=episodes['teacher'+str(layout)],episodes['candidate'+str(layout)]
        f,g=a[0]['rows'][0],b[0]['rows'][0]
        same=matches([f],g) and f['domain']==g['domain'] and a[0]['instruction']==b[0]['instruction']
        pairs.append((a[1],b[1],same))
        for raw,s in (a,b):
            rows.append(dict(layout=layout,matched=same,variant=raw['variant'],steps=s['steps'],success=s['success'],
                net=s['net'],**control_stats(raw),**{'peak_'+k:v for k,v in s['peak'].items()},**{'end_'+k:v for k,v in s['end'].items()}))
    if not rows:raise RuntimeError('No complete comparisons')
    with (root/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    result=dict(missing=missing,decision="incomplete" if missing else paired_result(pairs),selected=len(train['windows']),now_rejected=rejected,
        reweighted=changed,matched=[bool(x[-1]) for x in pairs],source_checkpoint=train['teacher'])
    print(result)
    (root/'decision.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main(Path(sys.argv[1]))

