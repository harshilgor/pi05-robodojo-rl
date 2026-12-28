"""Read only completed, atomically published training episodes."""
from pathlib import Path
import gzip,json,statistics
def physical(d):
    r=d['rows']
    targets=['charger'] if r[0]['family']=='20' else ['mug0','mug1','mug2']
    held={k:0 for k in targets}
    longest=0
    import math
    for row in r[d['prefix']+1:]:
        for k in targets:
            obj=row['objects'][k][:3]
            grip=any(row['state'][i*7+6]<.85 and math.dist(hand,obj)<.09 for i,hand in enumerate(row['hands']))
            held[k]=held[k]+1 if grip and obj[2]-r[0]['objects'][k][2]>=.03 else 0
            longest=max(longest,held[k])
    return longest

def report(root):
    for task,folder in [('plug_in_charger','runs'),('hang_mugs','mugs')]:
        rows=[]
        for p in sorted((root/folder).glob('gen*/branch*.json.gz')):
            with gzip.open(p,'rt') as f:d=json.load(f)
            assert d['rows'][0]['task']==task and d['rows'][0]['domain']['split']=='train'
            s=d['stats']
            rows.append(dict(episode=p.parent.name+'/'+p.name,actions=s['steps'],success=s['success'],reward=s['net'],longest_lift=physical(d),
                components={k:round(sum(x[i] for x in s['components']),6) for i,k in enumerate(s['terms'])}))
        values=[r['reward'] for r in rows]
        print(json.dumps(dict(task=task,episodes=len(rows),actions=sum(r['actions'] for r in rows),
            longest_lift=max((r['longest_lift'] for r in rows),default=0),
            lift_10_steps=sum(r['longest_lift']>=10 for r in rows),native_successes=sum(r['success'] for r in rows),total=sum(values) if rows else None,
            mean=statistics.mean(values) if rows else None,best=max(values,default=None),last=rows[-3:]),indent=1))
if __name__=='__main__':report(Path(__file__).resolve().parent)

