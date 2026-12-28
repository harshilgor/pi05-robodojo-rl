"""Check matched starts and score frozen target critics on validation trajectories."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.stats import spearmanr
from practice_iql import mlp

torch.set_num_threads(2)
out=Path('results/iql/all10/phase1')
ck=torch.load(out.parent/'iql.pt',weights_only=True)
ids=ck['meta']['contexts']
sm,sd,am,ad=ck['normalization']
n=28+len(ids)
q=nn.ModuleList([mlp(n+375,1) for _ in range(2)])
q.load_state_dict(ck['target'])
v=mlp(n,1)
v.load_state_dict(ck['value'])

def match(a,b):
    if a['instruction']!=b['instruction'] or a['seed']!=b['seed']:return False
    f,g=a['start'],b['start']
    if f['domain']!=g['domain'] or not np.allclose(f['state'],g['state'],atol=.025,rtol=0):return False
    if f['objects'].keys()!=g['objects'].keys():return False
    for k,p in f['objects'].items():
        other=g['objects'][k]
        if np.linalg.norm(np.subtract(p[:3],other[:3]))>.008 or abs(np.dot(p[3:],other[3:]))<.996:return False
    return True

def save(name,data):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

episodes=[]
scores=[]
longer=torch.load(out.parent.parent/'critic120/iql.pt',weights_only=True)
assert all(torch.equal(t,longer['actor'][k]) for k,t in ck['actor'].items())
import copy
q2,v2=copy.deepcopy(q),copy.deepcopy(v)
q2.load_state_dict(longer['target'])
v2.load_state_dict(longer['value'])
for folder in sorted((out/'report').iterdir()):
    if not folder.is_dir():continue
    for layout in (0,1):
        paths=[folder/f'{layout}_{k}.json' for k in ['pi','iql']]
        if not all(p.exists() for p in paths):
            print('Missing',folder,layout)
            continue
        pair=[json.loads(p.read_text()) for p in paths]
        matched=match(*pair)
        for d in pair:
            rows=d['rows']
            potentials=[d['initial']]+[r['p'] for r in rows]
            value=np.array([sum(p.values()) for p in potentials])
            key=dict(task=d['task'],layout=layout,policy=d['policy'],matched=matched,unseen=d['unknown'])
            episodes.append(dict(**key,steps=len(rows),reason=d['reason'],success=d['success'],
                gain=value.max()-value[0],end=value[-1]-value[0],
                clipped=sum(bool(r['clip']) for r in rows),**{k:max(p[k] for p in potentials) for k in potentials[0]}))
            if not matched or d['unknown']:continue
            idx=ids.index((d['task'],d['instruction']))
            for j in range(0,len(rows)-24,25):
                if j+25==len(rows) and d['reason'] in ('success','native_failure'):continue
                state=rows[j-1]['state'] if j else d['start']['state']
                prev=rows[j-1]['cmd'] if j else state
                x=torch.cat([(torch.tensor(state+prev,dtype=torch.float32)-sm)/sd,torch.eye(len(ids))[idx]])
                a=torch.tensor([f['cmd'] for f in rows[j:j+25]],dtype=torch.float32)
                xa=torch.cat([x,((a-am)/ad).flatten(),torch.ones(25)])
                with torch.no_grad():
                    z=min(net(xa).item() for net in q)
                    adv=z-v(x).item()
                    z2=min(net(xa).item() for net in q2)
                    adv2=z2-v2(x).item()
                future=None
                if j+100<=len(rows) and not (j+100==len(rows) and d['reason'] in ('native_failure','success')):
                    future=.997**100*value[j+100]-value[j]
                scores.append(dict(**key,step=j,q=z,adv=adv,q120=z2,adv120=adv2,future=future,reward=.997**25*value[j+25]-value[j],
                    change=value[j+25]-value[j],lift=potentials[j+25]['lift']-potentials[j]['lift']))
save('physical.csv',episodes)
save('validation_critics.csv',scores)
for policy in ('pi','iql'):
    valid=[e for e in episodes if e['matched'] and not e['unseen'] and e['policy']==policy]
    print(policy,len(valid),'wins',sum(e['success'] for e in valid),'clip',sum(e['clipped'] for e in valid),
          'steps',sum(e['steps'] for e in valid),'failures',sum(e['reason']=='native_failure' for e in valid))
    for metric in ['gain','end','lift','carry','insert','stage','push']:
        print(metric,round(np.mean([e[metric] for e in valid]),6),sum(e[metric]>.001 for e in valid))
    sub=[s for s in scores if s['policy']==policy]
    print('validation full nonterminal chunks',len(sub))
    for k in ['q','adv','q120','adv120']:
        print(k, {y:round(float(spearmanr([s[k] for s in sub],[s[y] for s in sub]).statistic),3) for y in ['reward','change','lift']})
    for metric in ['reward','future']:
        vals=[]
        for e in valid:
            subset=[s for s in sub if e['task']==s['task'] and e['layout']==s['layout'] and s[metric] is not None]
            r=[s[metric] for s in subset]
            if len(r)<5 or np.ptp(r)<1e-6:continue
            vals.append([spearmanr([s[k] for s in subset],r).statistic for k in ('q','q120','adv','adv120')])
        print('within-episode mean rank',metric,len(vals),np.mean(vals,axis=0))
for a,b in zip(episodes[::2],episodes[1::2]):
    print(a['task'],a['layout'],a['matched'],a['unseen'],round(a['gain'],4),round(b['gain'],4))

