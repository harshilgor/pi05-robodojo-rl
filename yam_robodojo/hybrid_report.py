"""Summarize paired critic runs and suggest a training-only curriculum."""
import json,csv
import numpy as np
from hybrid_data import OUT,TASKS,FAMILIES

def report():
    docs=[json.loads((OUT/(prefix+'evaluation.json')).read_text()) for prefix in ('all10_','s43_','s44_')]
    result={}
    for k in docs[0]['models']:
        vals=[d['models'][k] for d in docs]
        result[k]={key:[row[key] for row in vals] for key in ('q25','q100','advantage25','advantage100','near_unit_fraction')}
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    # Only training episodes may inform the next collection priorities.
    with np.load(OUT/'sim.npz') as z: data=dict(z)
    with np.load(OUT/'all10_asymmetric/scores.npz') as scores:train=scores['eligible']
    plans=[]
    for i,k in enumerate(FAMILIES):
        mask=train&(data['task']==i)
        failed=int((data['terminated'][mask] & (data['reward'][mask]<0)).sum())
        signal=int((abs(data['reward'][mask & ~data['terminated']])>.001).sum())
        plans.append(dict(task=TASKS[k],train_layouts=sorted(map(int,set(data['layout'][mask]))),
            training_chunks=int(mask.sum()),native_failures=failed,nonterminal_signal=signal,
            focus='audit stage predicates and replay a verified prefix' if signal==0 else 'recover from a verified intermediate state',
            priority=1+int(failed>0)+int(signal==0)))
    (OUT/'curriculum.json').write_text(json.dumps(sorted(plans,key=lambda p:-p['priority']),indent=2))
    print({k:round(np.mean(v['advantage100']),3) for k,v in result.items()})

if __name__=='__main__':report()
