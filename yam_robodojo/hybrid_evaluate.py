"""Compare equal-sized critics using only held-out simulator layouts."""
import csv,json,sys
import numpy as np
from scipy.stats import spearmanr
from hybrid_data import OUT,TASKS,FAMILIES

def evaluate(prefix):
    with np.load(OUT/'sim.npz') as f: d=dict(f)
    meta=json.loads((OUT/'manifest.json').read_text())
    table=[]
    comparison={}
    common=None
    for mode in ['state','visual','asymmetric']:
        model=OUT/(prefix+mode)
        with np.load(model/'scores.npz') as scores:
            mask=~scores['eligible']
            if common is None:common=mask
            np.testing.assert_array_equal(mask,common)
            for t in range(10):
                assert not set(d['layout'][(d['task']==t)&mask]).intersection(d['layout'][(d['task']==t)&~mask])
            for origin in [False,True]:
                for t in range(10):
                    for ep in np.unique(d['episode'][mask&(d['task']==t)&(d['exploratory']==origin)]):
                        ix=np.flatnonzero(mask&(d['task']==t)&(d['episode']==ep)&(d['exploratory']==origin))
                        assert np.all(np.diff(d['offset'][ix])==25)
                        rec=dict(model=mode,task=TASKS[FAMILIES[t]],layout=int(d['layout'][ix[0]]),
                            episode=int(ep),exploratory=origin,chunks=len(ix))
                        for h in [1,4]:
                            # Full, nonterminal 25- and 100-action intervals only. No synthetic tail rewards.
                            valid=[]; observed=[]
                            for j in range(len(ix)-h+1):
                                window=ix[j:j+h]
                                if not d['mask'][window].all() or d['terminated'][window].any():continue
                                valid.append(window[0])
                                observed.append(sum(d['reward'][k]*.997**(25*i) for i,k in enumerate(window)))
                            for metric in ['q','advantage']:
                                vals=scores[metric][valid]
                                corr=None
                                if len(vals)>=5 and np.ptp(observed)>1e-6 and np.ptp(vals)>1e-8:
                                    corr=float(spearmanr(vals,observed).statistic)
                                rec[metric+str(h*25)]=corr
                        table.append(rec)
            weights=scores['weights'][~mask]
            summary=dict(heldout_chunks=int(mask.sum()),heldout_episodes=sum(r['model']==mode for r in table),
                near_unit_fraction=float(np.mean(abs(weights-1)<=.1)))
            for key in ['q25','q100','advantage25','advantage100']:
                values=[r[key] for r in table if r['model']==mode and r[key]!=None]
                summary[key]=float(np.mean(values)) if values else None
                summary[key+'_episodes']=len(values)
            comparison[mode]=summary
    with (OUT/(prefix+'evaluation.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0]); w.writeheader(); w.writerows(table)
    result=dict(models=comparison,sim_successes=sum(e['success'] for e in meta['sim']),
        decision='research_only',reason='No native success versus near-miss discrimination established')
    (OUT/(prefix+'evaluation.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))
if __name__=='__main__': evaluate(sys.argv[1] if len(sys.argv)>1 else '')
