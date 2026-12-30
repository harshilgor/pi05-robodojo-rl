"""Audit dense signals across recorded training episodes, excluding replayed warm-ups."""
import csv,sys,json,gzip
from pathlib import Path
from reward_climb import score,positive
from collections import Counter
import numpy as np

def replay(dest):
    dest.mkdir(exist_ok=True,parents=True)
    windows=[]
    trajectories=[]
    for source in ('practice1','practice2','hybrid'):
        for file in sorted((Path('results')/source/'report').glob('*/*.json.gz')):
            data=json.loads(gzip.decompress(file.read_bytes()))
            meta=data['summary']
            rows=data['rows']
            assert meta['layout']>=20 and rows[0]['domain']['split']=='train'
            result=score(rows,meta['prefix'])
            assert result['steps']==meta['steps']
            selected=positive(result)
            key=dict(source=source,task=meta['task'],layout=meta['layout'],episode=meta['episode'])
            trajectories.append(dict(**key,steps=meta['steps'],success=meta['success'],net=result['net'],
                positive_windows=len(selected),reason=meta['reason']))
            for c in result['chunks']:
                windows.append(dict(**key,**c,local_positive=c in selected))
    for name,items in [('episodes',trajectories),('chunks',windows)]:
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader();w.writerows(items)
    print(len(trajectories),len(windows),sum(c['n'] for c in windows),Counter(c['task'] for c in windows if c['local_positive']))
if __name__=='__main__':replay(Path(sys.argv[1]))
