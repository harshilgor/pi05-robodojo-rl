from pathlib import Path
import json, hashlib, numpy as np, pyarrow.parquet as pq
out=Path(__file__).parent
splits=json.load(open(out/"evaluation_seeds.json"))["ids"]
signatures=set()
a=np.zeros((50,14)); s=a.copy(); n=0
for p in sorted(Path('data/data').glob('*/*.parquet')):
 t=pq.read_table(p,columns=['episode_index','observation.state','action'])
 ids=t['episode_index'].to_numpy()
 x,y=[t[k].combine_chunks().flatten().to_numpy().reshape(-1,14).astype(float) for k in ('observation.state','action')]
 for i in np.unique(ids):
  lo,hi=np.searchsorted(ids,[i,i+1])
  sig=hashlib.sha256(y[lo:hi].tobytes()).hexdigest()
  assert sig not in signatures
  signatures.add(sig)
  if i not in splits['validation']:continue
  m=hi-lo-49
  for k in range(50):
   e=x[lo:lo+m]-y[lo+k:lo+k+m]
   a[k]+=abs(e).sum(0);s[k]+=(e**2).sum(0)
  n+=m
r=json.load(open(out/'offline_metrics.json'))
assert len(signatures)==500 and n==r['windows']
np.testing.assert_allclose(a.mean(0)/n,r['hold']['per_axis_mae'])
np.testing.assert_allclose(np.sqrt(s.mean(0)/n),r['hold']['per_axis_rmse'])
np.testing.assert_allclose(s.mean(1)/n,r['hold']['horizon_mse'])
print(len(signatures),'unique command trajectories. CPU and GPU agree on',n,'windows.')
