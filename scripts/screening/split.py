import random, pyarrow.parquet as pq, numpy as np, json
from collections import defaultdict
p="data/real-robodojo-teleop-500/meta/episodes/chunk-000/file-000.parquet"
eps=pq.read_table(p,columns=["episode_index","task_family","length"]).to_pylist()
fam=defaultdict(list)
for e in sorted(eps,key=lambda r:r["episode_index"]): fam[e["task_family"]].append(e)
rng=random.Random(42); sp={"train":[],"validation":[],"test":[]}
for f in sorted(fam):
    g=fam[f]; rng.shuffle(g); nv=int(len(g)*.1); nt=int(len(g)*.1)
    sp["validation"]+= [x["episode_index"] for x in g[:nv]]; sp["test"]+=[x["episode_index"] for x in g[nv:nv+nt]]; sp["train"]+=[x["episode_index"] for x in g[nv+nt:]]
fm={e["episode_index"]:e["task_family"] for e in eps}
local=set(np.unique(np.load("d.npz")["E"]))
for k,v in sp.items(): print(k,len(v),"local:",len(local&set(v)))
json.dump({k:sorted(v) for k,v in sp.items()}|{"family":{str(k):v for k,v in fm.items()}},open("split.json","w"))
