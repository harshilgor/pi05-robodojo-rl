import pandas as pd, numpy as np
p="data/real-robodojo-teleop-500/data/chunk-000/file-000.parquet"
df=pd.read_parquet(p,columns=["observation.state","action","observation.velocity","episode_index","frame_index","task_index"])
S=np.stack(df["observation.state"].values).astype(np.float64)
A=np.stack(df["action"].values).astype(np.float64)
V=np.stack(df["observation.velocity"].values).astype(np.float64)
E=df.episode_index.values; F=df.frame_index.values; T=df.task_index.values
np.savez("d.npz",S=S,A=A,V=V,E=E,F=F,T=T)
print(S.shape, len(np.unique(E)), np.unique(T))
