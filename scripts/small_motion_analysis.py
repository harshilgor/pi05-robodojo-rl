import pandas as pd, numpy as np
p="data/real-robodojo-teleop-500/data/chunk-000/file-000.parquet"
df=pd.read_parquet(p,columns=["observation.state","action","observation.velocity","episode_index","frame_index","task_index"])
S=np.stack(df["observation.state"].values).astype(np.float64)
A=np.stack(df["action"].values).astype(np.float64)
V=np.stack(df["observation.velocity"].values).astype(np.float64)
E=df.episode_index.values; F=df.frame_index.values; T=df.task_index.values
np.savez("d.npz",S=S,A=A,V=V,E=E,F=F,T=T)
print(S.shape, len(np.unique(E)), np.unique(T))
import numpy as np
d=np.load("d.npz"); S,A,V,E=d["S"],d["A"],d["V"],d["E"]
J=[0,1,2,3,4,5,7,8,9,10,11,12]
H=50
n=len(S)
# windows with full horizon in same episode
ok=np.zeros(n,bool)
ok[:n-H]= E[:n-H]==E[H-1:n-1] if False else (E[:n-H]==E[H:n])
idx=np.where(ok)[0][::7]  # subsample
K=np.arange(H)
R=A[idx[:,None]+K][:,:,J]-S[idx][:,None,J]          # true relative targets  (N,50,12)
mag=np.abs(R).mean((1,2))
print("windows",len(idx))
# A: step-0 offset
off=A[idx][:,J]-S[idx][:,J]
print("mean |a_t - s_t| per joint", np.round(np.abs(off).mean(0),4))
print("mean |a_t - s_t| overall %.4f   mean |R| over chunk %.4f"%(np.abs(off).mean(), np.abs(R).mean()))
# best lag: a[t] ~ s[t+k]
for k in [0,1,2,3,4,5,6,8,10]:
    m=(E[idx]==E[np.minimum(idx+k,n-1)])
    print("lag",k,"|a_t - s_{t+k}| %.4f"%np.abs(A[idx[m]][:,J]-S[idx[m]+k][:,J]).mean())
# baselines
def err(P): return np.abs(P-R).mean((1,2))
hold=err(np.zeros_like(R))
offs=err(np.repeat(off[:,None,:],H,1))
# velocity from state finite diff (previous step) and from V
prev=idx-1; okp=E[prev]==E[idx]
vfd=(S[idx][:,J]-S[prev][:,J])*okp[:,None]
cv=err(off[:,None,:]+vfd[:,None,:]*(K[None,:,None]))
cvd=err(off[:,None,:]+vfd[:,None,:]*np.minimum(K,10)[None,:,None])  # damped
# previous action known: a_{t-1}-s_t
pa=(A[prev][:,J]-S[idx][:,J]); pa[~okp]=0
pah=err(np.repeat(pa[:,None,:],H,1))
vel=V[idx][:,J]
print("V vs finite-diff corr", np.corrcoef(vel.ravel(), vfd.ravel()*30)[0,1])
bins=np.quantile(mag,[0,.25,.5,.75,1])
print("motion quartile edges",np.round(bins,4))
def sk(e,sel): return 1-e[sel].sum()/hold[sel].sum()
for name,e in [("hold",hold),("offset (a_t known)",offs),("prev action held",pah),("offset+const vel",cv),("offset+vel 10 steps",cvd)]:
    s=[sk(e,(mag>=bins[i])&(mag<=bins[i+1])) for i in range(4)]
    print("%-22s MAE %.4f  skill all %+.3f  by motion quartile %s"%(name,e.mean(),sk(e,slice(None)),np.round(s,3)))
np.savez("w.npz",idx=idx,mag=mag)
import numpy as np
d=np.load("d.npz"); S,A,V,E=d["S"],d["A"],d["V"],d["E"]
w=np.load("w.npz"); idx=w["idx"]; mag=w["mag"]
J=[0,1,2,3,4,5,7,8,9,10,11,12]; n=len(S)
# steady offset: a_t - s_{t+5}  (removes most of the lag)
m=E[idx]==E[np.minimum(idx+5,n-1)]; i=idx[m]
off=A[i][:,J]-S[i+5][:,J]
print("mean (signed) offset per joint", np.round(off.mean(0),4))
print("mean |offset| per joint       ", np.round(np.abs(off).mean(0),4))
# predictability from state: kNN-free -> ridge on features [state, sin, cos] per joint, episode-split
X=S[i][:,J]; F=np.hstack([X,np.sin(X),np.cos(X),np.ones((len(X),1))])
ep=E[i]; tr=ep%5!=0; te=~tr
W=np.linalg.lstsq(F[tr],off[tr],rcond=None)[0]
pred=F[te]@W
r2=1-((off[te]-pred)**2).sum(0)/((off[te]-off[tr].mean(0))**2).sum(0)
print("R2 of offset from pose (held-out episodes)", np.round(r2,2))
# from effort? load effort
import pandas as pd
p="data/real-robodojo-teleop-500/data/chunk-000/file-000.parquet"
Ef=np.stack(pd.read_parquet(p,columns=["observation.effort"])["observation.effort"].values).astype(float)
F2=np.hstack([F,Ef[i][:,J]])
W2=np.linalg.lstsq(F2[tr],off[tr],rcond=None)[0]; pred2=F2[te]@W2
r22=1-((off[te]-pred2)**2).sum(0)/((off[te]-off[tr].mean(0))**2).sum(0)
print("R2 of offset from pose+effort              ", np.round(r22,2))
# discretization
q1,q99=np.quantile(S,[.01,.99],0)
print("state bin width (rad, 256 bins)", np.round(((q99-q1)/256)[J],4))
# gripper: absolute; check
print("gripper range", np.round(q1[[6,13]],3), np.round(q99[[6,13]],3))
# relative action normalization range at long horizon vs small motion
K=np.arange(50)
R=A[idx[:,None]+K][:,:,J]-S[idx][:,None,J]
lo,hi=np.quantile(R.reshape(-1,12),[.01,.99],0)
print("relative action q01..q99 width per joint", np.round(hi-lo,3))
small=mag<np.quantile(mag,.25)
print("small-motion windows: typical |R| in normalized units %.3f (of range 2)"%(np.abs(2*R[small]/(hi-lo)).mean()))
import numpy as np
d=np.load("d.npz"); S,A,E=d["S"],d["A"],d["E"]
w=np.load("w.npz"); idx=w["idx"]; mag=w["mag"]
J=[0,1,2,3,4,5,7,8,9,10,11,12]; K=np.arange(50)
R=A[idx[:,None]+K][:,:,J]-S[idx][:,None,J]
lo,hi=np.quantile(R.reshape(-1,12),[.01,.99],0); g=(hi-lo).mean()
for k in [0,4,9,24,49]:
    l,h=np.quantile(R[:,k],[.01,.99],0); print("step %2d: spread %.3f rad = %.0f%% of the shared range"%(k+1,(h-l).mean(),100*(h-l).mean()/g))
# share of target that is the constant offset, by motion quartile
n=len(S); prev=idx-1; okp=E[prev]==E[idx]
pa=A[prev][:,J]-S[idx][:,J]; pa[~okp]=0
q=np.quantile(mag,[0,.25,.5,.75,1])
for i in range(4):
    s=(mag>=q[i])&(mag<=q[i+1])
    print("quartile %d: mean |target| %.3f, mean |offset part| %.3f"%(i+1,np.abs(R[s]).mean(),np.abs(pa[s]).mean()))
