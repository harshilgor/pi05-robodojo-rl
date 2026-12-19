import numpy as np, json
d=np.load("d.npz"); S,A,V,E,T=d["S"],d["A"],d["V"],d["E"],d["T"]
sp=json.load(open("split.json")); fam=sp["family"]
use=np.isin(E, sp["train"]+sp["validation"])          # test episodes never touched
J=[0,1,2,3,4,5,7,8,9,10,11,12]; H=50; n=len(S); K=np.arange(H)
ok=np.zeros(n,bool); ok[1:n-H]=(E[1:n-H]==E[1+H:n])&(E[1:n-H]==E[:n-H-1])&use[1:n-H]
idx=np.where(ok)[0][::5]
R=A[idx[:,None]+K][:,:,J]-S[idx][:,None,J]
C=A[idx[:,None]+K][:,:,J]-A[idx-1][:,None,J]
e=(A[idx-1][:,J]-S[idx][:,J])[:,None,:]*np.ones((1,H,1))
print("windows",len(idx))
def stats(sel,name):
    r,c,ee=R[sel],C[sel],e[sel]
    vr,vc,ve=r.var(),c.var(),ee.var(); cov=((c-c.mean())*(ee-ee.mean())).mean()
    print("%-26s |target| %.4f |cmd change| %.4f |track err| %.4f | var share: cmd %.2f err %.2f 2cov %.2f"%(name,np.abs(r).mean(),np.abs(c).mean(),np.abs(ee).mean(),vc/vr,ve/vr,2*cov/vr))
stats(slice(None),"all")
mag=np.abs(R).mean((1,2)); q=np.quantile(mag,[0,.25,.5,.75,1])
for i in range(4): stats((mag>=q[i])&(mag<=q[i+1]),"movement quartile %d"%(i+1))
for g,(a,b) in enumerate([(0,5),(5,10),(10,20),(20,35),(35,50)]):
    r,c,ee=R[:,a:b],C[:,a:b],e[:,a:b]
    print("steps %2d-%2d: |target| %.4f |cmd change| %.4f |track err| %.4f  err share of |target| %.0f%%"%(a+1,b,np.abs(r).mean(),np.abs(c).mean(),np.abs(ee).mean(),100*np.abs(ee).mean()/np.abs(r).mean()))
print("by joint |track err|:",np.round(np.abs(e[:,0]).mean(0),4))
print("by joint |cmd change step1-10|:",np.round(np.abs(C[:,:10]).mean((0,1)),4))
fams=np.array([fam[str(x)] for x in E[idx]])
for f in sorted(set(fams)):
    s=fams==f; print("task %-28s n=%5d |target| %.3f |track err| %.3f share steps1-10 %.0f%%"%(f[:28],s.sum(),np.abs(R[s]).mean(),np.abs(e[s,0]).mean(),100*np.abs(e[s,0]).mean()/np.abs(R[s,:10]).mean()))
# velocity units / lag
fd=(S[1:]-S[:-1])*30; same=E[1:]==E[:-1]
for lag in [-2,-1,0,1,2]:
    a=V[1:][same][:,J]; b=np.roll(fd[same][:,J],lag,0)
    print("V vs 30*diff(state) lag %+d: corr %.4f, scale %.3f"%(lag,np.corrcoef(a.ravel(),b.ravel())[0,1],np.abs(a).mean()/np.abs(b).mean()))
np.savez("dec.npz",idx=idx)
