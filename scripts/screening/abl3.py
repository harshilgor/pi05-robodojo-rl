import numpy as np, json, torch, time, sys, pandas as pd
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
d=np.load("d.npz"); S,A,V,E=d["S"],d["A"],d["V"],d["E"]
p="data/real-robodojo-teleop-500/data/chunk-000/file-000.parquet"
EF=np.stack(pd.read_parquet(p,columns=["observation.effort"])["observation.effort"].values).astype(np.float64)
sp=json.load(open("split.json"))
J=[0,1,2,3,4,5,7,8,9,10,11,12]; H=50; HIST=10; n=len(S); K=np.arange(H)
def windows(eps,step):
    m=np.isin(E,eps); ok=np.zeros(n,bool)
    ok[HIST:n-H]=(E[HIST:n-H]==E[HIST+H:n])&(E[HIST:n-H]==E[:n-H-HIST])&m[HIST:n-H]
    return np.where(ok)[0][::step]
tr=windows(sp["train"],3); va=windows(sp["validation"],2)
def feats(i):
    q=S[i]; v=V[i][:,J]; e=A[i-1][:,J]-S[i][:,J]
    hist=np.concatenate([S[i-h][:,J]-S[i-h-1][:,J] for h in range(HIST)],1)
    return dict(q=q,v=v,e=e,hist=hist,tau=EF[i][:,J])
def target(i):
    fut=A[i[:,None]+K][:,:,J]
    return fut-S[i][:,None,J], fut-A[i-1][:,None,J]    # measured-relative, command-relative
Ftr,Fva=feats(tr),feats(va); (T1tr,T2tr),(T1va,T2va)=target(tr),target(va)
mag=np.abs(T1va).mean((1,2)); qq=np.quantile(mag,[.25,.75])
small=mag<=qq[0]; large=mag>=qq[1]
spd=np.abs(Fva["v"]).max(1); fut10=T1va[:,9]
reversal=((np.sign(Fva["v"])*np.sign(fut10-Fva["e"])<0)&(np.abs(Fva["v"])>0.2)&(np.abs(fut10)>0.02)).any(1)
stopping=(spd>0.3)&(mag<=np.quantile(mag,.5))
starting=(spd<0.05)&(mag>=np.quantile(mag,.5))
ep_va=E[va]
print("train windows",len(tr),"val",len(va),"| reversal",reversal.sum(),"stopping",stopping.sum(),"starting",starting.sum(),flush=True)
hold=np.zeros_like(T1va); rep=np.repeat(Fva["e"][:,None],H,1)
def metrics(P):
    err=np.abs(P-T1va).mean((1,2)); eh=np.abs(T1va).mean((1,2)); er=np.abs(rep-T1va).mean((1,2))
    f=lambda s: (1-err[s].sum()/eh[s].sum(), 1-err[s].sum()/er[s].sum())
    pv=P.reshape(len(P),-1); tv=T1va.reshape(len(P),-1)
    cos=(pv*tv).sum(1)/(np.linalg.norm(pv,axis=1)*np.linalg.norm(tv,axis=1)+1e-9)
    # direction of the command change from now (removes the tracking-error part)
    dc=(P-Fva["e"][:,None]); tc=(T1va-Fva["e"][:,None]); big=np.abs(tc)>0.01
    sign=(np.sign(dc)==np.sign(tc))[big].mean()
    # bootstrap over validation episodes for skill vs hold
    ue=np.unique(ep_va); bs=[]
    rng=np.random.default_rng(0)
    for _ in range(300):
        pick=rng.choice(ue,len(ue)); w=np.concatenate([np.where(ep_va==u)[0] for u in pick])
        bs.append(1-err[w].sum()/eh[w].sum())
    hz=[np.abs(P[:,a:b]-T1va[:,a:b]).mean() for a,b in [(0,10),(10,25),(25,50)]]
    return dict(mae=err.mean(),skill=f(slice(None))[0],skill_lo=np.percentile(bs,2.5),skill_hi=np.percentile(bs,97.5),
        vs_repeat=f(slice(None))[1],small=f(small)[0],small_vs_repeat=f(small)[1],large=f(large)[0],
        reversal=f(reversal)[0],stopping=f(stopping)[0],starting=f(starting)[0],cos=cos.mean(),dir=sign,h1=hz[0],h2=hz[1],h3=hz[2])
def fit(inputs,tgt,norm="shared",drop_e=0.0,epochs=8,seed=0):
    torch.manual_seed(seed)
    X=np.concatenate([Ftr[k] for k in inputs],1); Xv=np.concatenate([Fva[k] for k in inputs],1)
    xm,xs=X.mean(0),X.std(0)+1e-6
    ramp=np.minimum(K+1,10)[None,:,None]/30
    prior_tr=Ftr["e"][:,None]+Ftr["v"][:,None]*ramp; prior_va=Fva["e"][:,None]+Fva["v"][:,None]*ramp
    Y={"measured":T1tr,"command":T2tr,"residual":T1tr-prior_tr}[tgt]
    if norm=="shared": lo,hi=np.quantile(Y.reshape(-1,12),[.01,.99],0); lo=np.broadcast_to(lo,(H,12)); hi=np.broadcast_to(hi,(H,12))
    else:
        groups=[(0,5),(5,10),(10,20),(20,35),(35,50)] if norm=="grouped" else [(k,k+1) for k in range(H)]
        lo=np.zeros((H,12)); hi=np.zeros((H,12))
        for a,b in groups:
            l,h=np.quantile(Y[:,a:b].reshape(-1,12),[.01,.99],0); lo[a:b]=l; hi[a:b]=h
    sc=np.maximum(hi-lo,0.02); mid=(hi+lo)/2          # floor: 0.02 rad full range
    Yn=((Y-mid)/(sc/2)).reshape(len(Y),-1)
    ecols=None
    if "e" in inputs:
        off=sum(Ftr[k].shape[1] for k in inputs[:inputs.index("e")]); ecols=slice(off,off+12)
    Xt=torch.tensor((X-xm)/xs,dtype=torch.float32); Yt=torch.tensor(Yn,dtype=torch.float32)
    if drop_e: Xt=torch.cat([Xt,torch.zeros(len(Xt),1)],1); Xv2=np.concatenate([(Xv-xm)/xs,np.zeros((len(Xv),1))],1)
    else: Xv2=(Xv-xm)/xs
    net=torch.nn.Sequential(torch.nn.Linear(Xt.shape[1],512),torch.nn.GELU(),torch.nn.Linear(512,512),torch.nn.GELU(),torch.nn.Linear(512,512),torch.nn.GELU(),torch.nn.Linear(512,Yt.shape[1]))
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); steps=epochs*len(Xt)//256
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=steps)
    for s in range(steps):
        b=torch.randint(0,len(Xt),(256,)); xb=Xt[b].clone()
        if drop_e:
            m=torch.rand(256)<drop_e; xb[m,ecols]=0.0; xb[m,-1]=1.0   # hidden + flag
        loss=((net(xb)-Yt[b])**2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    def predict(Xv_):
        with torch.no_grad(): o=net(torch.tensor(Xv_,dtype=torch.float32)).numpy().reshape(-1,H,12)
        o=o*(sc/2)+mid
        return {"measured":o,"command":o+Fva["e"][:,None],"residual":o+prior_va}[tgt]
    out=metrics(predict(Xv2))
    if ecols is not None:          # sensitivity: noisy / drifting previous command at test time
        for nm,noise in [("e_noise_0.01",0.01),("e_noise_0.03",0.03)]:
            Xn=Xv2.copy(); Xn[:,ecols]+=np.random.default_rng(1).normal(0,noise,(len(Xn),12))/xs[ecols]; out[nm]=metrics(predict(Xn))["skill"]
        if drop_e:
            Xn=Xv2.copy(); Xn[:,ecols]=0; Xn[:,-1]=1; out["e_hidden"]=metrics(predict(Xn))["skill"]
    return out
if __name__=="__main__":
    res={}
    res["baseline: hold"]=metrics(hold); res["baseline: repeat command"]=metrics(rep)
    cv=Fva["v"][:,None]*(np.minimum(K+1,10)[None,:,None]/30)
    res["baseline: const velocity (10 steps)"]=metrics(cv); res["baseline: repeat cmd + velocity"]=metrics(rep+cv)
    runs=[("A pos",["q"],"measured","shared",0),("B pos+vel",["q","v"],"measured","shared",0),
      ("C pos+track err",["q","e"],"measured","shared",0),("D pos+vel+err",["q","v","e"],"measured","shared",0),
      ("E pos+history",["q","hist"],"measured","shared",0),("F pos+vel+err+torque",["q","v","e","tau"],"measured","shared",0),
      ("A pos, cmd-relative",["q"],"command","shared",0),("B pos+vel, cmd-relative",["q","v"],"command","shared",0),
      ("D pos+vel+err, cmd-relative",["q","v","e"],"command","shared",0),
      ("D + 30% err dropout",["q","v","e"],"measured","shared",0.3),
      ("A pos, grouped norm",["q"],"measured","grouped",0),("A pos, per-step norm",["q"],"measured","perstep",0),
      ("D pos+vel+err, grouped norm",["q","v","e"],"measured","grouped",0),("D pos+vel+err, per-step norm",["q","v","e"],"measured","perstep",0)]
    runs=[r for r in runs if r[0] in ("A pos","D pos+vel+err","D pos+vel+err, grouped norm")]+[
      ("A pos, residual on rule",["q"],"residual","shared",0),("B pos+vel, residual on rule",["q","v"],"residual","shared",0),
      ("D pos+vel+err, residual on rule",["q","v","e"],"residual","shared",0),("D pos+vel+err, residual, grouped",["q","v","e"],"residual","grouped",0),
      ("D + 30% err dropout, residual",["q","v","e"],"residual","shared",0.3)]
    sel=sys.argv[1:] 
    for name,inp,tg,nm,dr in runs:
        if sel and not any(s in name for s in sel): continue
        t=time.time(); rs=[fit(inp,tg,nm,dr,epochs=2,seed=sd) for sd in (0,1)]; res[name]={k:float(np.mean([r[k] for r in rs])) for k in rs[0]}; res[name]["seed_gap"]=abs(rs[0]["skill"]-rs[1]["skill"]); print("%-34s %.0fs skill %+.3f small %+.3f"%(name,time.time()-t,res[name]["skill"],res[name]["small"]),flush=True)
        json.dump({k:{a:float(b) for a,b in v.items()} for k,v in res.items()},open("abl_res3.json","w"),indent=1)
    json.dump({k:{a:float(b) for a,b in v.items()} for k,v in res.items()},open("abl_res3.json","w"),indent=1)
