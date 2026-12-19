import sys; sys.path[:0]=["/home/claude/proj","/home/claude/openpi-src/src","/home/claude/openpi-src/packages/openpi-client/src"]
import numpy as np, torch, importlib.util, tempfile
from pathlib import Path
import openpi.models.tokenizer as TK
SEEN=[]
class Tok:
    def __init__(s,n=200): s.n=n
    def tokenize(s,prompt,state=None): SEEN.append(np.array(state)); return np.zeros(s.n,int),np.ones(s.n,bool)
TK.PaligemmaTokenizer=Tok
from openpi.models.pi0_config import Pi0Config
from src.dataset import RoboDojoDataset, read_robodojo_episodes
import src.preprocessing as P
spec=importlib.util.spec_from_file_location("old","/mnt/user-data/uploads/Pi 0.5 fine tuning/src/preprocessing.py"); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
R=[]
def ok(n,c,x=""): R.append(bool(c)); print("PASS" if c else "FAIL",n,x)
root=Path("/mnt/user-data/uploads/Pi 0.5 fine tuning/data/real-robodojo-teleop-500")
eps=[e for e in read_robodojo_episodes(root) if e["episode_index"] in (3,120)]
ds=RoboDojoDataset(eps,50,root=root)
ds.load_images=lambda e,t:{c:torch.rand(3,224,224) for c in ('top','left_wrist','right_wrist')}
import pandas as pd
df=pd.read_parquet(root/"data/chunk-000/file-000.parquet",columns=["episode_index","frame_index","observation.state","observation.velocity","action"])
def row(e,f): r=df[(df.episode_index==e)&(df.frame_index==f)].iloc[0]; return r
for e,t in [(3,0),(3,1),(3,77),(120,200)]:
    i=ds.samples.index((e,t)); x=ds[i]; r=row(e,t)
    prev=np.asarray(row(e,t-1)["action"]) if t>0 else np.asarray(r["observation.state"])
    ok(f"episode {e} frame {t}: velocity and previous command",np.allclose(x["velocity"],r["observation.velocity"]) and np.allclose(x["previous_action"],prev) and np.allclose(x["actions"][0],r["action"]))
v=ds.vectors()
ok("vectors: previous command is the action one frame earlier, state at episode start",
   np.allclose(v["previous_actions"][1:][v["episode_index"][1:]==v["episode_index"][:-1]],v["actions"][:-1][v["episode_index"][1:]==v["episode_index"][:-1]])
   and np.allclose(v["previous_actions"][0],v["state"][0]) and v["velocity"].shape==v["state"].shape)
cfg=Pi0Config(pi05=True,action_dim=32,action_horizon=50)
base=P.fit_pi05_normalization({"model":{"action_horizon":50},"relative_joint_actions":True},v)
ref=old.fit_pi05_normalization({"model":{"action_horizon":50},"relative_joint_actions":True},v)
ok("default statistics unchanged",set(base)==set(ref) and all(np.allclose(base[k].q01,ref[k].q01) and np.allclose(base[k].q99,ref[k].q99) for k in base))
sv={"model":{"action_horizon":50},"relative_joint_actions":True,"velocity_input":True}
svc={**sv,"action_reference":"previous_command"}
stv=P.extend_normalization(sv,base,v); stc=P.extend_normalization(svc,base,v)
ok("V keeps state and target statistics, adds velocity",set(stv)=={"state","relative_actions","velocity"} and stv["state"] is base["state"] and stv["velocity"].q01.shape==(12,))
ok("V+C replaces target statistics",set(stc)=={"state","command_relative_actions","velocity"} and not np.allclose(stc["command_relative_actions"].q01,base["relative_actions"].q01))
cams={"base_0_rgb":"top","left_wrist_0_rgb":"left_wrist","right_wrist_0_rgb":"right_wrist"}
x=ds[ds.samples.index((3,77))]
A=P.Pi05Preprocessor(cfg,base,cams); O=old.Pi05Preprocessor(cfg,ref,cams); V=P.Pi05Preprocessor(cfg,stv,cams); C=P.Pi05Preprocessor(cfg,stc,cams)
SEEN.clear(); a=A(x); o=O(x); sa,so=SEEN[0],SEEN[1]
ok("default recipe: identical model inputs and targets",np.allclose(sa,so) and np.allclose(a["actions"],o["actions"]) and np.allclose(a["state"],o["state"]))
SEEN.clear(); b=V(x); s=SEEN[0]
vn=np.clip(2*(np.asarray(x["velocity"])[P.YAM_JOINTS]-stv["velocity"].q01)/np.maximum(stv["velocity"].q99-stv["velocity"].q01,1e-6)-1,-1,1)
ok("V: 26 state numbers, positions first and unchanged, then joint velocities",s.shape==(26,) and np.allclose(s[:14],so) and np.allclose(s[14:],vn) and np.allclose(b["actions"],a["actions"]))
c=C(x); ac=np.asarray(x["actions"]).copy(); ac[:,P.YAM_JOINTS]-=np.asarray(x["previous_action"])[P.YAM_JOINTS]
ok("V+C: targets measured from the previous command",np.allclose(C.action_normalizer.denormalize(np.asarray(c["actions"])[:,:14]),ac,atol=1e-5))
back=C.restore_actions(np.asarray(c["actions"]),x["state"],x["previous_action"])
ok("V+C: restore gives the recorded commands",np.allclose(back,x["actions"],atol=1e-5))
try: C.restore_actions(np.asarray(c["actions"]),x["state"]); ok("V+C refuses to restore without the previous command",False)
except ValueError: ok("V+C refuses to restore without the previous command",True)
ok("V restores from the measured state as before",np.allclose(V.restore_actions(np.asarray(b["actions"]),x["state"]),x["actions"],atol=1e-5))
y=dict(x); y["velocity"]=torch.full((14,),99.); SEEN.clear(); V(y); ok("extreme velocity clipped to the end bins",np.all(SEEN[0][14:]<=1))
# save without optimizer
import src.utils as U
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.w=torch.nn.Parameter(torch.ones(3))
m=M(); opt=torch.optim.AdamW(m.parameters()); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:1)
with tempfile.TemporaryDirectory() as d:
    U.save_torch_checkpoint(Path(d),5,m,opt,sch,stv,save_optimizer=False,averaged={"w":m.w.detach()})
    st=U.load_torch_checkpoint(Path(d)/"5",M())
    from openpi.shared.normalize import load
    ok("checkpoint without optimizer loads, statistics saved with velocity",st["optimizer"] is None and "velocity" in load(Path(d)/"5/assets/robodojo"))
print(sum(R),"/",len(R))
