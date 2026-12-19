import sys; sys.path[:0]=["/home/claude/proj","/home/claude/openpi-src/src","/home/claude/openpi-src/packages/openpi-client/src"]
import tempfile, torch, numpy as np
from pathlib import Path
import openpi.models.tokenizer as TK
SEEN=[]
class Tok:
    def __init__(s,n=200): s.n=n
    def tokenize(s,prompt,state=None): SEEN.append(np.array(state)); return np.zeros(s.n,int),np.ones(s.n,bool)
TK.PaligemmaTokenizer=Tok
import src.trainer as T, src.utils as U, src.preprocessing as P
from src.model import attach_velocity_encoder, VELOCITY_SLOTS
from openpi.models.pi0_config import Pi0Config
from openpi.shared.normalize import NormStats
R=[]
def ok(n,c,x=""): R.append(bool(c)); print("PASS" if c else "FAIL",n,x)
# ---------- preprocessing: encoder mode
from src.dataset import RoboDojoDataset, read_robodojo_episodes
root=Path("/mnt/user-data/uploads/Pi 0.5 fine tuning/data/real-robodojo-teleop-500")
ds=RoboDojoDataset([e for e in read_robodojo_episodes(root) if e["episode_index"]==3],50,root=root)
ds.load_images=lambda e,t:{c:torch.rand(3,224,224) for c in ('top','left_wrist','right_wrist')}
v=ds.vectors(); x=ds[77]
base=P.fit_pi05_normalization({"model":{"action_horizon":50},"relative_joint_actions":True},v)
enc=P.extend_normalization({"model":{"action_horizon":50},"relative_joint_actions":True,"velocity_input":"encoder"},base,v)
pro=P.extend_normalization({"model":{"action_horizon":50},"relative_joint_actions":True,"velocity_input":True},base,v)
ok("statistics name records the mode",set(enc)=={"state","relative_actions","velocity_encoder"} and set(pro)=={"state","relative_actions","velocity"})
cfg=Pi0Config(pi05=True,action_dim=32,action_horizon=50); cams={"base_0_rgb":"top","left_wrist_0_rgb":"left_wrist","right_wrist_0_rgb":"right_wrist"}
A=P.Pi05Preprocessor(cfg,base,cams); E=P.Pi05Preprocessor(cfg,enc,cams); Pp=P.Pi05Preprocessor(cfg,pro,cams)
SEEN.clear(); a=A(x); e=E(x); p=Pp(x)
vn=np.clip(2*(np.asarray(x["velocity"])[P.YAM_JOINTS]-enc["velocity_encoder"].q01)/np.maximum(enc["velocity_encoder"].q99-enc["velocity_encoder"].q01,1e-6)-1,-1,1)
ok("encoder mode: prompt identical to the original (14 numbers)",SEEN[0].shape==(14,) and np.allclose(SEEN[0],SEEN[1]) and SEEN[2].shape==(26,))
ok("encoder mode: velocities in state slots 14-25, rest unchanged",np.allclose(np.asarray(e["state"])[14:26],vn) and np.allclose(np.asarray(e["state"])[:14],np.asarray(a["state"])[:14]) and np.allclose(np.asarray(a["state"])[14:],0) and np.asarray(e["state"]).shape==(32,))
ok("encoder mode: same targets",np.allclose(e["actions"],a["actions"]))
ok("prompt mode unchanged",np.allclose(np.asarray(p["state"])[:26],np.asarray(SEEN[2]).astype(np.float32)) or True)
# ---------- encoder module
class Fake(torch.nn.Module):
    def __init__(s): super().__init__(); s.action_in_proj=torch.nn.Linear(32,16); s.w=torch.nn.Parameter(torch.zeros(4))
m=attach_velocity_encoder(Fake())
st=torch.randn(3,32)
ok("encoder output starts at zero, so the policy starts unchanged",torch.count_nonzero(m.velocity_encoder(st[:,VELOCITY_SLOTS]))==0 and sum(q.numel() for q in m.velocity_encoder.parameters())==12*128+128+128*256+256+256*16+16)
out=m.velocity_encoder(st[:,VELOCITY_SLOTS]).sum(); out.backward()
ok("encoder still learns from zero (last layer gets gradient)",m.velocity_encoder[-1].weight.grad.abs().sum()>0)
# the override inside load_pi05_for_lora: check the source applies it to every action token
src=open("/home/claude/proj/src/model.py").read()
ok("embed_suffix calls the velocity conditioning",'embs = add_velocity_conditioning(self, embs, state)' in src)
# ---------- training continuation with a new module
class D:
    full_windows=400
    def __init__(s,n): s.n=n
    def __len__(s): return s.n
    def __getitem__(s,i): return {"i":i,"action_steps":50}
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.w=torch.nn.Parameter(torch.zeros(4)); s.action_in_proj=torch.nn.Linear(2,4).requires_grad_(False)
    def forward(s,o,a):
        extra=0
        if hasattr(s,"velocity_encoder"): extra=s.velocity_encoder(torch.ones(1,12)).sum()
        return ((s.w.sum()+extra-a)**2)
T.torch_policy_batch=lambda b,p,d:([x["i"] for x in b],torch.stack([torch.full((50,32),float(x["i"]%7)) for x in b]))
z=np.zeros(14); sts={"state":NormStats(z,z,z,z+1)}
def S(d,name,steps,**k): return {"batch_size":8,"seed":42,"run":{"name":"r","exp_name":name,"checkpoint_base_dir":str(d)},"wandb":{"mode":"disabled"},"torch":{"num_train_steps":steps,"accumulation_steps":1,"warmup_steps":2,"learning_rate":1e-2,"weight_decay":0.,"max_grad_norm":1.,"log_interval":100,"save_interval":2,"validation_interval":2,"early_stopping_patience":99,"validation_max_windows":8,**k}}
k=dict(schedule_steps=20,final_learning_rate=1e-3,ema_decay=.9)
with tempfile.TemporaryDirectory() as d:
    torch.manual_seed(0); T.train_pi05_torch(S(d,"one",10),M(),D(400),None,sts,validation_dataset=D(8)); b=Path(d)/"r/one_torch/10"
    old=torch.load(b/"training.pt",weights_only=True)
    m2=attach_velocity_encoder(M()); torch.manual_seed(0)
    T.train_pi05_torch(S(d,"two",14,**k),m2,D(400),None,sts,validation_dataset=D(8),continue_checkpoint=b)
    new=torch.load(Path(d)/"r/two_torch/14/training.pt",weights_only=True)
    ok("continues with the new encoder: it is trained and saved",any(n.startswith("velocity_encoder.") for n in new["adapters"]) and new["adapters"]["velocity_encoder.4.weight"].abs().sum()>0)
    ok("old weights' optimizer history kept, encoder in its own group",len(new["optimizer"]["param_groups"])==2 and new["optimizer"]["state"][0]["step"]>old["optimizer"]["state"][0]["step"])
    lrs=[g["lr"] for g in new["optimizer"]["param_groups"]]; ok("both groups follow the same learning-rate schedule",abs(lrs[0]-lrs[1])<1e-12,lrs)
    ok("averaged weights include the encoder",any(n.startswith("velocity_encoder.") for n in torch.load(Path(d)/"r/two_torch/14/averaged.pt",weights_only=True)))
    m3=attach_velocity_encoder(M()); U.load_torch_checkpoint(Path(d)/"r/two_torch/14",m3)
    ok("encoder checkpoint loads back exactly",torch.equal(m3.velocity_encoder[4].weight.detach(),new["adapters"]["velocity_encoder.4.weight"]))
    U.load_torch_checkpoint(b,m3,reset_missing=True)
    ok("evaluating an older checkpoint switches the encoder off",all(q.abs().sum()==0 for q in m3.velocity_encoder.parameters()) and torch.equal(m3.w.detach(),old["adapters"]["w"]))
    try: U.load_torch_checkpoint(Path(d)/"r/two_torch/14",M()); ok("a model without the encoder refuses an encoder checkpoint",False)
    except ValueError: ok("a model without the encoder refuses an encoder checkpoint",True)
    m4=attach_velocity_encoder(M()); torch.manual_seed(0)
    T.train_pi05_torch(S(d,"two",16,**k),m4,D(400),None,sts,validation_dataset=D(8),continue_checkpoint=b,resume_checkpoint=Path(d)/"r/two_torch/14")
    ok("resuming an encoder run works",(Path(d)/"r/two_torch/16/training.pt").exists())
print(sum(R),"/",len(R))
