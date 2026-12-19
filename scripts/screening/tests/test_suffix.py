import sys; sys.path[:0]=["/home/claude/proj","/home/claude/openpi-src/src","/home/claude/openpi-src/packages/openpi-client/src"]
import torch, types, logging
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from src.model import attach_velocity_encoder, add_velocity_conditioning, VELOCITY_SLOTS
R=[]
def ok(n,c,x=""): R.append(bool(c)); print("PASS" if c else "FAIL",n,x)
W=64; m=torch.nn.Module(); m.pi05=True; m.config=types.SimpleNamespace(action_horizon=50)
m.action_in_proj=torch.nn.Linear(32,W); m.time_mlp_in=torch.nn.Linear(W,W); m.time_mlp_out=torch.nn.Linear(W,W)
m._apply_checkpoint=lambda f,*a: f(*a)
state=torch.zeros(3,32); state[:,VELOCITY_SLOTS]=torch.randn(3,12); x=torch.randn(3,50,32); t=torch.rand(3)
embs,pad,att,ada=PI0Pytorch.embed_suffix(m,state,x,t)
ok("real embed_suffix gives one token per action step",embs.shape==(3,50,W))
plain=add_velocity_conditioning(m,embs,state); ok("no encoder: unchanged",plain is embs)
attach_velocity_encoder(m); m.train()
out=add_velocity_conditioning(m,embs,state); ok("encoder at start: exactly unchanged",torch.equal(out,embs))
torch.nn.init.normal_(m.velocity_encoder[4].weight,std=.1)
out=add_velocity_conditioning(m,embs,state); d=out-embs
ok("trained encoder: same vector added to all 50 tokens, different per sample",torch.allclose(d[:,0:1].expand_as(d),d,atol=1e-6) and not torch.allclose(d[0,0],d[1,0]))
s2=state.clone(); s2[:,:14]=5; s2[:,26:]=7
ok("reads only slots 14-25",torch.allclose(add_velocity_conditioning(m,embs,s2),out))
out.sum().backward(); ok("gradients reach all encoder layers and the log records them",all(k in m.velocity_encoder.gradient_norms for k in (0,2,4)),m.velocity_encoder.gradient_norms)
print(sum(R),"/",len(R))
