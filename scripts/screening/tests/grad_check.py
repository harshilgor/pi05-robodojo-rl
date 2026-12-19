import sys; sys.path[:0]=["/home/claude/proj"]
import torch; from src.model import attach_velocity_encoder
torch.manual_seed(0)
class Fake(torch.nn.Module):
    def __init__(s): super().__init__(); s.action_in_proj=torch.nn.Linear(32,1024); s.head=torch.nn.Linear(1024,32)
m=attach_velocity_encoder(Fake()); enc=m.velocity_encoder
opt=torch.optim.AdamW(enc.parameters(),2e-5)   # the screening learning rate
v=torch.randn(64,12); target=torch.randn(64,32)
for step in range(6):
    loss=((m.head(enc(v))-target)**2).mean(); opt.zero_grad(); loss.backward()
    g=[enc[i].weight.grad.norm().item() for i in (0,2,4)]
    print(f"update {step}: gradient size layer1 {g[0]:.2e}  layer2 {g[1]:.2e}  last {g[2]:.2e} | last-layer weight size {enc[4].weight.norm():.2e}")
    opt.step()
