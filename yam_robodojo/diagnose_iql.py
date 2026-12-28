"""All-episode training diagnostics, never a held-out performance estimate."""
from practice_iql import mlp
from pathlib import Path
import torch, numpy as np, json, csv
from torch import nn
from scipy.stats import spearmanr

torch.manual_seed(11)
torch.set_num_threads(3)
root=Path('results/iql/all10')
out=root/'phase1'
out.mkdir(exist_ok=True)
ck=torch.load(root/'iql.pt',weights_only=True)
ids=ck['meta']['contexts']
sm,sd,am,ad=ck['normalization']
chunks=[]
for i in (1,2):
 for path in sorted(Path(f'results/practice{i}/report/replay').glob('*.npz')):
    with np.load(path) as file:
        d=dict(file)
        task=str(d['task'])
        ctx=ids.index((task,str(d['instruction'])))
        for j,r in enumerate(d['reward']):
            chunks.append((task,int(d['episode']),j,ctx,float(r),bool(d['terminated'][j]),d['state'][j],d['previous'][j],d['actions'][j],d['mask'][j]))
# Tensor order matches the original training sampler.
task,ep,j,ctx,r,term,s,p,a,m=map(np.asarray,zip(*chunks))
assert len(r)==ck['meta']['chunks'] and m.sum()==ck['meta']['actions']
t=lambda z:torch.tensor(z,dtype=torch.float32)
x=torch.cat([(t(np.c_[s,p])-sm)/sd,torch.eye(len(ids))[ctx]],1)
mask=t(m)
actions=((t(a)-am)/ad)*mask[:,:,None]
xa=torch.cat([x,actions.flatten(1),mask],1)
q=nn.ModuleList([mlp(xa.size(1),1) for _ in range(2)])
v,bc=mlp(x.size(1),1),mlp(x.size(1),350)
opt=torch.optim.AdamW(bc.parameters(),lr=.0003)
for epoch in range(ck['meta']['epochs']):
 for i in torch.randperm(len(x)).split(64):
    error=(bc(x[i]).reshape(-1,25,14)-actions[i]).square().mean(-1)
    loss=((error*mask[i]).sum(1)/mask[i].sum(1)).mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(bc.parameters(),1.,error_if_nonfinite=True)
    opt.step()
torch.save(bc.state_dict(),out/'bc.pt')
actor=mlp(x.size(1),350)
actor.load_state_dict(ck['actor'])
q.load_state_dict(ck['target'])
v.load_state_dict(ck['value'])
with torch.no_grad():
    score=torch.minimum(q[0](xa),q[1](xa))
    adv=(score-v(x)).flatten().numpy()
    w=np.minimum(100,np.exp(3*adv))
    ac,control=[model(x).reshape(-1,25,14) for model in (actor,bc)]
    gap=((ac-control)*ad).abs().mean(-1).numpy()
    err=lambda y:((((y-actions)**2).mean(-1)*mask).sum(1)/mask.sum(1)).numpy()
    ei,eb=err(ac),err(control)
with (out/'chunks.csv').open('w',newline='') as f:
 writer=csv.writer(f)
 writer.writerow(['task','episode','chunk','reward','terminal','q','advantage','weight','iql_mse','bc_mse'])
 writer.writerows(zip(task,ep,j,r,term,score.flatten().numpy(),adv,w,ei,eb))
def metrics(idx):
    valid=idx & ~term & (m.sum(1)==25)
    z=w[idx]
    rho=lambda y:float(spearmanr(y[valid],r[valid]).statistic) if np.ptp(r[valid])>1e-8 else None
    return dict(n=int(idx.sum()),weight_percentiles=np.percentile(z,[0,5,25,50,75,95,100]).tolist(),
        pct_within_10=float(100*np.mean(abs(z-1)<=.1)),ess=float(z.sum()**2/(z@z)),
        q_reward_rho=rho(score.flatten().numpy()),adv_reward_rho=rho(adv),
        iql_mse=float(ei[idx].mean()),bc_mse=float(eb[idx].mean()),
        output_mae=float(gap[idx][m[idx]].mean()))
summary={k:metrics(task==k) for k in sorted(set(task))}
summary['all']=metrics(np.ones(len(task),bool))
(out/'diagnostics.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
print(summary['all'])
print([(k,v['adv_reward_rho']) for k,v in summary.items()])

