"""Shared inference and reward-weighted action expert updates."""
import os,sys,gzip,io,json,traceback,time
from multiprocessing.connection import Client,Listener
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from baseline_server import CHECKPOINT,verify
from serve_pi05 import ADDRESS,KEY,Pi05,read_config,rgb_tensor,torch_policy_batch
from practice_core import matches
from reward_climb import order,score,positive

D=Path(__file__).resolve().parent
R=Path(os.environ['CYCLE'])
CAM=('topdown_left','wrist_left_left','wrist_right_left')


from engine import digest,save
from serve_pi05 import load_pi05_dataset
from functools import lru_cache

class Adapter(torch.nn.Module):
    def __init__(self,base,rank=16):
        super().__init__()
        self.base=base
        self.down=torch.nn.Linear(base.in_features,rank,bias=False,device=base.weight.device)
        self.up=torch.nn.Linear(rank,base.out_features,bias=False,device=base.weight.device)
        torch.nn.init.zeros_(self.up.weight)
    @property
    def weight(self):return self.base.weight
    def forward(self,x):
        y=self.base(x)
        return y+2*self.up(self.down(x.float())).to(y.dtype)

def setup(net):
    torch.manual_seed(178)
    net.eval().requires_grad_(False)
    expert=net.paligemma_with_expert.gemma_expert
    targets=[(k,m) for k,m in expert.named_modules() if k.endswith(('.gate_proj','.up_proj','.down_proj'))]
    if not any('.lora_' in k for k,_ in expert.named_parameters()):
        targets.extend((k,m) for k,m in expert.named_modules() if k.endswith(('.q_proj','.v_proj')))
    if not targets:raise ValueError('Missing MLP')
    for k,m in targets:
        parent,name=k.rsplit('.',1)
        setattr(expert.get_submodule(parent),name,Adapter(m))
    params={k:v for k,v in net.named_parameters() if ('gemma_expert.' in k and ('.lora_' in k or k.endswith(('.up.weight','.down.weight')))) or k.startswith('action_out_proj.')}
    if not all(any(t in k for k in params) for t in ('.q_proj.', '.v_proj.', '.gate_proj.')):raise ValueError('No attention adapters')
    net.eval()
    return params

@lru_cache(4)
def episode(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def sample(row):
    path,t,w=row
    d=episode(path)
    assert d['variant']=='teacher' and d['rows'][0]['domain']['split']=='train'
    j=d['prefix']+t
    frame=d['rows'][j]
    actions=torch.tensor([r['applied_action'] for r in d['rows'][j+1:j+26]],dtype=torch.float32)
    assert actions.shape==(25,14)
    with np.load(path[:-8]+'.npz') as frames:
        return dict(images={k:rgb_tensor(Image.open(io.BytesIO(frames[f'{t}_{k}'].tobytes()))) for k in CAM},
            state=torch.tensor(frame['state'],dtype=torch.float32),velocity=torch.zeros(14),
            previous_action=torch.tensor(frame.get('applied_action',frame['state']),dtype=torch.float32),
            actions=torch.cat([actions,actions[-1:].repeat(25,1)]),instruction=d['instruction'])

def snapshot():
    return {k:v.detach().cpu().clone() for k,v in params.items()}

@torch.no_grad()
def restore(weights):
    if weights.keys()!=params.keys():raise ValueError('Unexpected overlay')
    for k,v in params.items():v.copy_(weights[k])

def fit(policy):
    cfg=read_config(Path('configs/final_command.yaml'))
    data=json.loads((R/'mix.json').read_text())
    ds=load_pi05_dataset(cfg,split='train')
    val=load_pi05_dataset(cfg,split='validation')
    rng=np.random.default_rng(37)
    net=policy.model
    def loss(item):
        obs,actions=torch_policy_batch([item],policy.preprocess,policy.device)
        return net(obs,actions)[:,:25,:14].float().mean()
    @torch.no_grad()
    def retention():
        torch.manual_seed(302)
        by={}
        for i in np.linspace(0,len(val)-1,100,dtype=int):
            task=val.episodes[val.samples[i][0]]['task_family']
            by.setdefault(task,[]).append(float(loss(val[i])))
        return {k:float(np.mean(v)) for k,v in by.items()}
    before=retention()
    for p in params.values():p.requires_grad_(True)
    opt=torch.optim.AdamW(params.values(),lr=1e-5,weight_decay=.001)
    history=[]
    for it in range(100):
        opt.zero_grad(set_to_none=True)
        terms=[]
        for j in range(3):
            source=(it*3+j)%10
            if source<3:
                item,w=ds[int(rng.integers(ds.full_windows))],1.
            else:
                pool=data['old'] if source<5 and data['old'] else data['new']
                row=pool[int(rng.integers(len(pool)))]
                item,w=sample(row),row[2]
            terms.append((item,w))
        total=0
        for x,w in terms:
            value=loss(x)*w/sum(t[1] for t in terms)
            value.backward()
            total+=float(value.detach())
        if it==0 and any(v.grad is None for v in params.values()):raise RuntimeError('Detached adapter')
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        history.append(total)
        if it%10==0:print('update',it,total,flush=True)
    net.requires_grad_(False)
    after=retention()
    ds.close()
    val.close()
    passed=len(before)==10 and all(after[k]<=1.10*v for k,v in before.items())
    save(R/'fit.json',dict(loss=history,before=before,after=after,retention=passed))
    state=snapshot()
    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite')
    torch.save(state,R/'candidate.tmp')
    (R/'candidate.tmp').replace(R/'candidate.pt')
    return state

def serve():
    global params
    policy=Pi05(read_config(Path('configs/final_command.yaml')),CHECKPOINT,True)
    verify(policy,read_config(Path('configs/final_command.yaml')))
    params=setup(policy.model)
    source=json.loads((R/'source.json').read_text())
    if source:
        path=Path(source['file'])
        assert digest(path)==source['sha']
        restore(torch.load(path,weights_only=True,map_location='cpu'))
    models={'teacher':snapshot()}
    if (R/'candidate.pt').exists():models['candidate']=torch.load(R/'candidate.pt',map_location='cpu',weights_only=True)
    from practice_parallel import serve as dispatch
    verified_sizes=set()
    def predict(req):
        try:
            if req.get('command')=='batch':
                from vector_policy import predict_group
                requests=req['requests']
                n=len(requests)
                start=time.monotonic()
                y=predict_group(policy,requests,torch_policy_batch,rgb_tensor)
                if n not in verified_sizes:
                    ref=np.array([policy.actions(r,samples=4) for r in requests])
                    error=np.abs(y-ref).max()
                    print('PARITY',n,error,flush=True)
                    if error>.002:raise RuntimeError('Serial prediction mismatch')
                    verified_sizes.add(n)
                return dict(actions=y,checkpoint=str(CHECKPOINT),seconds=time.monotonic()-start)
            if req.get('command')=='select':
                variant=req['variant']
                restore(models[variant])
                return variant
            if req.get('command')=='fit':
                restore(models['teacher'])
                if 'candidate' not in models:models['candidate']=fit(policy)
                restore(models['teacher'])
                return 'trained'
            start=time.monotonic()
            out=policy.actions(req,samples=4)
            return dict(actions=out,checkpoint=str(CHECKPOINT),averaged=True,samples=4,seconds=time.monotonic()-start)
        except Exception as e:
            traceback.print_exc()
            return dict(error=str(e))
    with Listener(ADDRESS,authkey=KEY) as server:
        print('READY',flush=True)
        dispatch(server,predict)

if __name__=='__main__':
    if 'fit' in sys.argv:
        with Client(ADDRESS,authkey=KEY) as client:
            client.send(dict(command='fit'))
            ans=client.recv()
            print(ans)
            assert ans=='trained'
    else:serve()

