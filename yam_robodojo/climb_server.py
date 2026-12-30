"""Load checkpoint 11000 once. Fit only the action output projection, retaining teacher weights."""
import sys,gzip,io,json,traceback,time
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
R=D/'report'
CAM=('topdown_left','wrist_left_left','wrist_right_left')

def options():
    pool=[]
    for path in sorted(R.glob('branch*.json.gz')):
        with gzip.open(path,'rt') as f:d=json.load(f)
        assert d['layout']==20 and d['variant']=='teacher' and d['checkpoint']==str(CHECKPOINT)
        d['stats']=score(d['rows'],d['prefix'])
        pool.append(d)
    if len(pool)<2:raise RuntimeError('Need at least two branches')
    def similar(a,b):
        return (a['rows'][0]['domain']==b['rows'][0]['domain'] and
            matches(a['rows'][:a['prefix']+1],b['rows'][b['prefix']]))
    groups=[]
    for a in pool:
        group=[a]
        for b in pool:
            if b is not a and all(similar(b,g) for g in group):group.append(b)
        groups.append(group)
    cohort=max(groups,key=len)
    if len(cohort)<2:raise RuntimeError('No comparable branches')
    cohort.sort(key=lambda d:order(d['stats']),reverse=True)
    log=[dict(name=d['name'],net=d['stats']['net'],reason=d['stats']['reason'],
        selected_ticks=[c['t'] for c in positive(d['stats'])]) for d in cohort]
    (R/'ranking.json').write_text(json.dumps(log,indent=2))
    result=[]
    for rank,d in enumerate(cohort):
        if d['stats']['reason']=='native_failure':continue
        if not d['stats']['success'] and d['stats']['net']<=0: continue
        with np.load(R/(d['name']+'.npz')) as frames:
            for c in positive(d['stats']):
                t=c['t']
                j=d['prefix']+t
                window=d['rows'][j+1:j+26]
                # Do not reinforce sequences with sustained clipping.
                if sum(bool(r['clipped_indices']) for r in window)>12:continue
                actions=torch.tensor([r['applied_action'] for r in window],dtype=torch.float32)
                item=dict(images={k:rgb_tensor(Image.open(io.BytesIO(frames[f'{t}_{k}'].tobytes()))) for k in CAM},
                    state=torch.tensor(d['rows'][j]['state'],dtype=torch.float32),velocity=torch.zeros(14),
                    previous_action=torch.tensor(d['rows'][j]['applied_action'],dtype=torch.float32),
                    actions=torch.cat([actions,actions[-1:].repeat(25,1)]),instruction=d['instruction'])
                result.append((item,c['weight']/(rank+1),d['name'],t))
    if not result:raise RuntimeError('No eligible positive branch windows')
    return result

def fit(policy):
    data=options()
    net=policy.model
    net.eval().requires_grad_(False)
    head=net.action_out_proj
    head.requires_grad_(True)
    assert head.weight.dtype==torch.float32
    base=[p.detach().clone() for p in head.parameters()]
    opt=torch.optim.AdamW(head.parameters(),lr=1e-5,weight_decay=0.)
    torch.manual_seed(37)
    rng=np.random.default_rng(37)
    losses=[]
    avg=np.mean([item[1] for item in data])
    for it in range(16):
        opt.zero_grad(set_to_none=True)
        total=0.
        for ix in rng.integers(len(data),size=3):
            item,w,_,_=data[ix]
            obs,actions=torch_policy_batch([item],policy.preprocess,policy.device)
            raw=net(obs,actions)
            assert raw.ndim==3 and raw.shape[1]==50
            loss=raw[:,:25,:14].float().mean()*float(w/avg)/3
            loss.backward()
            total+=float(loss.detach())
        for param,start in zip(head.parameters(),base):
            param.grad.add_(param.detach()-start,alpha=.01)
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(total)
    diff=max(float((p.detach()-b).abs().max()) for p,b in zip(head.parameters(),base))
    assert 0<diff<.001
    report=dict(teacher=str(CHECKPOINT),parameter='action_out_proj',max_change=diff,steps=len(losses),
        losses=losses,windows=[dict(branch=k,t=t,weight=float(w)) for _,w,k,t in data])
    (R/'training.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},R/'candidate.pt')
    return torch.load(R/'candidate.pt',map_location='cpu',weights_only=True)

def serve():
    policy=Pi05(read_config(Path('configs/final_command.yaml')),CHECKPOINT,True)
    verify(policy,read_config(Path('configs/final_command.yaml')))
    head=policy.model.action_out_proj
    models={'teacher':{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}}
    if (R/'candidate.pt').exists():models['candidate']=torch.load(R/'candidate.pt',map_location='cpu',weights_only=True)
    with Listener(ADDRESS,authkey=KEY) as server:
        print('READY',flush=True)
        while True:
            with server.accept() as conn:
                try:
                    while True:
                        req=conn.recv()
                        if req.get('command')=='select':
                            variant=req['variant']
                            head.load_state_dict(models[variant])
                            conn.send(variant)
                        elif req.get('command')=='fit':
                            head.load_state_dict(models['teacher'])
                            if 'candidate' not in models: models['candidate']=fit(policy)
                            head.requires_grad_(False)
                            conn.send('trained')
                        else:
                            start=time.monotonic()
                            out=policy.actions(req,samples=4)
                            conn.send(dict(actions=out,checkpoint=str(CHECKPOINT),averaged=True,samples=4,
                                seconds=time.monotonic()-start))
                except (EOFError,ConnectionError):pass
                except Exception as e:
                    traceback.print_exc()
                    conn.send(dict(error=str(e)))

if __name__=='__main__':
    if 'fit' in sys.argv:
        with Client(ADDRESS,authkey=KEY) as client:
            client.send(dict(command='fit'))
            ans=client.recv()
            print(ans)
            assert ans=='trained'
    else:serve()

