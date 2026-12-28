"""Experimental bridge for the project's OpenPI environment. Never overwrites the teacher."""
import json,sys,io
import numpy as np
import torch
from PIL import Image
from hybrid_data import ROOT,H,OUT,TASKS,FAMILIES
from hybrid_train import draw
sys.path.insert(0,str(ROOT))
from src.preprocessing import rgb_tensor

def masked_flow(loss,lengths,weights):
    if loss.ndim!=3 or not (0<lengths.min() and lengths.max()<=25): raise ValueError('Invalid time axes')
    if not torch.isfinite(weights).all() or weights.min()<=0:raise ValueError('Invalid advantage weight')
    mask=torch.arange(loss.size(1),device=loss.device)[None,:]<lengths[:,None]
    return (((loss.float().mean(-1)*mask).sum(1)/lengths)*weights).mean()

class HybridStream:
    def __init__(self,model='all10_visual',seed=42):
        from src.dataset import read_robodojo_episodes,RoboDojoDataset,ROBODOJO_REVISION
        self.rng=np.random.default_rng(seed)
        self.model=model
        self.man=json.loads((OUT/'manifest.json').read_text())
        if self.man['revision']!=ROBODOJO_REVISION:raise ValueError('Human revision mismatch')
        with np.load(OUT/'human.npz') as z:self.h={k:z[k] for k in ('episode','task','offset','actions','mask','state')}
        with np.load(OUT/'sim.npz') as z:self.s=dict(z)
        with np.load(OUT/model/'scores.npz') as z:
            self.ok=z['eligible']
            self.weights=z['weights']
        root=ROOT/'data/real-robodojo-teleop-500'
        allowed=set(self.h['episode'])
        eps=[e for e in read_robodojo_episodes(root) if e['episode_index'] in allowed]
        if len(eps)!=len(allowed):raise ValueError('Missing human episodes')
        self.dataset=RoboDojoDataset(eps,50,root=root,revision=None,terminal_windows=True)
        self.dataset.samples=list(zip(self.h['episode'].tolist(),self.h['offset'].tolist()))
        self.logs={e['key']:e for e in self.man['sim']}

    def example(self,source,i):
        if source=='human':
            x=self.dataset[int(i)]
            length=int(self.h['mask'][i].sum())
            np.testing.assert_allclose(x['actions'][:length],self.h['actions'][i,:length],atol=1e-6)
            weight=1.
        else:
            d=self.s
            assert self.ok[i] and source==('explore' if d['exploratory'][i] else 'auto')
            task=TASKS[FAMILIES[d['task'][i]]]
            ep=int(d['episode'][i])
            entry=self.logs[f'{source}_{task}_{ep}']
            folder=OUT if source=='explore' else ROOT/'results'/('practice1' if task in ('plug_in_charger','hang_mugs','insert_tubes') else 'practice2')
            with np.load(folder/'report'/task/f'{ep}.npz') as archive:
                images={k:rgb_tensor(Image.open(io.BytesIO(archive[f"{d['offset'][i]}_{k}"].tobytes()))) for k in
                    ('topdown_left','wrist_left_left','wrist_right_left')}
            length=int(d['mask'][i].sum())
            acts=torch.as_tensor(d['actions'][i,:length],dtype=torch.float32)
            x=dict(images=images,actions=torch.cat([acts,acts[-1:].repeat(50-length,1)]),
                state=torch.tensor(d['state'][i,:14],dtype=torch.float32),previous_action=torch.tensor(d['state'][i,14:],dtype=torch.float32),
                velocity=torch.zeros(14),instruction=entry['instruction'])
            weight=float(self.weights[i])
        x['action_steps']=length
        return x,weight

    def local_coverage(self):
        from src.dataset import RGB_CAMERAS
        missing=set()
        ready=set()
        for ep,e in self.dataset.episodes.items():
            absent=[]
            for key in RGB_CAMERAS.values():
                prefix=f'videos/{key}/'
                location=self.dataset.video_path.format(video_key=key,chunk_index=e[prefix+'chunk_index'],
                    file_index=e[prefix+'file_index'])
                if not (self.dataset.root/location).is_file():absent.append(location)
            missing.update(absent)
            if not absent:ready.add(ep)
        return ready,sorted(missing)

    def schedule(self,local_smoke=False):
        batch=[]
        for src,count in [('human',5),('auto',3),('explore',2)]:
            task=self.h['task'] if src=='human' else self.s['task']
            valid=np.ones(len(task),bool) if src=='human' else self.ok & (self.s['exploratory']==(src=='explore'))
            if local_smoke and src=='human':
                ready,missing=self.local_coverage()
                print('Locally readable episodes',len(ready),'missing raw video files',len(missing))
                valid=np.isin(self.h['episode'],list(ready))
            batch.extend((src,int(i)) for i in draw(task,valid,count,self.rng))
        self.rng.shuffle(batch)
        return batch

def refine(policy,stream,steps,dest,lr=1e-6,anchor=.01):
    """Run only after physical reward validation. Caller supplies the loaded EMA Pi05 wrapper."""
    from src.trainer import torch_policy_batch
    if not str(policy.checkpoint).endswith('/11000') or policy.horizon!=50:raise ValueError('Teacher mismatch')
    if not any(e['success'] for e in stream.man['sim']):
        raise ValueError('No simulator positives to validate critic guidance')
    if stream.local_coverage()[1]: raise ValueError('Stage missing raw videos before training')
    model=policy.model
    for n,p in model.named_parameters():
        if n.startswith('paligemma_with_expert.paligemma.'):p.requires_grad_(False)
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    if not params:raise ValueError('No action parameters')
    dest.mkdir(parents=True,exist_ok=False)
    ref={n:p.detach().clone() for n,p in params.items()}
    opt=torch.optim.AdamW(params.values(),lr=lr,weight_decay=0)
    if not steps>0: raise ValueError('Positive steps required')
    model.train()
    model.paligemma_with_expert.paligemma.eval()
    for step in range(steps):
        batch=stream.schedule()
        opt.zero_grad(set_to_none=True)
        for src,i in batch:
            sample,w=stream.example(src,i)
            obs,actions=torch_policy_batch([sample],policy.preprocess,policy.device)
            loss=masked_flow(model(obs,actions),torch.tensor([sample['action_steps']],device=policy.device),
                torch.tensor([w],device=policy.device))
            (loss/len(batch)).backward()
        for n,p in params.items():
            if p.grad is not None:p.grad.add_(p.detach()-ref[n],alpha=anchor)
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
    torch.save({n:p.detach().cpu() for n,p in params.items()},dest/'candidate.pt')
    model.eval()

if __name__=='__main__':
    s=HybridStream()
    try:
        for src,i in s.schedule(local_smoke=True):
            sample,w=s.example(src,i)
            print(src,i,sample['action_steps'],sample['actions'].shape,len(sample['images']),round(w,4))
    finally:s.dataset.close()

