"""Run with the verified OpenPI environment, from the original project root."""
import json, os, shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from baseline_server import verify, CHECKPOINT
from serve_pi05 import Pi05, read_config, torch_policy_batch
from src.dataset import RoboDojoDataset, split_robodojo_episodes, read_robodojo_episodes, ROBODOJO_REVISION

D=Path(__file__).resolve().parent
OUT=D/'cache'
OUT.mkdir(exist_ok=True)


@torch.no_grad()
def main():
    cfg=read_config(Path('configs/final_command.yaml'))
    root=Path(cfg['pi05']['dataset'])
    splits=split_robodojo_episodes(read_robodojo_episodes(root),**cfg['pi05']['dataset_split'])
    episodes=[dict(e,split=k) for k,rows in splits.items() for e in rows]
    assert len(episodes)==500
    ds=RoboDojoDataset(episodes,50,root=root,revision=ROBODOJO_REVISION,terminal_windows=True)
    manifest=[dict(id=e['episode_index'],task=e['task_family'],split=e['split'],length=e['length'],
                   instruction=e['instruction']) for e in episodes]
    (OUT/'manifest.json').write_text(json.dumps(dict(episodes=manifest,revision=ROBODOJO_REVISION,
        checkpoint=str(CHECKPOINT),ema=True,samples=4,stride=25,feature='per-camera token mean, 512 pooled channels')))
    paths=set()
    for e in episodes:
        for k,v in e.items():
            if k.startswith('videos/') and k.endswith('/chunk_index'):
                p=k[:-11]
                paths.add(root/ds.video_path.format(video_key=k.split('/')[1],chunk_index=v,file_index=e[p+'file_index']))
    missing=[str(p) for p in paths if not p.is_file()]
    print('DATA',len(paths),len(missing),missing[:3],shutil.disk_usage('.').free,flush=True)
    if missing:
        (OUT/'missing.json').write_text(json.dumps(missing))
        raise RuntimeError('Missing video shards')
    policy=Pi05(cfg,CHECKPOINT,True)
    verify(policy,cfg)
    shutil.copy(D/'verified.json',OUT)
    model=policy.model
    visual=[]
    orig=model.paligemma_with_expert.embed_image
    def capture(image,*args,**kwargs):
        z=orig(image,*args,**kwargs)
        v=z[::4].float().mean(1)
        visual.append(torch.nn.functional.adaptive_avg_pool1d(v[:,None,:],512).squeeze(1))
        return z
    model.paligemma_with_expert.embed_image=capture
    def predict(batch):
        visual.clear()
        inputs=[item for _,item in batch]
        # Tokenize and normalize each observation once before collating four noise samples.
        prepared={id(x):policy.preprocess(x) for x in inputs}
        obs,targets=torch_policy_batch([x for x in inputs for _ in range(4)],lambda x:prepared[id(x)],policy.device)
        noise=torch.cat([torch.randn((4,*targets.shape[1:]),device=policy.device,
             generator=torch.Generator(device=policy.device).manual_seed(seed)) for seed,_ in batch])
        out=model.sample_actions(policy.device,obs,noise=noise).float().cpu().numpy()
        assert len(visual)==3, len(visual)
        features=torch.cat(visual,1).half().cpu().numpy()
        result=[]
        for j,x in enumerate(inputs):
            values=policy.preprocess.restore_actions(out[j*4:j*4+4],x['state'],x['previous_action'])
            result.append((values.mean(0),values.std(0).mean(0),features[j]))
        return result
    ds.samples=[(e['episode_index'],t) for e in episodes for t in range(e['length'])]
    index={ep:idx for idx,(ep,t) in enumerate(ds.samples) if not t}
    def load(ep,t):
        return ep*100000+t,ds[index[ep]+t]
    def fetch(ep,ts):
        return [load(ep,t) for t in ts]
    # Round-robin by family with validation represented early even on interrupted runs.
    groups={}
    for e in sorted(episodes,key=lambda e:e['episode_index']):
        groups.setdefault((e['task_family'],e['split']),[]).append(e)
    order=[]
    for i in range(40):
        for fam in sorted(set(k[0] for k in groups)):
            for part in (['train','validation','test'] if i%8==0 else ['train']):
                g=groups[fam,part]
                if g: order.append(g.pop())
    order.extend(e for g in groups.values() for e in g)
    assert len(order)==500
    start=time.monotonic()
    count=0
    n=int(os.getenv('CACHE_BATCH','1'))
    with ThreadPoolExecutor(1) as pool:
        for e in order:
            ep=e['episode_index']
            file=OUT/f'{ep:03}.npz'
            if file.exists(): continue
            if shutil.disk_usage('.').free<140_000_000: raise OSError('Cache disk guard')
            ts=list(range(0,e['length'],25))
            data=[]
            job=pool.submit(fetch,ep,ts[:n])
            for i in range(0,len(ts),n):
                batch=job.result()
                if i+n<len(ts): job=pool.submit(fetch,ep,ts[i+n:i+2*n])
                if count==0:
                    a=predict(batch[:1])[0]
                result=predict(batch)
                if count==0:
                    gap=float(np.abs(result[0][0]-a[0]).max())
                    print('batch parity',gap,flush=True)
                    if gap>.002: raise RuntimeError('Use CACHE_BATCH=1')
                for (seed,x),(base,std,feat) in zip(batch,result):
                    data.append(dict(frame=seed%100000,state=x['state'].numpy(),prev=x['previous_action'].numpy(),
                        expert=x['actions'][:25].numpy(),valid=min(25,x['action_steps']),pred=base,
                        sigma=std,vision=feat))
                count+=len(batch)
                if count in (8,32): print('BENCH',count,(time.monotonic()-start)/count,flush=True)
            arrays={k:np.stack([r[k] for r in data]) for k in data[0]}
            assert all(np.isfinite(a).all() for a in arrays.values())
            with file.with_suffix('.tmp').open('wb') as f: np.savez(f,**arrays)
            file.with_suffix('.tmp').replace(file)
            print('DONE',ep,count,round((time.monotonic()-start)/count,4),flush=True)
    ds.close()
    assert len(list(OUT.glob('*.npz')))==500


if __name__=='__main__':
    main()
