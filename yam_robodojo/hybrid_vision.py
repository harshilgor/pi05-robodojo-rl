"""Rebuild visual features for all current and bootstrap states using the MRBC encoder."""
from pathlib import Path
import gzip,json,io,hashlib
import numpy as np
import torch
from PIL import Image
from baseline_server import Pi05,CHECKPOINT,read_config
from serve_pi05 import torch_policy_batch,rgb_tensor

ROOT=Path(__file__).resolve().parent
CAM=('topdown_left','wrist_left_left','wrist_right_left')

class Encoded(Exception):
    pass

@torch.inference_mode()
def main():
    policy=Pi05(read_config(Path('configs/final_command.yaml')),CHECKPOINT,True)
    model=policy.model
    visual=[]
    original=model.paligemma_with_expert.embed_image
    def capture(image,*args,**kwargs):
        z=original(image,*args,**kwargs)
        visual.append(torch.nn.functional.adaptive_avg_pool1d(z.float().mean(1)[:,None,:],512).squeeze(1))
        if len(visual)==3: raise Encoded()
        return z
    model.paligemma_with_expert.embed_image=capture
    def encode(samples):
        visual.clear()
        obs,targets=torch_policy_batch(samples,policy.preprocess,policy.device)
        try: model.sample_actions(policy.device,obs,noise=torch.zeros_like(targets))
        except Encoded: pass
        assert len(visual)==3
        result=torch.cat(visual,1).half().cpu().numpy()
        assert np.isfinite(result).all()
        return result
    dest=ROOT/'report'/'features'
    dest.mkdir(exist_ok=True)
    for src in (ROOT.parent/'practice1',ROOT.parent/'practice2',ROOT):
        for log in sorted((src/'report').glob('*/*.json.gz')):
            d=json.loads(gzip.decompress(log.read_bytes()))
            s=d['summary']
            assert s['layout']>=20 and d['checkpoint']==str(CHECKPOINT)
            name=('explore' if src==ROOT else 'auto')+'_'+s['task']+'_'+str(s['episode'])
            out=dest/(name+'.npz')
            if out.exists(): continue
            frames=log.parent/f"{s['episode']}.npz"
            times=list(range(0,s['steps'],25))+[s['steps']]
            result=[]
            with np.load(frames) as archive:
                for start in range(0,len(times),8):
                    samples=[]
                    for t in times[start:start+8]:
                        row=d['rows'][t+s['prefix']]
                        images={k:rgb_tensor(Image.open(io.BytesIO(archive[f'{t}_{k}'].tobytes()))) for k in CAM}
                        samples.append(dict(images=images,state=torch.tensor(row['state'],dtype=torch.float32),
                            previous_action=torch.tensor(row.get('applied_action',row['state']),dtype=torch.float32),
                            velocity=torch.zeros(14),actions=torch.zeros(policy.horizon,14),instruction=d['instruction']))
                    result.append(encode(samples))
            np.savez(out,vision=np.concatenate(result),offsets=times,checkpoint=str(CHECKPOINT),
                sha=hashlib.sha256(frames.read_bytes()).hexdigest())
            print(name,len(times),flush=True)

if __name__=='__main__': main()

