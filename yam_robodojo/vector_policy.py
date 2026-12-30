"""One forward pass per group with independent noise streams and action restoration."""
import numpy as np
import torch
from PIL import Image

@torch.no_grad()
def predict_group(policy,requests,batch,rgb,samples=4):
    if not 1<=len(requests)<=3:raise ValueError('Invalid batch size')
    items=[]
    for r in requests:
        item=dict(images={k:rgb(Image.frombytes('RGB',(w,h),b)) for k,(h,w,b) in r['images'].items()},
            state=torch.tensor(r['state'],dtype=torch.float32),previous_action=torch.tensor(r['previous_action'],dtype=torch.float32),
            instruction=r['instruction'],velocity=torch.zeros(14),actions=torch.zeros(policy.horizon,14))
        items.append(item)
    prepared={id(x):policy.preprocess(x) for x in items}
    obs,targets=batch([x for x in items for _ in range(samples)],lambda x:prepared[id(x)],policy.device)
    noise=torch.cat([torch.randn((samples,*targets.shape[1:]),device=policy.device,
        generator=torch.Generator(device=policy.device).manual_seed(r['seed'])) for r in requests])
    y=policy.model.sample_actions(policy.device,obs,noise=noise).float()
    if y.shape!=targets.shape:raise ValueError('Batch mismatch')
    mean=y.reshape(len(items),samples,*y.shape[1:]).mean(1).cpu().numpy()
    result=np.asarray([policy.preprocess.restore_actions(a,r['state'],r['previous_action']) for a,r in zip(mean,requests)])
    if result.shape!=(len(items),50,14) or not np.isfinite(result).all():raise ValueError('Invalid predictions')
    return result

