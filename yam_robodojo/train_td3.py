"""Online TD3 driver. Importing this module does not launch Isaac."""
import json
import os
from pathlib import Path
import sys
import time
import traceback


def rollout(env,agent,plan,layout,mode,seed,execute,budget,log):
    import numpy as np
    import torch
    from yam_domain import split
    partition = split(layout)
    if (mode=='train') != (partition=='train') or partition=='test':
        raise ValueError("Use train layouts for learning and validation layouts for comparisons")
    if not 1<=execute<=50 or budget<1 or agent.cfg.gamma!=env.gamma:
        raise ValueError("Invalid cadence, budget or discount")
    for attempt in range(3):
        try:
            obs,info = env.reset(seed=seed,options=dict(layout=layout,domain=dict(split=partition,mode='baseline',seed=seed)))
            break
        except Exception as exc:
            if type(exc).__name__!='UnStableError' or attempt==2:
                raise
            print("Retrying unstable reset",layout,attempt+1,flush=True)
    previous = obs['state'].copy()
    chunk = None

    def context(t):
        nonlocal chunk
        i = t%execute
        if i==0:
            chunk = np.asarray(plan(obs,previous,seed*100000+t),dtype=np.float32)
            if chunk.shape!=(50,14) or not np.isfinite(chunk).all():
                raise ValueError("Invalid frozen policy output")
        x = torch.tensor(np.concatenate((obs['state'],previous,chunk[i],chunk[min(i+5,49)])),dtype=torch.float32)
        if x.shape!=(56,) or not torch.isfinite(x).all():
            raise ValueError("Invalid robot state")
        return x

    x = context(0)
    total = peak = magnitude = 0.
    start = time.monotonic()
    for t in range(budget):
        a = agent.act(x,mode)
        obs,r,term,trunc,info = env.step(a.numpy())
        previous = np.asarray(info['applied_action'],dtype=np.float32)
        u = agent.effective(x,torch.tensor(previous))
        if not np.isfinite(r) or not torch.isfinite(u).all() or u.abs().max()>1.001:
            raise ValueError("Invalid reward or applied correction")
        cut = not term and (trunc or t+1==budget)
        # Time limits bootstrap from the final pre-reset observation, including replans.
        y = torch.zeros_like(x) if term else context(t+1)
        metrics = {}
        if mode=='train':
            agent.replay.add(x,u,r,y,term,cut)
            metrics = agent.update()
        detail = info['reward_detail']
        phi = sum(detail['potential'].values())
        total += agent.cfg.gamma**t*r
        peak = max(peak,phi)
        magnitude += u.abs().mean().item()
        log(dict(mode=mode,layout=layout,seed=seed,step=t+1,updates=agent.updates,
                 reward=r,details=detail,delta=u.tolist(),terminated=term,truncated=cut,**metrics))
        x = y
        if term or cut:
            break
    return dict(mode=mode,layout=layout,seed=seed,steps=t+1,success=bool(info['success']),
                reason=info['reason'] if term or trunc else 'budget',discounted_return=total,
                peak_progress=peak,mean_abs_normalized_delta=magnitude/(t+1),
                seconds=time.monotonic()-start,updates=agent.updates)


def run(yam):
    import torch
    from td3 import TD3, Config
    from yam_rewards import ShapedYam
    from yam_tasks import YamTaskEnv
    from yam_domain import select
    a = yam.args
    torch.set_num_threads(1)
    if a.policy!='pi05_finetuned' or a.task_name!='plug_in_charger':
        raise ValueError("This pilot requires the fine-tuned charger policy")
    smoke = os.getenv('TD3_SMOKE')=='1'
    cfg = Config(capacity=1024,batch=32,warmup=64) if smoke else Config()
    sim = yam.build_env()
    yam.support_weight(sim,a.weight_support)
    raw = YamTaskEnv(sim,yam,a.max_steps)
    env = ShapedYam(raw,cfg.gamma)
    agent = TD3(env.action_space.low,env.action_space.high,cfg)
    train = select(raw,'train')
    validation = select(raw,'validation')
    if not train or not validation:
        raise ValueError("Missing training or validation layouts")
    protocol = dict(task=a.task_name,checkpoint='checkpoints/pi05_robodojo_lora/final_command_torch/11000',
                    execute=a.execute,horizon=a.max_steps,gravity=a.weight_support,train=train,
                    reward_version=1)
    out = Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'latest.pt'
    resume = os.getenv('TD3_RESUME')=='1'
    if resume:
        agent.load(path,protocol)
    elif path.exists() or (out/'steps.jsonl').exists():
        raise FileExistsError("Use a fresh directory or explicitly resume latest.pt")
    budget = int(os.getenv('TD3_STEPS','128' if smoke else '10000'))
    pairs = int(os.getenv('TD3_PAIRS','1' if smoke else '2'))
    if not 0<=pairs<=len(validation) or budget<agent.replay.count:
        raise ValueError("Invalid comparison count or cumulative budget")
    mode_filter = os.getenv('TD3_COMPARE','both')
    if mode_filter not in ('both','base','eval'):
        raise ValueError("Invalid TD3_COMPARE")
    client = yam.Pi05Client('')
    def plan(obs,prev,seed):
        client.instruction = obs['instruction']
        raw_obs = {'vision':{c:{'color':obs['images'][key]} for c,key in yam.CAMERAS.items()}}
        chunk = client(raw_obs,obs['state'],seed=seed,previous_action=prev)
        if (client.checkpoint!=protocol['checkpoint'] or not client.metadata['averaged']
                or client.metadata['samples']!=4):
            raise RuntimeError("Unexpected checkpoint or sampling protocol")
        return chunk
    try:
        with (out/'steps.jsonl').open('a',buffering=1) as f, (out/'episodes.jsonl').open('a',buffering=1) as e:
            def episode(layout,mode,seed,n):
                def record(row):
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                result = rollout(env,agent,plan,layout,mode,seed,a.execute,n,record)
                e.write(json.dumps(result,allow_nan=False)+'\n')
                print('TD3',result,flush=True)
            while agent.replay.count<budget:
                i = agent.episodes
                episode(train[i%len(train)],'train',cfg.seed+i,min(a.max_steps,budget-agent.replay.count))
                agent.episodes += 1
                agent.save(path,protocol)
            if smoke:
                if agent.updates<2 or not agent.net.actor[-1].weight.detach().abs().max().item()>0:
                    raise RuntimeError("No learned actor update")
                agent.load(path,protocol)
            for layout in validation[:pairs]:
                for mode in (('base','eval') if mode_filter=='both' else (mode_filter,)):
                    episode(layout,mode,layout,a.max_steps)
    finally:
        client.connection.close()
        env.close()


if __name__=='__main__':
    import run_yam
    try:
        run(run_yam)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

