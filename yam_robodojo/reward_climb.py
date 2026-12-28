"""Dense physical progress and bounded reward-weighted regression for 25-command windows."""
import numpy as np
from collections import deque

def charger(row,initial):
    p=np.asarray(row['objects']['charger'][:3],float)
    p0=np.asarray(initial['objects']['charger'][:3],float)
    goal=np.asarray(initial['objects']['socket'][:3],float)
    hands=np.asarray(row['hands'],float)
    grip=np.asarray(row['state'])[[6,13]]
    if hands.shape!=(2,3) or not np.isfinite(np.r_[p,p0,goal,hands.ravel(),grip]).all():
        raise ValueError('invalid telemetry')
    dist=np.linalg.norm(hands-p,axis=1)
    # Pushing the charger toward a stationary hand cannot improve approach.
    reach_dist=np.maximum(dist,np.linalg.norm(hands-p0,axis=1))
    near=np.clip((.095-dist)/.055,0,1)
    closed=np.clip((.85-grip)/.25,0,1)
    control=(near*closed).max()
    height=np.clip((p[2]-p0[2]-.012)/.048,0,1)
    xy=np.linalg.norm(p[:2]-goal[:2])
    initial_xy=np.linalg.norm(p0[:2]-goal[:2])
    carry=np.clip((initial_xy-xy)/max(.10,initial_xy),0,1)
    inserted='charger' in row['events'].get('inserted',[])
    return dict(approach=.05/(1+(reach_dist.min()/.14)**2),
        precision=.03*np.exp(-reach_dist.min()/.035),
        lift=.12*max(control*height,inserted),
        transport=.18*max(control*height*carry,inserted),
        insert=.20*float(inserted))

def signals(row,initial):
    if initial['family']=='20':return charger(row,initial)
    from yam_rewards import potential
    return potential(row,initial)

def score(rows,prefix=0):
    """No reward for retaining or recovering an old best. Charge losses at the current step."""
    first=rows[0]
    initial=signals(first,first)
    keys=list(initial)
    values=np.array([list(signals(r,first).values()) for r in rows],float)
    if not np.isfinite(values).all() or not 0<=prefix<len(rows)-1:raise ValueError('bad episode')
    # A new high must persist for five ticks. Reset and replay prefix never earn credit.
    history=deque([values[0]]*5,maxlen=5)
    frontier=values[0].copy()
    dense=np.zeros_like(values)
    for j,val in enumerate(values):
        if first['family']=='20' and val[2]>.001:
            # Do not penalize a hand for leaving the original location while carrying.
            val[:2]=np.maximum(val[:2],frontier[:2])
        history.append(val)
        stable=np.min(history,axis=0)
        if j<=prefix:
            frontier=np.maximum(frontier,val)
            continue
        gain=np.maximum(0,stable-frontier)
        frontier+=gain
        dense[j]=gain-np.maximum(0,values[j-1]-val)
    outcome=np.zeros(len(rows))
    if rows[-1].get('success',False):outcome[-1]=1
    elif rows[-1].get('reason')=='native_failure':outcome[-1]=-1
    if any(r.get('terminated',False) for r in rows[:-1]):raise ValueError('post-terminal row')
    rewards=dense.sum(1)+outcome
    # 100-tick local return. A drop shortly after a lift reduces credit for the lead-in.
    chunks=[]
    for i in range(prefix,len(rows)-1,25):
        end=min(i+25,len(rows)-1)
        until=min(i+100,len(rows)-1)
        immediate=float(rewards[i+1:end+1].sum())
        future=float(rewards[end+1:until+1].sum())
        utility=immediate+min(future,.35*future)
        # Avoid treating a decline or an idle lead-in as a good command.
        if immediate<=0:utility=min(utility,immediate)
        chunks.append(dict(t=i-prefix,n=end-i,immediate=immediate,utility=utility,
            weight=float(np.exp(np.clip(utility/.025,-2,2)))))
    body=values[prefix:]
    return dict(terms=keys,peak=dict(zip(keys,body.max(0).tolist())),start=dict(zip(keys,body[0].tolist())),
        end=dict(zip(keys,body[-1].tolist())),net=float(rewards.sum()),success=bool(rows[-1].get('success')),
        reason=rows[-1]['reason'],chunks=chunks,steps=len(body)-1,
        tick_reward=rewards[prefix+1:].tolist(),components=dense[prefix+1:].tolist())

def order(stats):
    # Native outcome first, then sustained progress, never peak alone.
    return (int(stats['success']),int(stats['reason']!='native_failure'),stats['net'])

def positive(stats):
    return [c for c in stats['chunks'] if c['n']==25 and c['immediate']>.0001 and c['utility']>.0001]

def paired_result(pairs):
    if not pairs:return 'insufficient'
    if any(not same for base,cand,same in pairs):return 'unmatched'
    if any(order(cand)<order(base) for base,cand,_ in pairs):return 'retain_teacher'
    if sum(int(c['success'])-int(b['success']) for b,c,_ in pairs)>0:return 'confirm_on_more_layouts'
    return 'retain_teacher'

