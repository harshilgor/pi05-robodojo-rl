"""Policy-independent curriculum, physical handoff checks and experience accounting."""
import numpy as np
from yam_domain import split

def plan(history,bank,layouts,i):
    available=[k for k in layouts if split(k)=='train']
    if not available: raise ValueError('Missing train layouts')
    # Always collect fresh starts. Ease back toward earlier stages after repeated wins.
    pool=[b for b in bank if b['layout'] in available and not b.get('invalid')]
    if i%3!=0 and pool:
        def priority(b):
            attempts=[h for h in history if h['source']==b['id']]
            return (sum(h['success'] for h in attempts)<2,-len(attempts),b['level'])
        best=max(pool,key=priority)
        if priority(best)[0]: return best
    used=[h['layout'] for h in history if h['source']=='reset']
    return dict(layout=min(available,key=used.count),id='reset',level=0)


def milestone(rows):
    if len(rows)<10: return 0
    first,last=rows[0],rows[-1]
    best=0
    family=first['family']
    if family in ('13','17'):
        return min(3,max(0,first.get('remaining',0)-last.get('remaining',0)))
    if family=='35':
        events=last['events']
        return 0 if events['lifted'] else min(3,len(set(events['pushed'])))
    movable={'03':('car','electric_toothbrush','hammer','shoe'),'05':('mug',),
        '20':('charger',),'21':('tube',),'28':('cat',),'39':('cat',),'34':('block',)}
    for k,p0 in first['objects'].items():
        if not k.startswith(movable.get(family,())): continue
        for side in (0,1):
            def measure(f):
                p=np.array(f['objects'][k][:3])
                return p,np.array(f['hands'][side])-p,f['state'][side*7+6]
            series=[measure(f) for f in rows[-10:]]
            p,off,g=series[-1]
            if np.linalg.norm(off)<.065 and g>.65: best=max(best,1)
            if all(x[2]>p0[2]+.03 and np.linalg.norm(d)<.09 and a<.85 and
                   np.linalg.norm(d-off)<.012 for x,d,a in series):
                best=max(best,2)
                target={'20':'socket','05':'cup_holder','21':'slot','03':'box','34':'stack_base'}.get(family)
                if family=='39': target='basket'+k[3]
                if target and np.linalg.norm(p[:2]-np.array(last['objects'][target][:2]))<.10:
                    best=3
    return best


def matches(rows,ref):
    f=rows[-1]
    if f['layout']!=ref['layout'] or f['task']!=ref['task'] or f['step']!=ref['step']: return False
    if set(f['objects'])!=set(ref['objects']): return False
    if not np.allclose(f['state'],ref['state'],rtol=0,atol=.025): return False
    for k,p in f['objects'].items():
        q=ref['objects'][k]
        if not np.linalg.norm(np.subtract(p[:3],q[:3]))<.008: return False
        if not abs(np.dot(p[3:],q[3:]))>.996: return False
    return True


def candidates(rows,episode):
    found={}
    for i in range(25,len(rows)-1,25):
        level=milestone(rows[:i+1])
        if level and level not in found:
            found[level]=dict(id=f'{episode}-{i}',episode=episode,step=i,level=level,layout=rows[0]['layout'])
    return list(found.values())

