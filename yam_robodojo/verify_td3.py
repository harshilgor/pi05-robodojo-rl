"""Audit a finished smoke run on CPU without Isaac or the frozen policy."""
import json
from collections import Counter
from pathlib import Path
import sys
import torch


def check(root):
    if (root/'exitcode').read_text().strip()!='0':
        raise RuntimeError("See verify.txt and train.txt")
    verified=json.loads((root/'verified.json').read_text())
    s=torch.load(root/'latest.pt',map_location='cpu',weights_only=True)
    assert verified['checkpoint']==s['protocol']['checkpoint'] and verified['averaged'] and verified['samples']==4
    episodes=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
    steps=[json.loads(line) for line in (root/'steps.jsonl').read_text().splitlines()]
    train=[r for r in steps if r['mode']=='train']
    assert len(train)==s['count']==128 and all(r['layout']>=20 for r in train)
    assert all(r['updates']==s['updates'] for r in steps if r['mode']!='train')
    assert s['updates']==sum('critic_loss' in r for r in train)>0
    actors=sum('actor_loss' in r for r in train)
    assert actors==s['updates']//s['cfg']['delay']>0
    assert torch.isfinite(s['rows']).all() and torch.equal(s['rows'][:,56:70],torch.tensor([r['delta'] for r in train]))
    assert all(torch.isfinite(w).all() for w in s['net'].values())
    assert s['net']['actor.4.weight'].abs().max()>0
    base,ev=episodes[-2:]
    assert base['mode']=='base' and ev['mode']=='eval'
    assert base['layout']==ev['layout']<10 and base['seed']==ev['seed']
    assert base['mean_abs_normalized_delta']==0 and ev['mean_abs_normalized_delta']>0
    print(dict(steps=Counter(r['mode'] for r in steps),critic_updates=s['updates'],actor_updates=actors))
    for r in episodes:
        print(r)


if __name__=='__main__':
    check(Path(sys.argv[1]))
