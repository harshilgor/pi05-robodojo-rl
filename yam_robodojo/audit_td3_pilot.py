"""Verify the charger pilot against the replay and produce paired episode metrics."""
import csv
import json
import sys
from pathlib import Path
import torch
import numpy as np


def audit(root):
    assert (root/'exitcode').read_text().strip()=='0'
    verified=json.loads((root/'verified.json').read_text())
    s=torch.load(root/'latest.pt',map_location='cpu',weights_only=True)
    assert verified['checkpoint']==s['protocol']['checkpoint'] and verified['averaged'] and verified['samples']==4
    assert verified['checkpoint'].endswith('/11000')
    cfg=s['cfg']
    episodes=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
    steps=[json.loads(line) for line in (root/'steps.jsonl').read_text().splitlines()]
    train=[r for r in steps if r['mode']=='train']
    assert len(train)==s['count']==10000 and all(r['layout']>=20 for r in train)
    assert all(r['updates']==s['updates'] for r in steps if r['mode']!='train')
    assert s['updates']==sum('critic_loss' in r for r in train)==10001-max(cfg['warmup'],cfg['batch'])
    actors=sum('actor_loss' in r for r in train)
    assert actors==s['updates']//cfg['delay']
    assert all(torch.isfinite(w).all() for key in ('net','target') for w in s[key].values())
    assert s['net']['actor.4.weight'].abs().max()>0
    replay=s['rows']
    assert torch.isfinite(replay).all()
    assert torch.equal(replay[:,56:70],torch.tensor([r['delta'] for r in train]))
    torch.testing.assert_close(replay[:,70],torch.tensor([r['reward'] for r in train],dtype=torch.float32))
    assert torch.equal(replay[:,-2:],torch.tensor([[r['terminated'],r['truncated']] for r in train]).float())
    assert torch.equal(replay[1:,:56][~replay[:-1,-2:].bool().any(1)],replay[:-1,71:127][~replay[:-1,-2:].bool().any(1)])
    print('Training steps, critic updates, actor updates',len(train),s['updates'],actors)
    panels=[]
    cursor=0
    pairs={}
    for e in episodes:
        rows=steps[cursor:cursor+e['steps']]
        cursor+=len(rows)
        assert len(rows)==e['steps']
        assert all(r['step']==i+1 and all(r[k]==e[k] for k in ('mode','layout','seed')) for i,r in enumerate(rows))
        assert rows[-1]['terminated'] or rows[-1]['truncated']
        assert e['success']==(rows[-1]['details']['outcome']==1)
        assert np.isclose(sum(r['reward']*cfg['gamma']**i for i,r in enumerate(rows)),e['discounted_return'])
        for name in ('reach','lift','carry','insert'):
            values=np.array([r['details']['potential'][name] for r in rows])
            e['peak_'+name]=float(values.max())
            e[name+'_ticks']=int((values>0).sum())
        d=np.abs(np.array([r['delta'] for r in rows]))
        assert d.max()<1.001 and (e['mode']!='base' or d.max()==0)
        e['saturation_fraction']=float((d>=.999).mean())
        signed=np.array([r['delta'] for r in rows])
        e['fixed_direction_channels']=int((np.abs(np.sign(signed).sum(0))==len(d)).sum())
        if e['mode']!='train':
            assert e['layout']<10
            pairs.setdefault((e['layout'],e['seed']),[]).append(e['mode'])
        def line(values,maximum,color):
            points=' '.join(f'{i*600/len(values):.2f},{100-98*v/maximum:.2f}' for i,v in enumerate(values))
            return f'<polyline fill="none" stroke="{color}" stroke-width="1.4" points="{points}"/>'
        phi=[sum(r['details']['potential'].values()) for r in rows]
        chart=line(phi,.45,'#007766')+line(d.mean(1),1,'#b64915')
        panels.append(f"""<article><h3>{e['mode'].upper()} · Layout {e['layout']}</h3>
        {e['steps']:,} actions · {e['reason']} · peak progress {max(phi):.3f}
        <svg viewBox="0 0 600 105" preserveAspectRatio="none">{chart}</svg>
        {e['lift_ticks']} lift ticks · {e['carry_ticks']} carry ticks · {e['insert_ticks']} insertion ticks
        <br>{e['saturation_fraction']:.1%} of correction values at the limit</article>""")
        print(e['mode'],e['layout'],e['steps'],e['reason'],*(round(e[k],5) for k in
              ('peak_progress','peak_lift','peak_carry','peak_insert','mean_abs_normalized_delta','saturation_fraction')),e['lift_ticks'])
    assert cursor==len(steps) and len(pairs)==2 and all(sorted(m)==['base','eval'] for m in pairs.values())
    page="""<!doctype html><meta charset=utf-8><title>Charger · 10,000 actions</title>
    <style>body{font:16px/1.55 system-ui;color:#173344;background:#f4f6f7;margin:4% auto;max-width:1150px;padding:15px}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:16px}
    article{padding:18px;background:white;border-radius:10px}svg{display:block;width:100%;height:135px;background:#f5f8fa;margin:14px 0}
    h3{margin:0}a{color:#00695c}</style>
    <h1>Charger insertion · 10,000 training actions</h1>
    <p>Frozen π0.5 at step 11,000 with residual TD3. The paired trials use identical layout IDs and inference seeds.
    BASE runs the frozen policy and EVAL adds the learned corrections without exploration.</p>
    <p><b style="color:#007766">Progress potential (0–0.45)</b> and <b style="color:#b64915">mean absolute normalized correction (0–1)</b>
    over each episode. A tick counts when the corresponding reward component is positive. Lift and carry are proxies.
    The correction limit counts individual command values reaching at least 99.9% of their allowed magnitude.</p>
    <a href="metrics.csv">Episode metrics</a> · <a href="episodes.jsonl">Raw summaries</a>
    <h2>Paired validation</h2><main>"""+''.join(panels[i] for i in (-4,-2,-3,-1))+'</main><h2>Training</h2><main>'+''.join(panels[:-4])+'</main>'
    (root/'index.html').write_text(page,encoding='utf8')
    with (root/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(episodes[0]))
        w.writeheader()
        w.writerows(episodes)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
