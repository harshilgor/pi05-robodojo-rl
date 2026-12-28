"""Run from any directory. CPU-only reward checks, including optional Isaac traces."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from yam_rewards import Progress, potential, COMPONENTS

root = Path(__file__).resolve().parents[1]/'results'
out = root/'charger_validation'
out.mkdir(exist_ok=True)


def scene(t,x=0,z=0,g=.4,d=0,goal=.5,insert=False,end=None):
    return dict(step=t, family='20',layout=0,objects={'charger':[x,0,z],'socket':[goal,0,0]},
                hands=[[x+d,0,z],[1,1,1]],state=[0]*6+[g]+[0]*6+[1],
                events={'inserted':['charger'] if insert else []},
                terminated=end in ('success','failure'),truncated=end=='timeout',success=end=='success')


def checks():
    base = scene(0,d=.3)
    def score(**kw):
        return potential(scene(1,**kw),base)
    assert score(z=.08,goal=.1)['carry']==0, 'socket motion'
    for kw in [dict(x=.4),dict(z=.08,g=1),dict(z=.08,d=.12),dict(x=.4,z=.08,g=1)]:
        s = score(**kw)
        assert s['lift']==s['carry']==0
    for gamma in [1,.997]:
        for end,expected in [('failure',-1),('success',1),('timeout',0)]:
            p = Progress(base,gamma)
            total = 0
            for i in range(1,201):
                f = scene(i,x=.4,z=.08) if i%2 else scene(i,d=.3,end=end if i==200 else None)
                total += gamma**(i-1)*p.step(f)['reward']
            assert abs(total-expected*gamma**199)<1e-9
        p = Progress(base,gamma)
        assert p.step(scene(1,z=.08,end='timeout'))['reward']>0

    # Compare peak physical progress, independently ordered by intended milestones.
    # Multipliers only. Reject any combination that could outweigh native success.
    weights = np.array(list(product(np.linspace(.5,1.5,7),repeat=4)))
    def ranks(seed,n):
        rng = np.random.default_rng(seed)
        valid = np.ones(len(weights),bool)
        for _ in range(n):
            z = rng.uniform(.063,.12)
            states = [base,scene(1,d=0,g=1),scene(2,d=0,z=z),
                      scene(3,x=rng.uniform(.04,.12),z=z,d=rng.uniform(.03,.049)),
                      scene(4,x=rng.uniform(.48,.5),z=z,d=0),
                      scene(5,x=.5,g=1,d=.35,insert=True)]
            features = np.array([[potential(f,base)[k] for k in COMPONENTS[:4]] for f in states])
            valid &= (np.diff(features,axis=0)@weights.T>0).all(axis=0)
            valid &= (features@weights.T<1).all(axis=0)
        return valid
    train = ranks(42,64)
    test = ranks(917,64)
    default = (weights==1).all(axis=1)
    assert (default & train & test).any()
    return dict(candidates=len(weights),development=int(train.sum()),both=int((train & test).sum()),
                original_weights_pass=True)


def audit(path):
    rows = [json.loads(line) for line in path.open()]
    p = Progress(rows[0])
    scores = [p.step(f) for f in rows[1:]]
    initial = rows[0]['objects']['charger'][2]
    values = [sum(s['potential'].values()) for s in scores]
    peak = int(np.argmax(values))+1
    return dict(steps=len(scores),lift_cm=round(100*max(f['objects']['charger'][2]-initial for f in rows),2),
                peak=round(max(values),4),peak_step=peak,phase=rows[peak].get('phase','checkpoint'),
                insertion_frames=sum(bool(f['events']['inserted']) for f in rows),
                success=rows[-1]['success'],ending=rows[-1]['reason'] if p.done else 'script stopped')


if __name__=='__main__':
    report = dict(synthetic=checks(),episodes={})
    for label,paths in [('checkpoint',(root/'skills_11000/results/plug_in_charger').glob('*/*.jsonl')),
                        ('physics',(out/'physics').glob('*.jsonl'))]:
        for path in sorted(paths):
            report['episodes'][label+' '+path.stem] = audit(path)
    data = json.dumps(report,indent=2)
    (out/'validation.json').write_text(data)
    print(data)
    html = """<!doctype html><meta charset=utf-8><title>Charger reward validation</title>
    <style>body{margin:4% auto;width:92%;max-width:1080px;font:16px system-ui;color:#173044;background:#f6f8fa}
    article{background:white;padding:18px;margin:16px 0;border-radius:12px}
    img{width:100%}strong{color:#a44819}svg{width:100%;height:110px;background:#eff5f6}
    section{display:grid;grid-template-columns:1fr 1fr;gap:20px}h2{font-size:19px}</style>
    <h1>Charger insertion · Reward validation</h1>
    <p>Step 11,000 and scripted controls. Each line shows progress potential over time on a fixed 0 to 0.45 scale.
    Peaks measure intermediate progress. Only RoboDojo determines success.</p>"""
    html += f"<p>{report['synthetic']['both']} of 2,401 weight combinations passed both synthetic sets. These checks cannot identify the best weights for training.</p><section>"
    for name,r in report['episodes'].items():
        side = name[-1]
        path = out/'physics'/f'{side}.jsonl' if name.startswith('physics') else next((root/'skills_11000/results/plug_in_charger').glob(f'*/{side}.jsonl'))
        rows = list(map(json.loads,path.read_text().splitlines()))
        points = ' '.join(f"{i*600/r['steps']:.1f},{100-sum(potential(f,rows[0]).values())*215:.1f}" for i,f in enumerate(rows))
        title = {'physics 0':'Replayed grasp then scripted control · 0','physics 1':'Scripted control · 1'}.get(name,name.capitalize())
        html += f"""<article><h2>{title}</h2><strong>{'Success' if r['success'] else 'No success'}</strong> · {r['ending']} · {r['steps']} steps
        <p>Max lift {r['lift_cm']} cm · {r['insertion_frames']} inserted frames</p>
        <svg viewBox="0 0 600 110" preserveAspectRatio="none"><polyline points="{points}" fill="none" stroke="#007d78" stroke-width="2"/></svg>
        <p>Peak {r['peak']} at step {r['peak_step']} · {r['phase']}</p>"""
        if name.startswith('physics'):
            images = sorted((out/'physics').glob(side+'_*.jpg'))
            if images:
                paths = [str('physics/'+p.name) for p in images]
                html += f"""<img src="{paths[0]}"><input style="width:100%" aria-label="Simulation frame" type=range min=0 max={len(paths)-1} value=0 oninput='this.previousElementSibling.src=({json.dumps(paths)})[this.value];this.nextElementSibling.textContent=({json.dumps(paths)})[this.value]'><small>{paths[0]}</small>"""
        html += '</article>'
    (out/'index.html').write_text(html+'</section>',encoding='utf-8')
