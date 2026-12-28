from pathlib import Path
import json,gzip
import numpy as np
from itertools import groupby
from mrbc_data import ROOT, JOINT, GRIP, csvsave
from skill_score import score
out=ROOT/'results/mrbc_physical/report'
metrics=[]
events={}
page="""<!doctype html><meta charset=utf-8><title>Isaac · V1 comparison</title>
<style>body{font:16px/1.55 system-ui;background:#eef3f6;color:#193646;max-width:1120px;margin:32px auto}article{background:white;border-radius:16px;margin:20px 0;padding:20px}main{display:grid;grid-template-columns:1fr 1fr;gap:1em}img,input{width:100%}a{color:#007060}</style>
<h1>Charger, mugs and tubes</h1><p>Frozen π0.5 vs the seed 44 residual controller. Matched simulation layouts and inference seeds.
Slide through overhead snapshots every 100 ticks. Tracking measures the difference between each policy’s applied arm commands and measured joint positions after the tick. Jerk uses third differences at 30 Hz. Lower values may indicate less movement.</p>
<p>Lift and carry are inferred from gripper closure, proximity and co-motion. Hold is the longest continuous interval above 3 cm in a qualifying lift. Carry measures horizontal excursion. A possible drop requires separation and a return to table height without an opening cue. Only RoboDojo determines completion.</p>
<a href="metrics.csv">Measured results</a> · <a href="events.json">Object movement spans</a>"""
for task in ['plug_in_charger','hang_mugs','insert_tubes']:
 for layout in (0,1):
    paths=[]
    page+=f'<article><h2>{task.replace("_"," ")} · {layout}</h2><main>'
    for mode in ('base','v1'):
        stem=f'{task}_{mode}_{layout}'
        file=out/(stem+'.jsonl.gz')
        if not file.exists(): continue
        with gzip.open(file,'rt') as f: rows=list(map(json.loads,f))
        s,e=score(rows)
        events[stem]=e
        first=rows[0]
        assert first['mode']==mode and first['task']==task and first['layout']==layout
        if mode=='base': ref=first
        else:
            for k in ('instruction','weight_support','execute','max_steps','domain'): assert first[k]==ref[k]
        reset=max(np.linalg.norm(np.subtract(p[:3],ref['objects'][k][:3])) for k,p in first['objects'].items())
        for t,r in enumerate(rows[1::25]): assert r['replan']['seed']==layout*100000+t*25
        q=np.array([r['state'] for r in rows])
        a=np.array([r['applied_action'] for r in rows[1:]])
        base=np.array([r['base'] for r in rows[1:]])
        if mode=='base': np.testing.assert_allclose(a,base,atol=1e-6)
        assert all(np.isfinite(v).all() for v in (a,base,q))
        lifts=[v for v in e if v['lift']]
        hold=0
        drops=0
        for v in lifts:
            k=v['label']
            high=[r['objects'][k][2]-first['objects'][k][2]>.03 for r in rows[v['start']:v['end']+1]]
            hold=max(hold,max((len(list(g)) for h,g in groupby(high) if h),default=0))
            if v.get('returned') and not v.get('opening') and v['end']+31<len(rows): drops+=1
        height=max([v['peak_cm'] for v in lifts],default=0)
        travel=max([v['travel_cm'] for v in lifts],default=0)
        err=np.abs(a-q[1:])
        jerk=np.diff(q[:,JOINT],n=3,axis=0)*30**3
        m=dict(task=task,layout=layout,mode=mode,steps=s['steps'],success=s['success'],reason=s['outcome'],
            reset_mm=reset*1000,tracking_rad=err[:,JOINT].mean(),grip_tracking=err[:,GRIP].mean(),
            speed=np.abs(np.diff(q[:,JOINT],axis=0)).mean()*30,jerk=np.sqrt(np.mean(jerk**2)),
            correction_rad=np.abs(a-base)[:,JOINT].mean(),grip_delta=np.abs(a-base)[:,GRIP].mean(),
            lift=bool(lifts),lift_cm=height,hold_s=hold/30,carry_cm=travel,transport=bool(s['transport']),
            drop_cues=drops,insert_ticks=sum(bool(r['events'].get('inserted')) for r in rows))
        metrics.append(m)
        paths.append([p.name for p in sorted(out.glob(stem+'_*.jpg'))])
        page+=f"""<div><b>{mode.upper()} · {s['outcome']}</b><img src="{paths[-1][0]}">
        Lift {height:.1f} cm · Hold {hold/30:.2f} s · Carry {travel:.1f} cm<br>
        Tracking {m['tracking_rad']:.4f} rad · Jerk {m['jerk']:.1f} rad/s³</div>"""
    if paths:
        page+=f"""</main><input type=range min=0 value=0 max={max(map(len,paths))-1} oninput='let a={json.dumps(paths)};this.parentNode.querySelectorAll("img").forEach((im,j)=>im.src=a[j][Math.min(+this.value,a[j].length-1)])'></article>"""
csvsave(out/'metrics.csv',metrics)
(out/'events.json').write_text(json.dumps(events,default=lambda x:x.item(),indent=2))
(out/'index.html').write_text(page,encoding='utf8')
import pandas as pd
d=pd.DataFrame(metrics)
print(d[['task','layout','mode','steps','reason','lift_cm','hold_s','carry_cm','drop_cues','insert_ticks']].round(2).to_string(index=False))
print(d.groupby('mode').mean(numeric_only=True).round(5).T)
print('max reset mm',d.reset_mm.max())

