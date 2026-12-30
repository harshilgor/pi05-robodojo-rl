"""Build a self-contained offline validation report. Never opens test tensors."""
from mrbc_data import ROOT, DATA
from pathlib import Path
import pandas as pd
import numpy as np
import json
import sys

OUT=ROOT/'results/mrbc_final'
names={'base':'Frozen π0.5','mean':'Mean correction','ridge':'Linear ridge','v1':'State MLP','v2':'Visual MLP','v3':'Temporal transformer'}
tasks=['Packing','Mugs','Cover and recall','Button counting','Charger','Tubes','Free sorting','Stacking','Alignment','Assigned sorting']
seeds=[42,43,44]
def load(file):
    return pd.concat([pd.read_csv(OUT/f'seed{s}/{file}.csv').assign(seed=s) for s in seeds],ignore_index=True)

scores=load('scores')
ref=scores.query('model=="base"').set_index(['task','seed'])
for metric in ['joint','grip']:
    scores[metric+'_gain']=100*(1-scores[metric].values/ref.loc[list(zip(scores.task,scores.seed)),metric].values)
scores['gain']=(scores.joint_gain+scores.grip_gain)/2
scores['task_name']=scores.task.map(dict(enumerate(tasks)))
scores.to_csv(OUT/'all_scores.csv',index=False)
cols=['joint','grip','rmse','saturation','joint_step','third_difference','grip_side_error','gain']
macro=scores.groupby(['model','seed'])[cols].mean().reset_index()
macro.to_csv(OUT/'by_seed.csv',index=False)
avg=macro.groupby('model')[cols].mean().loc[list(names)]
for key in ['joint','grip']:
    avg[key+'_pct']=100*(1-avg[key]/avg.loc['base',key])
avg.to_csv(OUT/'summary.csv')
print(avg.to_string())
curves=load('curves')
h=load('horizon')
details=[]
for kind in ['v1','v2','v3']:
    for s in seeds:
        row=json.loads((OUT/f'seed{s}/{kind}.json').read_text())
        details.append(dict(model=kind,seed=s,**row))
meta=pd.DataFrame(details)
meta.to_csv(OUT/'models.csv',index=False)
bytask=scores.groupby(['task_name','model'])[['joint_gain','grip_gain','gain']].mean()
bytask.to_csv(OUT/'by_task.csv')
gpu=pd.read_csv(OUT/'cache/gpu.csv',names=['util','mem','power'])
gpu=gpu[gpu.mem>9000]
print('GPU samples, mean utilization, mean power',len(gpu),gpu.util.mean(),gpu.power.mean())
winner=avg.loc[['v1','v2','v3'],'gain'].idxmax()
def pct(a):
    return f'<span class="{"up" if a>=0 else "down"}">{a:+.2f}%</span>'
def chart(values,color):
    peak=max(1.01,max(values))
    low=min(.99,min(values))
    y=lambda v:95-(v-low)/(peak-low)*88
    pts=' '.join(f'{i*460/max(1,len(values)-1):.2f},{y(v):.2f}' for i,v in enumerate(values))
    return f'<svg viewBox="-2 -2 466 108"><path d="M0 {y(1)}H460" stroke="#788" stroke-dasharray="5 4"/><polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/></svg>'

html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>RoboDojo · Offline residual learning</title>
<style>body{background:#f3f6f8;font:16px/1.55 system-ui;color:#193348;margin:32px auto;padding:0 16px;max-width:1160px}h1{font-size:36px;letter-spacing:-1px;line-height:1.12}h2{margin:26px 0 8px}article,section{padding:20px;background:white;border-radius:14px;margin:12px 0;overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:right;border-bottom:1px solid #d8e1e6}td:first-child,th:first-child{text-align:left}.up,a{color:#007462}.down{color:#b33f19}small{color:#476474}main{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}svg{width:100%}summary{cursor:pointer}select{font:inherit;padding:5px}b{font-weight:650}</style>
<small>RO B O D O J O &nbsp; / &nbsp; π0.5 · 11,000 updates &nbsp; / &nbsp; PHASES 1–2</small>
<h1>Do learned corrections help?</h1>
<p>500 episodes · 400 training · 50 validation · 50 reserved. Each example uses the current scene and previous command to predict 25 actions. Validation determined early stopping. This report measures imitation error, not robot task completion.</p>"""
html+=f"""<section><b>{names[winner]}</b> ranked highest among the three neural models. Relative to the frozen policy its joint error improved by {pct(avg.loc[winner,'joint_pct'])} and gripper error by {pct(avg.loc[winner,'grip_pct'])}. Positive values indicate less error. All results average tasks equally across three training seeds.</section>
<h2>Model comparison</h2><section><table><tr><th>Policy</th><th>Joint MAE (rad)</th><th>Joint gain</th><th>Grip MAE</th><th>Grip gain</th><th>Saturated</th><th>Selection gain</th></tr>"""
for k,r in avg.iterrows():
    html+=f'<tr><td>{names[k]}</td><td>{r.joint:.5f}</td><td>{pct(r.joint_pct)}</td><td>{r.grip:.5f}</td><td>{pct(r.grip_pct)}</td><td>{r.saturation:.2%}</td><td>{pct(r.gain)}</td></tr>'
html+='</table><p>Selection gain averages relative improvements separately for joints and grippers within each task. Saturation counts proposed corrections at or above 99.9% of the allowed magnitude.</p></section><h2>Task breakdown</h2><select id="model">'
for k in ['v1','v2','v3','mean','ridge']:
    html+=f'<option value="{k}" {"selected" if k==winner else ""}>{names[k]}</option>'
html+='</select>'
for k in ['v1','v2','v3','mean','ridge']:
    html+=f'<section data-model="{k}" '+('' if k==winner else 'hidden')+'><table><tr><th>Task</th><th>Joint gain</th><th>Gripper gain</th><th>Combined gain</th></tr>'
    for task in tasks:
        r=bytask.loc[(task,k)]
        html+=f'<tr><td>{task}</td><td>{pct(r.joint_gain)}</td><td>{pct(r.grip_gain)}</td><td>{pct(r.gain)}</td></tr>'
    html+='</table></section>'
html+='''<script>document.getElementById("model").onchange=function(){document.querySelectorAll("[data-model]").forEach(el=>el.hidden=el.dataset.model!==this.value)}</script>
<h2>Validation error by epoch</h2><p>Seed 42. Lower is better. The dashed line is frozen π0.5. Vertical scales vary by model.</p><main>'''
for kind in ['v1','v2','v3']:
    v=curves[(curves.kind==kind)&(curves.seed==42)].validation_ratio.tolist()
    m=meta[meta.model==kind]
    html+=f'<article><b>{names[kind]}</b>{chart(v,"#116c79")}Best epoch {np.argmin(v)+1} of {len(v)}<br>{m.parameters.iloc[0]:,} parameters · {m.mean_forward_ms.mean():.2f} ms per forward pass</article>'
html+='</main><h2>Prediction horizon</h2><section><table><tr><th>Actions</th><th>Base joint</th><th>Corrected joint</th><th>Base grip</th><th>Corrected grip</th></tr>'
for i in range(0,25,5):
    sub=h[h.offset.between(i,i+4)].groupby('model')[['joint','grip']].mean()
    b=sub.loc['frozen']
    c=sub.loc[winner+'_validation']
    html+=f'<tr><td>{i+1}–{i+5}</td><td>{b.joint:.5f}</td><td>{c.joint:.5f}</td><td>{b.grip:.5f}</td><td>{c.grip:.5f}</td></tr>'
html+='</table><p>Corrected values use the highest-ranked neural model. These are means across valid windows at each offset.</p></section>'
html+=f'<p>Cloud utilization averaged {gpu.util.mean():.1f}% while GPU memory use exceeded 9 GB. Forward times exclude frozen inference and preprocessing.</p>'
html+='<p><a href="all_scores.csv">All scores</a> · <a href="models.csv">Checkpoints and timings</a> · <a href="by_seed.csv">Per-seed metrics</a> · <a href="../../data/residual_learning/baseline.csv">Baseline diagnostics</a></p></html>'
(OUT/'index.html').write_text(html.replace('RO B O D O J O','ROBODOJO'),encoding='utf8')

