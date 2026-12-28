"""Offline, slider-driven reward trace. No dependencies outside the experiment."""
import base64,json,sys,gzip
from pathlib import Path
import numpy as np
from reward_climb import score

def render(root):
    report=root/'report'
    train=json.loads((report/'training.json').read_text())
    traces={}
    for path in sorted(report.glob('*.json.gz')):
        raw=json.loads(gzip.decompress(path.read_bytes()))
        prefix=raw['prefix']
        s=score(raw['rows'],prefix)
        name=raw['name']
        obs=raw['rows'][prefix:]
        p0=raw['rows'][0]['objects']['charger']
        def values(r):
            p=np.array(r['objects']['charger'][:3])
            return [float(np.linalg.norm(np.array(r['hands'])-p,axis=1).min()*100),
                float(100*(p[2]-p0[2])),float(100*np.linalg.norm(p[:2]-r['objects']['socket'][:2]))]
        s['physical']=[values(r) for r in obs]
        s['weights']={w['t']:w['weight'] for w in train['windows'] if w['branch']==name}
        s['photos']=[]
        if name.startswith('branch'):
            with np.load(report/(name+'.npz')) as f:
                s['photos']=[base64.b64encode(f[f'{t}_topdown_left'].tobytes()).decode() for t in range(0,s['steps'],25)]
        traces[name]=s
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name=viewport content="width=device-width,initial-scale=1">
<title>Charger reward explorer</title><style>
body{background:#f6f6f1;color:#183435;font:16px/1.5 system-ui;max-width:980px;margin:4% auto;padding:16px}
h1{font-size:clamp(24px,5vw,44px);letter-spacing:-1px;margin:8px 0}select,button{font:inherit;border:1px solid #b1c8c1;background:white;padding:7px;border-radius:6px}
section{border:1px solid #dee2df;background:white;padding:18px;border-radius:12px;margin-top:16px}
input,svg{width:100%;accent-color:#187765}img{width:min(100%,440px);border-radius:7px}#facts{display:flex;gap:20px;flex-wrap:wrap}strong{display:block;font-size:24px}small{color:#536e68}
table{width:100%;text-align:right;border-collapse:collapse}td:first-child,th:first-child{text-align:left}td,th{border-bottom:1px solid #e4eae5;padding:5px}#detail{display:flex;align-items:center;gap:20px;flex-wrap:wrap}#detail div{flex:1}
</style><body><small>π0.5 · CHARGER INSERTION · SIMULATION</small><h1>Which movements earned credit?</h1>
<select id="trial" aria-label="Trial"></select> <button id="prev">Previous chunk</button> <button id="next">Next chunk</button>
<section><div id="facts"></div><p>Accumulated reward <small>· Green shows positive totals, red shows negative totals. The marker follows the slider.</small></p>
<svg viewBox="0 0 900 160" id="chart"></svg><input type="range" min="0" step="25" value="50" aria-label="Action offset" id="slider">
<div id="detail"><img id="photo" alt="Overhead camera at start of chunk"><div id="chunk"></div></div>
<table><thead><tr><th>Reward term</th><th>Chunk credit</th><th>Total to here</th></tr></thead><tbody id="terms"></tbody></table></section>
<p>Branches replay the same 900-action setup. The timeline starts after that setup. Teacher and candidate trials start from fresh validation layouts. Images are available for the training branches only.</p>
<p>More credit goes to sustained advances. Retreats reduce the score. A weight is the relative influence assigned before normalization, not a probability. Native completion is scored separately. Height and horizontal socket distance are measured from object origins.</p>
<script>const traces=DATA;const el=id=>document.getElementById(id),sel=el('trial'),slide=el('slider');
Object.keys(traces).forEach(k=>sel.add(new Option(k,k)));
const sum=a=>a.reduce((x,y)=>x+y,0),fmt=n=>n.toFixed(4),fact=(x,y)=>'<div><small>'+x+'</small><strong>'+y+'</strong></div>';
function draw(){
let d=traces[sel.value];slide.max=d.steps-1;let i=+slide.value,j=Math.min(i+25,d.steps),c=d.chunks[i/25],v=d.physical[i],w=d.weights[i];
let series=[0];for(let r of d.tick_reward)series.push(series.at(-1)+r);
let lo=Math.min(...series,-.01),hi=Math.max(...series,.01),X=k=>900*k/d.steps,Y=k=>148-136*(k-lo)/(hi-lo);
el('chart').innerHTML='<path stroke="#a7b9b6" d="M0 '+Y(0)+'h900"/>'+series.slice(1).map((z,k)=>'<path fill="none" stroke-width="2" stroke="'+(z>=0?'#067963':'#b35437')+'" d="M'+X(k)+' '+Y(series[k])+'L'+X(k+1)+' '+Y(z)+'"/>').join('')+'<path stroke="#163449" d="M'+X(j)+' 0v160"/>';
el('facts').innerHTML=fact('Actions', (i+1)+'–'+j)+fact('Chunk reward',fmt(c.immediate))+fact('Trial total',fmt(d.net))+fact('Native success',d.success?'Yes':'No');
el('photo').hidden=!d.photos.length;if(d.photos.length)el('photo').src='data:image/jpeg;base64,'+d.photos[i/25];
el('chunk').innerHTML='<b>At the start of this chunk</b><p>Hand to charger '+v[0].toFixed(1)+' cm<br>Lift '+v[1].toFixed(1)+' cm<br>Socket distance '+v[2].toFixed(1)+' cm</p>Training weight <b>'+(w?w.toFixed(2):'Excluded')+'</b>';
el('terms').innerHTML=d.terms.map((k,n)=>'<tr><td>'+k+'</td><td>'+fmt(sum(d.components.slice(i,j).map(a=>a[n])))+'</td><td>'+fmt(sum(d.components.slice(0,j).map(a=>a[n])))+'</td></tr>').join('')}
sel.onchange=()=>{slide.value=0;draw()};slide.oninput=draw;el('prev').onclick=()=>{slide.stepDown();draw()};el('next').onclick=()=>{slide.stepUp();draw()};draw()</script></body></html>"""
    (root/'explorer.html').write_text(html.replace('=DATA;', '='+json.dumps(traces,allow_nan=False)+';'),encoding='utf-8')
if __name__=='__main__':render(Path(sys.argv[1]))
