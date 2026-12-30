"""Validate the two-layout smoke run and generate a portable HTML gallery."""
import base64
import json
from pathlib import Path
import sys
from io import BytesIO

import numpy as np
from PIL import Image

NAMES = {"03": "Directional packing", "05": "Hang mugs", "13": "Cover and recall",
         "17": "Count and confirm", "20": "Plug in charger", "21": "Insert tubes",
         "28": "Sort by category", "34": "Stack matching pieces", "39": "Sort by instruction"}


def build(root):
    scenes = {}
    for path in sorted(root.glob("*/*/*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        initial = rows[0]
        family = initial["family"]
        layout = str(initial["layout"])
        assert initial["policy"] == "hold" and initial["checks"] > 0
        assert initial["task"] == path.parents[1].name
        assert [r["step"] for r in rows] == list(range(6))
        assert all(not r["success"] and not r["reward_enabled"] and
                   len(r["state"]) == 14 and np.isfinite(r["state"]).all() for r in rows)
        assert all(r["reason"] == "running" for r in rows[1:-1])
        assert rows[-1]["reason"] == "timeout" and rows[-1]["truncated"] and not rows[-1]["terminated"]
        images = []
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            img = Image.open(path.parent / layout / (camera + "_00000.png")).convert("RGB")
            assert img.size == (640, 360) and np.asarray(img).std() > 1
            buf = BytesIO()
            img.save(buf, "JPEG", quality=91)
            images.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
        scenes.setdefault(family, {})[layout] = dict(title=NAMES[family], task=initial["task"],
            prompt=initial["instruction"], images=images, labels=initial["labels"])
        print(family, layout, initial["task"], "OK")
    assert set(scenes) == set(NAMES) and all(set(v) == {"0","1"} for v in scenes.values())
    html = PAGE.replace("DATA_HERE", json.dumps(scenes).replace("<",r"\u003c"))
    (root / "gallery.html").write_text(html, encoding="utf-8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dual YAM • Scene gallery</title>
<style>
*{box-sizing:border-box}body{background:#0c1620;color:#edf4f6;font:16px/1.5 system-ui;margin:0 auto;padding:4vw;max-width:1500px}
small,span{color:#62e3c2;letter-spacing:.09em;font-weight:650}h1{font-size:clamp(30px,4vw,56px);letter-spacing:-.045em;margin:8px 0}p{color:#b7cbd6;margin:0}
nav{display:flex;flex-wrap:wrap;gap:12px;margin:28px 0}select,button{font:inherit;color:inherit;background:#1e3343;border:1px solid #405565;padding:9px 14px;border-radius:8px;cursor:pointer}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:20px}
article,dialog{border-radius:15px;background:#162634;overflow:hidden;border:1px solid #293d4e}
article button{display:block;width:100%;padding:0;border:0;border-radius:0}article:hover{border-color:#62e3c2}img{display:block;width:100%}
section{padding:18px}h2{margin:0 0 8px;font-size:20px}span{margin-right:10px}dialog{color:white;width:min(1040px,94vw);padding:0;overflow:auto}dialog::backdrop{background:#000b}dialog button{float:right}
</style>
<small>ISAAC SIM &nbsp; / &nbsp; DUAL YAM</small>
<h1>Nine new task environments</h1>
<p>18 stationary checks · 5 actions each · Images at reset. Choose a view, then select an image to enlarge it.</p>
<nav><select aria-label="Layout" id="layout"><option value="0">Layout 0</option><option value="1">Layout 1</option></select>
<select id="camera" aria-label="Camera"><option value="0">Overhead</option><option value="1">Left wrist</option><option value="2">Right wrist</option></select></nav>
<main></main><dialog><img alt="Enlarged scene"><section><button>Close</button><h2></h2><p></p></section></dialog>
<script>
const data=DATA_HERE;
const q=s=>document.querySelector(s),dialog=q('dialog');
function render(){
 q('main').replaceChildren();
 for(const id of Object.keys(data).sort()){
 const item=data[id][q('#layout').value],card=document.createElement('article');
 card.innerHTML='<button><img></button><section><h2><span></span></h2><p></p></section>';
 const img=card.querySelector('img');img.src=item.images[q('#camera').value];img.alt=item.title;
 card.querySelector('span').textContent=id;card.querySelector('h2').append(item.title);
 card.querySelector('p').textContent=item.prompt;
 card.querySelector('button').onclick=()=>{q('dialog img').src=img.src;q('dialog h2').textContent=item.title;q('dialog p').textContent=item.prompt;dialog.showModal()};
 q('main').append(card);
 }}
q('dialog button').onclick=()=>dialog.close();
document.querySelectorAll('select').forEach(e=>e.onchange=render);render();
</script></html>"""

if __name__ == "__main__":
    build(Path(sys.argv[1]))

