"""Render synchronized Task 35 footage from a JSONL log and matching ZIP."""
import json
from io import BytesIO
from pathlib import Path
import subprocess
import sys

from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

base = Path(sys.argv[1])
rows = [json.loads(line) for line in base.read_text().splitlines()]
assert [r["step"] for r in rows] == list(range(len(rows)))
assert rows[-1]["terminated"] or rows[-1]["truncated"]
assert np.allclose(np.cumsum([r.get("reward", 0) for r in rows]), [r.get("episode_return", 0) for r in rows])
fonts = {}
def font(size, bold=False):
    if (size, bold) not in fonts:
        face = "arialbd.ttf" if bold else "arial.ttf"
        try:
            fonts[size,bold] = ImageFont.truetype(face,size)
        except OSError:
            fonts[size,bold] = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",size)
    return fonts[size,bold]

mint, muted, white, amber = "#59ebbd", "#a2b8c9", "#f4f8fa", "#ffc06b"
scale = max(40, max(r["row_error_m"] for r in rows)*1050)
def draw_frame(row, jpeg):
    frame = Image.new("RGB",(1440,900),"#0c1620")
    d = ImageDraw.Draw(frame)
    def label(x,y,s,size=18,color=white,bold=False):
        d.text((x,y),str(s),font=font(size,bold),fill=color)
    label(28,19,"35    /    Block alignment",32,white,True)
    label(491,30,"DUAL YAM     /     ISAAC SIM",16,muted,True)
    label(978,23,"Fine-tuned π0.5" if rows[0]["policy"]=="pi05_finetuned" else rows[0]["policy"],24,mint,True)
    label(1260,29,"LAYOUT  %02d"%row["layout"],16,muted,True)
    src = Image.open(BytesIO(jpeg))
    for i,(x,y,w,h,name) in enumerate([(28,78,912,513,"Overhead"),(28,605,448,252,"Left wrist"),(492,605,448,252,"Right wrist")]):
        frame.paste(src.crop((0,360*i,640,360*(i+1))).resize((w,h)),(x,y))
        d.rounded_rectangle((x+10,y+10,x+139,y+41),6,"#0c1620")
        label(x+20,y+15,name,17,white,True)
    d.rounded_rectangle((962,78,1412,857),16,"#162634")
    step = row["step"]
    cap = rows[0]["max_steps"]
    reason = row.get("reason","reset")
    label(986,100,"EPISODE",16,muted,True)
    label(986,127,f"{step:,} / {cap:,}",30,white,True)
    label(1220,130,reason.upper().replace("_"," "),18,amber if reason not in ("success","running") else mint,True)
    d.rounded_rectangle((986,179,1388,186),3,"#344755")
    if step:
        d.rectangle((986,179,986+402*step/cap,186),fill=mint)
    for i,(title,key) in enumerate([("STEP REWARD","reward"),("TOTAL RETURN","episode_return")]):
        x = 986+i*210
        label(x,217,title,16,muted,True)
        label(x,246,f"{row.get(key,0):+.4f}",32,mint if row.get(key,0)>=0 else amber,True)
    label(986,314,"ROW ERROR",16,muted,True)
    label(986,340,f"{1000*row['row_error_m']:.2f} mm",32,white,True)
    series = rows[max(0,step-149):step+1]

    y = lambda mm: 476-86*mm/scale
    d.line((986,y(8),1388,y(8)),fill=amber,width=2)
    label(1248,480,"8 mm threshold",15,amber)
    points = [(1388-(len(series)-1-i)*2.68,y(1000*r["row_error_m"])) for i,r in enumerate(series)]
    if len(points)>1:
        d.line(points,fill=mint,width=3)
    label(986,480,"Last 5 seconds",15,muted)
    label(986,530,"TOOL CONTACT HISTORY",16,muted,True)
    for i,hit in enumerate(row["contacts"]):
        x = 986+i*138
        d.rounded_rectangle((x,563,x+122,606),7,"#19584d" if hit else "#293e4e")
        label(x+11,574,f"Cube {i}   "+("Y" if hit else "—"),17,mint if hit else muted,True)
    flags = [("All cubes pushed", all(row["pushed"])), ("Row and angle aligned",row["blocks_lined_up"]),
             ("Arms back home", row["arms_at_start"]), ("Forbidden lift",any(row["lifted"])),("Task solved",row["success"])]
    for i,(name,val) in enumerate(flags):
        label(986,634+40*i,name,19)
        label(1342,634+40*i,"YES" if val else "NO",17,(amber if i==3 else mint) if val else muted,True)
    label(28,869,rows[0]["instruction"],16,muted)
    label(1225,869,f"Sim time   {step/30:05.2f} s",16,muted)
    if row.get("clipped"):
        d.rounded_rectangle((746,89,927,122),7,"#302c2a")
        label(759,96,"Target clipped",17,amber,True)
    if any(row["lifted"]):
        cube = row["lifted"].index(True)
        d.rounded_rectangle((50,520,915,573),9,"#311e24")
        label(69,531,f"Episode ended    /    Cube {cube} exceeded the 7 mm lift threshold",23,"#ffba9d",True)
    return frame

with ZipFile(base.with_suffix(".zip")) as frames:
    assert len(frames.namelist()) == len(rows)
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
           "-s","1440x900","-r","30","-i","-","-c:v","libx264","-preset","veryfast","-crf","17",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(base.with_suffix(".mp4"))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for i,row in enumerate(rows):
            im = draw_frame(row,frames.read(f"{i:06d}.jpg"))
            encoder.stdin.write(im.tobytes())
            if i == len(rows)-1:
                im.save(base.with_suffix(".png"))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Encoding failed")
print(len(rows), rows[-1]["reason"], rows[-1]["episode_return"])

