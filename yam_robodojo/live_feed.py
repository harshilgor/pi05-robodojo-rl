"""Runs on the VM at lowest priority, only while a dashboard is connected. Sends what changed every 10 s. Standard library only."""
import base64, json, os, sys, time
from pathlib import Path

root, offsets, seen = Path(sys.argv[1]).expanduser(), {}, {}


def tail(path, size=300):
    try:
        with path.open('rb') as f:
            f.seek(max(0, path.stat().st_size-size))
            return f.read().decode(errors='replace').splitlines()
    except OSError:
        return []


while True:
    new, cams = {}, {}
    for p in sorted(root.glob('*/stream*.jsonl')):
        with p.open('rb') as f:
            f.seek(offsets.get(p, 0))
            data = f.read(4_000_000)
        data = data[:data.rfind(b'\n')+1]           # whole lines only
        if data:
            offsets[p] = offsets.get(p, 0)+len(data)
            new[f'{p.parent.name}/{p.stem[6:]}'] = data.decode()
    for p in root.glob('*/cam*.jpg'):
        stamp = p.stat().st_mtime
        if seen.get(p) != stamp:
            seen[p] = stamp
            cams[f'{p.parent.name}/{p.stem[3:]}'] = base64.b64encode(p.read_bytes()).decode()
    gpu = [x.split(',')[1:] for x in tail(root/'gpu.csv', 1200)[1:] if x.count(',') == 2]
    try:
        off = int(Path('/run/systemd/shutdown/scheduled').read_text().split('USEC=')[1].split()[0])/1e6
    except (OSError, IndexError, ValueError):
        off = None
    try:
        fit = json.loads(max(root.glob('fit*/progress.json'), key=lambda p: p.stat().st_mtime).read_text())
    except (OSError, ValueError):
        fit = []
    speed = [json.loads(x[5:]) for x in tail(root/'session.log', 6000) if x.startswith('POOL {')]
    stage = [x for x in tail(root/'session.log', 2000) if x.startswith('STAGE')]
    print('FEED'+json.dumps(dict(utc=time.time(), up=float(Path('/proc/uptime').read_text().split()[0]), off=off, load=os.getloadavg()[0],
          gpu=[[float(a) for a in g] for g in gpu], stage=stage[-1] if stage else '', fit=fit, speed=speed, new=new, cams=cams), separators=(',', ':')), flush=True)
    time.sleep(10)
