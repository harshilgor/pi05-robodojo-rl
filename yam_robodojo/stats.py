from pathlib import Path
from datetime import datetime
import json
import csv
import statistics
root=Path(__file__).resolve().parent
def read_metrics():
    rows=[]
    for row in csv.reader((root/'gpu.csv').read_text().splitlines()):
        try:
            timestamp,usage,memory,power=row
            rows.append((timestamp,float(usage),float(memory),float(power)))
        except ValueError:pass
    status=root/'runs/status.json'
    recent=rows[-30:]
    if recent:
        print(json.dumps(dict(time=recent[-1][0],samples=len(recent),
            mean_gpu=round(statistics.mean(r[1] for r in recent),1),
            peak_gpu=max(r[1] for r in recent),peak_vram_mib=max(r[2] for r in recent),
            mean_watts=round(statistics.mean(r[3] for r in recent),1),
            saved=len(list(root.glob('runs/gen*/branch*.json.gz'))),
            skipped=len(list(root.glob('runs/gen*/branch*.skip'))),
            latest=json.loads(status.read_text()) if status.exists() else None),indent=2))
if __name__=='__main__':read_metrics()

