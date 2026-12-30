"""CPU-only consumer of committed practice episodes on the collector host."""
import json, os, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
from practice_export import export

def consume(root):
    report = root/'report'
    dest = report/'replay'
    dest.mkdir(exist_ok=True)
    for path in report.glob('*/state.json'):
        history = json.loads(path.read_text())['history']
        task = path.parent.name
        if not history or (dest/f"{task}_{len(history)-1}.npz").exists():
            continue
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            (folder/'verified.json').symlink_to(root/'verified.json')
            sub = folder/task
            sub.mkdir()
            (sub/'state.json').write_text(json.dumps(dict(history=history,rejected=[])))
            for s in history:
                for ext in ('npz','json.gz'):
                    name=f"{s['episode']}.{ext}"
                    (sub/name).symlink_to(path.parent/name)
            export(folder)
            for f in sorted((folder/'replay').glob('*.npz')):
                os.replace(f,dest/f.name)

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    while not (root/'finished').exists():
        consume(root)
        time.sleep(30)
    consume(root)

