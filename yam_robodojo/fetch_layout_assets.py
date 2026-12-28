"""Install missing X5 layouts 0 and 1 and only their referenced assets. Run from RoboDojo."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote

manifest = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    size, name = line.split(maxsplit=1)
    manifest[name] = int(size)
base = "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/main/"
layouts = [f"Assets/Eval_Layout/RoboDojo/arx_x5/0/{task}_{i}.json"
           for task in sys.argv[2:] for i in (0, 1)]


def fetch(name):
    path = Path(name)
    if path.is_file():
        return
    assert name in manifest and path.resolve().is_relative_to(Path.cwd().resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "150",
                    base + quote(name), "-o", str(tmp)], check=True)
    if tmp.stat().st_size != manifest[name]:
        raise ValueError(f"Manifest mismatch for {name}")
    tmp.replace(path)


with ThreadPoolExecutor(6) as pool:
    list(pool.map(fetch, layouts))
    paths = set()
    for layout in layouts:
        scene = json.loads(Path(layout).read_text())
        print(layout, list(scene), flush=True)
        for kind, groups in scene.items():
            if not isinstance(groups, dict):
                continue
            for group in groups.values():
                if not isinstance(group, list):
                    continue
                for obj in group:
                    if not isinstance(obj, dict) or "category_idx" not in obj:
                        continue
                    prefix = f"Assets/Object/RoboDojo/{kind}/{obj['category']}/{obj['category_idx']:05d}/"
                    matches = [k for k in manifest if k.startswith(prefix) and "/Annotation/" not in k]
                    if not matches:
                        print("Check asset", prefix)
                    paths.update(matches)
    missing = sorted(p for p in paths if not Path(p).exists())
    size = sum(manifest[p] for p in missing)
    print(len(missing), "missing files,", size, "bytes", flush=True)
    if size + 2 * 1024**3 > shutil.disk_usage(".").free:
        raise SystemExit("Insufficient disk space")
    list(pool.map(fetch, missing))
    print("Assets ready")

