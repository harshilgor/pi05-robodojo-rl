#!/usr/bin/env bash
# Run in an isolated workspace with scripts/, configs/, src/, rl_training/.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OUT=${OUT:-results/baseline/pi05_base/$(date -u +%Y%m%dT%H%M%SZ)-$$}
export PYTHONPATH=. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/logs" "$OUT/plots"
exec > >(tee -a "$OUT/logs/commands.log") 2>&1
set -x
rev=215abfb217dbac7d5f1273282331b9b1866c0479
if ! test -d openpi; then
  git clone --no-checkout https://github.com/Physical-Intelligence/openpi
  git -C openpi checkout "$rev"
fi
test "$(git -C openpi rev-parse HEAD)" = "$rev"
(cd openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11 &&
 cp -r --remove-destination src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/)
py=openpi/.venv/bin/python
test -f manifest2.json || curl -fsSL 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/pi05_base/&fields=items(name,size,crc32c,generation)' -o manifest2.json
python3 - <<'PY'
import json,subprocess,pathlib
for x in json.load(open('manifest2.json'))['items']:
    p=pathlib.Path(x["name"])
    if not p.exists() or p.stat().st_size!=int(x["size"]):
        subprocess.run(["curl","--retry","4","-fsSL","--create-dirs","-o",str(p),
            f"https://storage.googleapis.com/openpi-assets/{p}?generation={x['generation']}"],check=True)
PY
for p in meta/info.json meta/episodes/chunk-000/file-000.parquet data/chunk-000/file-00{0,1}.parquet; do
  test -s data/$p || curl -fsSL --retry 4 --create-dirs -o data/$p https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500/resolve/648c6ea4ef64a3434be402fd9b149199053c3270/$p
done
$py scripts/yam_hold.py
weights=checkpoints/pretrained/pi05/model.safetensors
if ! test -s "$weights" || ! test -f sha; then
  $py scripts/convert_base.py
  sha256sum "$weights" > sha
fi
sha256sum -c sha
$py scripts/native_probe.py
$py scripts/native_report.py
