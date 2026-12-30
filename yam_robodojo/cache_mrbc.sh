#!/bin/bash
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
mkdir -p cache
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 5 > cache/gpu.csv &
mon=$!
(. ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1; exec ~/base/openpi/.venv/bin/python "$D/cache_mrbc.py") > log 2>&1
echo $? > exitcode
kill "$mon" || true
tail -c 2200 log > cache/status.txt
tar cf result.tar cache exitcode log && touch finished
