#!/usr/bin/env bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/sim/RoboDojo"
export PYTHONPATH="$HOME/sim/deps" PYTHONUNBUFFERED=1 YAM_SKILLS=1 YAM_SPLIT=validation YAM_DOMAIN=baseline YAM_SEED=42
PY=$HOME/pi05-isaac/.venv/bin/python
for task in "$@"; do
  test -f "$D/verified.json"
  echo "Starting $task $(date -u)" | tee -a "$D/status"
  code=0
  timeout -k 10s 1050s "$PY" "$D/run_tasks.py" --task_name "$task" --policy pi05_finetuned --execute 25 --layouts "${LAYOUTS:-2}" --max_steps "${STEPS:-900}" --headless --enable_cameras --out "$D/results" > "$D/$task.log" 2>&1 || code=$?
  echo "$task $code $(date -u)" | tee -a "$D/status"
  tail -c 400 "$D/$task.log"
  if [ "$code" != 0 ]; then exit "$code"; fi
done
