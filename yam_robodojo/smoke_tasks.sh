#!/usr/bin/env bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/sim/RoboDojo"
export PYTHONPATH="$HOME/sim/deps" PYTHONUNBUFFERED=1
PY=$HOME/pi05-isaac/.venv/bin/python
for task in "$@"; do
  echo "Starting $task"
  code=0
  timeout -k 10s 210s "$PY" "$D/run_tasks.py" --task_name "$task" --policy hold --layouts 2 --max_steps 5 --headless --enable_cameras --out "$D/results" > "$D/$task.log" 2>&1 || code=$?
  echo "$task $code" >> "$D/status.txt"
  tail -c 450 "$D/$task.log"
done
