#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
mkdir -p report
finish() {
  code=$?
  if [ -n "${monitor:-}" ]; then kill "$monitor" 2>/dev/null || true; fi
  if [ -n "${server:-}" ]; then kill "$server" 2>/dev/null || true; fi
  cd "$D"
  echo "$code" > report/exitcode
  tail -c 1500 verify.log > report/server.txt || true
  cp verified.json report/ 2>/dev/null || true
  touch finished
}
trap finish EXIT
test "$(df --output=avail -k . | tail -1)" -gt 280000
export PRACTICE_WORKERS=2 PRACTICE_EPISODES=1 PRACTICE_STEPS=400 PRACTICE_TASKS="plug_in_charger insert_tubes"
( . ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1; exec ~/base/openpi/.venv/bin/python "$D/baseline_server.py" ) > verify.log 2>&1 &
server=$!
for i in {1..60}; do
  grep -q ^READY verify.log && break
  kill -0 "$server"
  sleep 5
done
grep -q ^READY verify.log
cd ~/sim/RoboDojo
export PYTHONPATH=$HOME/sim/deps OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1

for n in 1 2; do
  dir="$D/w$n"
  mkdir -p "$dir/report"
  cp "$D"/*.py "$dir/"
  echo "start $n $(date +%s)" >> "$D/report/timing"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 1 > "$D/report/gpu$n.csv" &
  monitor=$!
  PRACTICE_WORKERS=$n ~/pi05-isaac/.venv/bin/python "$dir/practice_parallel.py"
  kill "$monitor" || true
  monitor=
  echo "end $n $(date +%s)" >> "$D/report/timing"
done

