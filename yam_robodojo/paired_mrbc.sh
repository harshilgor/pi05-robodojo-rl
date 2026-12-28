#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
mkdir -p report
finish() {
  code=$?
  if [ -n "${server:-}" ]; then kill "$server" 2>/dev/null || true; fi
  cd "$D"
  echo "$code" > report/exitcode
  tail -c 1500 verify.log > report/server.txt || true
  cp verified.json report/ 2>/dev/null || true
  tar cf pairs.tar report && touch finished
}
trap finish EXIT
test "$(df --output=avail -k . | tail -1)" -gt 280000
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
for task in plug_in_charger hang_mugs insert_tubes; do
  for mode in base v1; do
    export ARM_MODE=$mode
    for attempt in 1 2; do
      echo "$task $mode $attempt" >> "$D/report/status"
      if ~/pi05-isaac/.venv/bin/python "$D/paired_mrbc.py" --headless --enable_cameras --task_name "$task" --policy pi05_finetuned --execute 25 --layouts 2 --out "$D/report" > "$D/current.log" 2>&1; then break; fi
      tail -c 2000 "$D/current.log" >> "$D/report/errors.txt"
      if ! grep -q UnStableError "$D/current.log"; then exit 1; fi
    done
  done
done
test "$(ls "$D"/report/*.jsonl.gz | wc -l)" -eq 12
