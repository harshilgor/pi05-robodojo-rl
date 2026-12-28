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
  for name in verify train; do tail -c 2400 "$name.log" > "report/$name.txt" 2>/dev/null || true; done
  cp verified.json report/ 2>/dev/null || true
  tar czf check.tar.gz report
}
trap finish EXIT
test "$(df --output=avail -k . | tail -1)" -gt 350000
layouts=$HOME/sim/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0
for i in {0..20}; do
  name=plug_in_charger_$i.json
  if [ ! -e "$layouts/$name" ]; then cp "$D/$name" "$layouts/$name"; fi
  test -s "$layouts/$name"
done
( . ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1; exec ~/base/openpi/.venv/bin/python "$D/baseline_server.py" ) > verify.log 2>&1 &
server=$!
for i in {1..60}; do
  grep -q ^READY verify.log && break
  kill -0 "$server"
  sleep 5
done
grep -q ^READY verify.log
cd ~/sim/RoboDojo
export PYTHONPATH=$HOME/sim/deps OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 TD3_SMOKE=1
if [ "${TD3_REUSE:-0}" != 1 ]; then
  TD3_PAIRS=0 timeout -k 15s 215s ~/pi05-isaac/.venv/bin/python "$D/train_td3.py" --headless --enable_cameras --task_name plug_in_charger --policy pi05_finetuned --execute 25 --layouts 21 --max_steps 128 --out "$D/report" >> "$D/train.log" 2>&1
fi
export TD3_RESUME=1
for mode in base eval; do
  export TD3_COMPARE=$mode
  timeout -k 15s 215s ~/pi05-isaac/.venv/bin/python "$D/train_td3.py" --headless --enable_cameras --task_name plug_in_charger --policy pi05_finetuned --execute 25 --layouts 21 --max_steps 128 --out "$D/report" >> "$D/train.log" 2>&1
done

