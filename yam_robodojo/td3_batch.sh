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
  tar czf check.tar.gz report && touch finished
}
trap finish EXIT
test "$(df --output=avail -k . | tail -1)" -gt 350000
layouts=$HOME/sim/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0
for i in {0..23}; do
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
export OMNI_KIT_ACCEPT_EULA=YES TD3_OUT="$D/report" TD3_STEPS=10000 TD3_PAIRS=2
bash "$D/td3_pilot.sh" > train.log 2>&1

