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
  touch finished
}
trap finish EXIT
test "$(df --output=avail -k . | tail -1)" -gt 280000
if test -d Assets; then cp -rn Assets/. ~/sim/RoboDojo/Assets/; fi
if test -d layouts; then cp -n layouts/*.json ~/sim/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/; fi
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
~/pi05-isaac/.venv/bin/python "$D/practice_parallel.py"
