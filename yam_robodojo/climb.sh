#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
mkdir -p report
finish(){
 code=$?
 if test -n "${server:-}"; then kill "$server" 2>/dev/null || true; fi
 echo "$code" > "$D/report/exitcode"
 tail -c 5000 "$D/server.log" > "$D/report/server.txt" || true
 touch "$D/finished"
}
trap finish EXIT
test "$(df --output=avail -k . | tail -1)" -gt 200000
( . ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1; exec ~/base/openpi/.venv/bin/python -u "$D/climb_server.py" ) > server.log 2>&1 &
server=$!
for i in {1..90}; do
 grep -q ^READY server.log && break
 kill -0 "$server"
 sleep 5
done
grep -q ^READY server.log
cp verified.json report/
trial(){
 local name=$1
 if test -s "$D/report/$name.json.gz"; then return 0; fi
 for attempt in 1 2; do
   echo "$name $attempt $(date -u)"
   if (cd ~/sim/RoboDojo; export PYTHONPATH=$HOME/sim/deps OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 TRIAL=$name; timeout -k 15s 610s ~/pi05-isaac/.venv/bin/python "$D/climb_rollout.py" --headless --enable_cameras --task_name plug_in_charger --policy pi05_finetuned --execute 25 --layouts 24 --out "$D/report") > "$D/current.log" 2>&1 && test -s "$D/report/$name.json.gz"; then tail -c 180 "$D/current.log"; return 0; fi
   tail -c 1000 "$D/current.log" >> "$D/report/errors.txt"
   if ! grep -Eq 'UnStableError|unstable physical handoff|tmp.usd|ArticulationRootAPI' "$D/current.log"; then return 1; fi
 done
 return 1
}
for name in branch0 branch1 branch2; do trial "$name" || true; done
echo FIT
( . ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1; ~/base/openpi/.venv/bin/python "$D/climb_server.py" fit )
for name in teacher0 candidate0 candidate1 teacher1 teacher2 candidate2 candidate3 teacher3; do trial "$name" || true; done
for name in branch{0..2} teacher{0..3} candidate{0..3}; do test -s "report/$name.json.gz" || exit 1; done

