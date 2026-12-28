#!/bin/bash
set -u
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
test ! -e batch.started || exit 0
touch batch.started
trap 'cd "$D"; tar czf eval.tar.gz verified.json offline.json status results/*/*/*.jsonl; touch batch.finished' EXIT
touch status
tar czf pilot.tar.gz verified.json offline.json results/*/*/*.jsonl
( . ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1; exec ~/base/openpi/.venv/bin/python "$D/baseline_server.py" ) > verify2.log 2>&1 &
server=$!
for i in {1..55}; do
 grep -q ^READY verify2.log && break
 kill -0 "$server" || exit 1
 sleep 5
done
grep -q ^READY verify2.log || exit 1
export OMNI_KIT_ACCEPT_EULA=YES
for task in plug_in_charger insert_tubes classify_objects press_by_number pack_objects_into_box play_stacking_toy cover_blocks classify_objects_by_language; do
  kill -0 "$server" || break
  test "$(df --output=avail -k . | tail -1)" -gt 300000 || break
  bash baseline.sh "$task"
done
