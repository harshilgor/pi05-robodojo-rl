#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
mkdir -p report
export EXPLORATORY=1 PRACTICE_WORKERS=2 PRACTICE_EPISODES=1 PRACTICE_STEPS=750
export PRACTICE_TASKS="plug_in_charger hang_mugs insert_tubes pack_objects_into_box cover_blocks press_by_number classify_objects play_stacking_toy align_blocks classify_objects_by_language"
timeout -k 15s 3240s bash practice.sh > collect.log 2>&1 || tail -c 400 collect.log
( . ~/smoke/env.sh; cd ~/smoke; export HF_HUB_OFFLINE=1; timeout -k 15s 1000s ~/base/openpi/.venv/bin/python -u "$D/hybrid_vision.py" ) > vision.log 2>&1 || tail -c 800 vision.log
tar cf data.tar report collect.log vision.log
touch packed

