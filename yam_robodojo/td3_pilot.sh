#!/bin/bash
# Requires an already verified frozen inference server. Does not manage VM power.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/sim/RoboDojo"
export PYTHONPATH="$HOME/sim/deps" OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
unset TD3_SMOKE TD3_COMPARE
export TD3_STEPS=${TD3_STEPS:-10000}
pairs=${TD3_PAIRS:-2}
run_policy() {
  ~/pi05-isaac/.venv/bin/python "$D/train_td3.py" --headless --enable_cameras --policy pi05_finetuned --task_name plug_in_charger --execute 25 --layouts 21 --max_steps 2632 --out "${TD3_OUT:-$D/pilot}"
}
TD3_PAIRS=0 run_policy
if [ "$pairs" -gt 0 ]; then
  export TD3_RESUME=1 TD3_PAIRS=$pairs
  for mode in base eval; do
    export TD3_COMPARE=$mode
    run_policy
  done
fi

