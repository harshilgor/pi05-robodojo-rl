#!/bin/bash
# Leaner remaining evaluation: V and V+C with velocity tests only, then metrics. Previous-command tests for V+C are computed in metrics (exact).
. ~/smoke/env.sh; cd ~/smoke
S=~/sim/screen; R=checkpoints/pi05_robodojo_lora
st(){ echo "$(date +%H:%M -d '+4 hours') $*" >> $S/status.txt; }
st "evaluating V and V+C (lean)"
$P $S/eval3.py $S V_10000=$R/screen_velocity_torch/10000:averaged:shortcuts \
  VC_10000=$R/screen_velocity_command_torch/10000:averaged:shortcuts >> $S/eval.log 2>&1 || st "EVAL FAILED"
cd $S && $P metrics3.py metrics.json control_10000.npz base_8000.npz V_10000.npz VC_10000.npz > metrics.txt 2>&1 || st "METRICS FAILED"
st "ALL DONE"
sleep 900; sudo shutdown -h now
