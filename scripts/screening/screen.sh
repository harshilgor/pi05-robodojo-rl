#!/bin/bash
# Screening runs V and V+C (2,000 updates each from update 8,000), then evaluation. Control = stage-2 run at 10,000.
. ~/smoke/env.sh; cd ~/smoke
S=~/sim/screen; R=checkpoints/pi05_robodojo_lora
st(){ echo "$(date +%H:%M -d '+4 hours') $*" >> $S/status.txt; }
st "start (Dubai time)"
for c in screen_velocity screen_velocity_command; do
  for attempt in 1 2; do
    st "train $c attempt $attempt"
    rm -rf $R/${c}_torch
    $P scripts/train.py --config configs/$c.yaml --mode pi05 > $S/train_$c.log 2>&1 && break
    st "FAILED $c attempt $attempt: $(grep -E 'Error|error:' $S/train_$c.log | tail -1 | cut -c1-150)"
  done
done
st "evaluating"
$P $S/eval3.py $S base_8000=$R/real_robodojo_teleop_expert_torch/8000 \
  control_10000=$R/real_robodojo_teleop_expert_stage2_torch/10000:averaged \
  V_10000=$R/screen_velocity_torch/10000:averaged:shortcuts \
  VC_10000=$R/screen_velocity_command_torch/10000:averaged:shortcuts \
  stage2_12000=$R/real_robodojo_teleop_expert_stage2_torch/12000:averaged > $S/eval.log 2>&1 || st "EVAL FAILED"
cd $S && $P metrics3.py metrics.json control_10000.npz base_8000.npz V_10000.npz VC_10000.npz stage2_12000.npz > metrics.txt 2>&1 || st "METRICS FAILED"
st "ALL DONE"
sleep 900; sudo shutdown -h now
