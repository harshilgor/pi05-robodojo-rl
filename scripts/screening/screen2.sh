#!/bin/bash
# Screening runs C (targets from the previous command) and C+E (plus trainable velocity encoder),
# 2,000 updates each from update 8,000, then evaluation against the earlier results.
. ~/smoke/env.sh; cd ~/smoke
export YAM_URDF=~/sim/yam_robodojo/overlay/Assets/Robots/yam/yam.urdf
S=~/sim/screen; R=checkpoints/pi05_robodojo_lora
st(){ echo "$(date +%H:%M -d '+4 hours') $*" >> $S/status.txt; }
st "start round 2 (C, C+E)"
for c in screen_command screen_command_encoder; do
  for attempt in 1 2; do
    st "train $c attempt $attempt"
    rm -rf $R/${c}_torch
    $P scripts/train.py --config configs/$c.yaml --mode pi05 > $S/train_$c.log 2>&1 && break
    st "FAILED $c attempt $attempt: $(grep -E 'Error|error:' $S/train_$c.log | tail -1 | cut -c1-150)"
  done
done
st "evaluating C and C+E"
$P $S/eval3_v2.py $S C_10000=$R/screen_command_torch/10000:averaged \
  CE_10000=$R/screen_command_encoder_torch/10000:averaged:shortcuts:latency >> $S/eval2.log 2>&1 || st "EVAL FAILED"
cd $S && $P metrics3_v2.py metrics2.json control_10000.npz base_8000.npz V_10000.npz VC_10000.npz C_10000.npz CE_10000.npz > metrics2.txt 2>&1 || st "METRICS FAILED"
st "ALL DONE"
sleep 900; sudo shutdown -h now
