#!/bin/bash
# Final fine-tuning run of model C (up to 4,000 updates, early stopping), then the 300-window evaluation.
. ~/smoke/env.sh; cd ~/smoke
export YAM_URDF=~/sim/yam_robodojo/overlay/Assets/Robots/yam/yam.urdf
S=~/sim/screen; R=checkpoints/pi05_robodojo_lora; L=$S/train_final_command.log
st(){ echo "$(date +%H:%M -d '+4 hours') $*" >> $S/status.txt; }
st "start final run (C, up to 14000)"
$P scripts/train.py --config configs/final_command.yaml --mode pi05 > $L 2>&1 || { st "FINAL TRAIN FAILED: $(grep -E 'Error|error:' $L | tail -1 | cut -c1-150)"; sleep 900; sudo shutdown -h now; exit 1; }
B=$(grep 'Best validation checkpoint saved to' $L | tail -1 | awk '{print $NF}'); st "best checkpoint $B"
$P $S/eval3_v2.py $S C_final=$B:averaged >> $S/eval_final.log 2>&1 || st "EVAL FAILED"
cd $S && $P metrics3_v2.py metrics_final.json C_10000.npz C_final.npz control_10000.npz VC_10000.npz > metrics_final.txt 2>&1 || st "METRICS FAILED"
st "ALL DONE"
sleep 900; sudo shutdown -h now
