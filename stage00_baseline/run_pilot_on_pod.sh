#!/usr/bin/env bash
# Run from /root/RoboDojo on the pod after `robodojo.sh doctor` passes.
set -euo pipefail

export PATH=/root/miniconda3/bin:${HOME}/.local/bin:${PATH}
export OMNI_KIT_ACCEPT_EULA=YES
source /root/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo

cd /root/RoboDojo

export PI05_CKPT="${PI05_CKPT:-/workspace/checkpoints_download/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999}"

test -d "${PI05_CKPT}/params"
test -f "${PI05_CKPT}/assets/arx_x5_sim/norm_stats.json"

PHASE="${1:-smoke}"   # smoke | pilot | full
OUT_DIR="${2:-/root/baseline_runs/$(date +%Y%m%d_%H%M%S)_${PHASE}}"
mkdir -p "${OUT_DIR}"

echo "PI05_CKPT=${PI05_CKPT}"
echo "PHASE=${PHASE}"
echo "OUT_DIR=${OUT_DIR}"

case "${PHASE}" in
  smoke)
    # 1 episode each — verify π0.5 + Isaac Sim are connected
    bash scripts/robodojo.sh smoke \
      --policy-dir XPolicyLab/policy/Pi_05 \
      --ckpt "${PI05_CKPT}" \
      --policy-env uv \
      --env-cfg arx_x5 \
      --action-type joint \
      --only push_T,stack_bowls,insert_tubes \
      --eval-num 1 \
      --seed 0 \
      2>&1 | tee "${OUT_DIR}/console.log"
    ;;
  pilot)
    # 10 episodes each — strengths / weaknesses / runtime
    bash scripts/robodojo.sh benchmark \
      --policy-dir XPolicyLab/policy/Pi_05 \
      --ckpt "${PI05_CKPT}" \
      --policy-env uv \
      --env-cfg arx_x5 \
      --action-type joint \
      --only push_T,stack_bowls,insert_tubes \
      --eval-num 10 \
      --seed 0 \
      2>&1 | tee "${OUT_DIR}/console.log"
    ;;
  full)
    bash scripts/robodojo.sh benchmark \
      --policy-dir XPolicyLab/policy/Pi_05 \
      --ckpt "${PI05_CKPT}" \
      --policy-env uv \
      --env-cfg arx_x5 \
      --action-type joint \
      --eval-num native \
      --seed 0 \
      2>&1 | tee "${OUT_DIR}/console.log"
    ;;
  *)
    echo "Usage: $0 {smoke|pilot|full} [out_dir]" >&2
    exit 2
    ;;
esac

# Aggregate markdown table if summarize is available
bash scripts/robodojo.sh summarize 2>&1 | tee "${OUT_DIR}/summary.md" || true

echo "DONE phase=${PHASE} out=${OUT_DIR}"
