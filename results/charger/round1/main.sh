#!/bin/bash
# Stages run back to back. The VM powers off when this ends for any reason, and the separate shutdown guard still applies.
# Usage: main.sh DEMO_SECONDS PRACTICE_SECONDS TRAIN_MINUTES EVAL_SECONDS
D=$HOME/sim/skill; cd $D
export SCENES=130 HF_HUB_OFFLINE=1
PY=$HOME/base/openpi/.venv/bin/python
stage() { echo "STAGE $1 $(date -u +%T)" >> $D/session.log; }
server=
finish() { kill $server 2>/dev/null; stage end; tar czf results.tgz session.log *.log fit/*.json eval/*.json.gz gpu.csv 2>/dev/null; touch main_done; sleep ${GRACE:-420}; test -f hold || sudo shutdown -h now; }
trap finish EXIT
serve() {   # serve [CANDIDATE]
  mkdir -p shared; echo null > shared/source.json
  ( cd ~/smoke; . ~/smoke/env.sh; export HF_HUB_OFFLINE=1 CYCLE=$D/shared CHECK_RUNS=$HOME/sim/pool1/runs CANDIDATE=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; exec $PY -u $D/fast_server.py ) > server$2.log 2>&1 & server=$!
  for i in $(seq 150); do grep -q '^READY' server$2.log && break; kill -0 $server 2>/dev/null || break; sleep 2; done
  grep -aE '^(ACCURACY|READY)|Error' server$2.log >> session.log; grep -q '^READY' server$2.log
}
pool() { $PY -u skill_pool.py "$@" >> session.log 2>&1; }

stage recording_demos
pool runs demo 3,3,3 40 $1 100
stage checking_policy_server
if serve "" 1; then
  stage recording_practice
  pool runs practice 6,3 20 $2 || pool runs practice 3,3 20 $2 500
fi
kill $server 2>/dev/null; wait $server 2>/dev/null; server=
stage training
( cd ~/smoke; . ~/smoke/env.sh; export HF_HUB_OFFLINE=1 CYCLE=$D/shared PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; timeout -k 30 $(( $3*60+1200 )) $PY -u $D/skill_fit.py $D/fit $3 $D/runs $D/smoke_a2 $HOME/sim/pool1/runs $HOME/sim/iterate1/runs/gen0 ) > train.log 2>&1
grep -aE '^(DATA|LOSS|START|SPEED|DONE)|Error' train.log >> session.log
test -f fit/candidate.pt || exit 1
stage comparing_policies
serve $D/fit/candidate.pt 2 && pool eval eval 4,4 10 $4
$PY - <<'P' >> session.log
import glob,gzip,json
r={}
for f in sorted(glob.glob('eval/eval*.json.gz')):
    d=json.load(gzip.open(f,'rt')); r.setdefault(d['name'][:8],{})[d['variant']]=(d['stats']['success'],bool(d['rows'][-1]['events'].get('inserted')),round(d['stats']['net'],3),{k:round(v,2) for k,v in d['stats']['peak'].items()},d['layout'])
for k,v in r.items(): print('PAIR',k,json.dumps(v))
for x in('teacher','candidate'):
    z=[v[x] for v in r.values() if len(v)==2]
    if z: print('RESULT',x,'pairs',len(z),'success',sum(a[0] for a in z),'inserted',sum(a[1] for a in z),'mean progress',round(sum(a[2] for a in z)/len(z),3))
P
