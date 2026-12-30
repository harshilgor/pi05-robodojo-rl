#!/bin/bash
# Shared driving, training, then comparison, inside one fixed time limit. Usage: round2.sh TOTAL_MINUTES. Powers off at the end.
D=$HOME/sim/skill; cd $D; BEGIN=$(date +%s); TOTAL=$1
export SCENES=130 HF_HUB_OFFLINE=1; PY=$HOME/base/openpi/.venv/bin/python
left() { echo $(( TOTAL-($(date +%s)-BEGIN)/60 )); }
stage() { echo "STAGE $1 $(date -u +%T)" >> session.log; }
server=
finish() { kill $server 2>/dev/null; stage end; tar czf round2.tgz session.log server4.log server5.log train2.log fit2/*.json mix/*.json.gz mix/*.log eval3/*.json.gz eval3/*.log 2>/dev/null; touch round2_done; sleep 200; test -f hold3 || sudo shutdown -h now; }
trap finish EXIT
serve() {
  ( cd ~/smoke; . ~/smoke/env.sh; export HF_HUB_OFFLINE=1 CYCLE=$D/shared CHECK_RUNS=$HOME/sim/pool1/runs CANDIDATE=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; exec $PY -u $D/fast_server.py ) > server$2.log 2>&1 & server=$!
  for i in $(seq 150); do grep -q '^READY' server$2.log && break; kill -0 $server 2>/dev/null || break; sleep 2; done
  grep -aE '^(ACCURACY|READY)|Error' server$2.log >> session.log; grep -q '^READY' server$2.log
}
stage checking_policy_server
serve $D/fit/candidate.pt 4 || exit 1
stage recording_recoveries
$PY -u skill_pool.py mix mix 6,3 3 1500 >> session.log 2>&1
kill $server; wait $server 2>/dev/null; server=
M=$(( $(left)-24 )); [ $M -gt 28 ] && M=28; [ $M -lt 8 ] && { echo "Too little time to train: $M" >> session.log; exit 1; }
stage training
( cd ~/smoke; . ~/smoke/env.sh; export HF_HUB_OFFLINE=1 CYCLE=$D/shared WARM=$D/fit/candidate.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; timeout -k 30 $(( M*60+600 )) $PY -u $D/skill_fit.py $D/fit2 $M $D/mix $D/runs $D/smoke_a2 ) > train2.log 2>&1
grep -aE '^(DATA|LOSS|WARM|START|SPEED|DONE)|Error' train2.log >> session.log
test -f fit2/candidate.pt || exit 1
stage comparing_policies
serve $D/fit2/candidate.pt 5 || exit 1
S=$(( ($(left)-13)*60 )); [ $S -lt 60 ] && S=60
$PY -u skill_pool.py eval3 seen 4 6 $S > s3.out 2>&1 & a=$!
sleep 35
$PY -u skill_pool.py eval3 eval 4 6 $S 2 > e3.out 2>&1 & b=$!
wait $a $b; cat s3.out e3.out >> session.log
$PY - <<'P' >> session.log
import glob,gzip,json
for f in sorted(glob.glob('eval3/*.json.gz')):
    d=json.load(gzip.open(f,'rt')); print('TEST',d['name'],'scene',d['layout'],'success',d['stats']['success'],'inserted',bool(d['rows'][-1]['events'].get('inserted')),'net',round(d['stats']['net'],3),{k:round(v,2) for k,v in d['stats']['peak'].items()})
P
