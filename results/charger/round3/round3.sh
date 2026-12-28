#!/bin/bash
# Replay a demo, train every movement value on a few scenes, then let the policy try those scenes. Usage: round3.sh TOTAL_MINUTES
D=$HOME/sim/skill; cd $D; BEGIN=$(date +%s); TOTAL=$1; export FOCUS=31,121,126
export SCENES=130 HF_HUB_OFFLINE=1; PY=$HOME/base/openpi/.venv/bin/python
left() { echo $(( TOTAL-($(date +%s)-BEGIN)/60 )); }
stage() { echo "STAGE $1 $(date -u +%T)" >> session.log; }
server=
finish() { kill $server 2>/dev/null; stage end; tar czf round3.tgz session.log server6.log train3.log fit3/*.json replay/*.json.gz focus/*.json.gz focus/*.log 2>/dev/null; touch round3_done; sleep 240; test -f hold4 || sudo shutdown -h now; }
trap finish EXIT
stage training
R=$(ls runs/demo0341.json.gz runs/demo0101.json.gz runs/demo0106.json.gz | sed "s#^#$D/#" | paste -sd,)
( REPLAY=$R $PY -u skill_pool.py replay replay 3 1 300 > r.out 2>&1; cat r.out >> session.log ) & r=$!
M=$(( $(left)-29 )); [ $M -gt 25 ] && M=25
( cd ~/smoke; . ~/smoke/env.sh; export HF_HUB_OFFLINE=1 CYCLE=$D/shared PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; timeout -k 30 $(( M*60+720 )) $PY -u $D/expert_fit.py $D/fit3 $M $FOCUS $D/runs $D/mix ) > train3.log 2>&1
wait $r
grep -aE '^(DATA|JOINT|TRAINABLE|LOSS|ENCODED|BEFORE|SPEED|AFTER|DONE)|Error' train3.log >> session.log
test -f fit3/fit.json || exit 1
stage comparing_policies
( cd ~/smoke; . ~/smoke/env.sh; export HF_HUB_OFFLINE=1 FULL=1 CYCLE=$D/shared CHECK_RUNS=$HOME/sim/pool1/runs CANDIDATE=$D/fit3/candidate.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; exec $PY -u $D/fast_server.py ) > server6.log 2>&1 & server=$!
for i in $(seq 150); do grep -q '^READY' server6.log && break; kill -0 $server 2>/dev/null || break; sleep 2; done
grep -aE '^(ACCURACY|READY)|Error' server6.log >> session.log; grep -q '^READY' server6.log || exit 1
$PY -u skill_pool.py focus focus 6,3 1 600 >> session.log 2>&1
[ $(left) -ge 9 ] && $PY -u skill_pool.py focus original 3 1 300 >> session.log 2>&1
$PY - <<'P' >> session.log
import glob,gzip,json
for f in sorted(glob.glob('replay/*.json.gz')+glob.glob('focus/*.json.gz')):
    d=json.load(gzip.open(f,'rt')); print('TEST',d['name'],'scene',d['layout'],'steps',len(d['rows'])-1,'success',d['stats']['success'],'inserted',bool(d['rows'][-1]['events'].get('inserted')),'net',round(d['stats']['net'],3),{k:round(v,2) for k,v in d['stats']['peak'].items()})
P
