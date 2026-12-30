"""Run several persistent simulator processes side by side, sharing one policy server.

Physics is CPU work on one main thread per process, so processes add speed where extra robots per process barely do.
Usage: TASK=plug_in_charger WORKERS=2 WIDTH=3 BATCHES=1 LIMIT=1500 python pool.py OUTPUT_DIR
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, shutil, subprocess, sys, time
from resident import make_plans

D, H = Path(__file__).resolve().parent, Path.home()


def assign(plans, workers, batches):
    """Disjoint whole batches, so no attempt is run twice and matched triplets stay together."""
    return [plans[w::workers][:batches] for w in range(workers)]


def free_mib():
    return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10))


def run(root, task, workers, width, batches, limit, reserve=700):
    root.mkdir(parents=True, exist_ok=True)
    queue = [q for q in assign(make_plans(root, task, width), workers, batches) if q]
    begin, jobs, low = time.time(), [], 10**6
    try:
        for w, plans in enumerate(queue):
            if w and free_mib() < 6000+reserve:
                print('SKIP WORKER', w, 'not enough GPU memory', flush=True)
                break
            tmp = TemporaryDirectory(prefix='pool')
            log = (root/f'pool{int(begin)}_{w}.log').open('w')
            env = dict(os.environ, POOL_WORKER=str(w), PLANS=json.dumps(plans), TMPDIR=tmp.name, PYTHONPATH=str(H/'sim/deps'),
                       OMNI_KIT_ACCEPT_EULA='YES', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            cmd = [H/'pi05-isaac/.venv/bin/python', D/'pool_rollout.py', '--headless', '--enable_cameras', '--task_name', task,
                   '--policy', 'pi05_finetuned', '--execute', '25', '--layouts', '30', '--out', root]
            jobs.append(dict(p=subprocess.Popen(cmd, cwd=H/'sim/RoboDojo', env=env, stdout=log, stderr=subprocess.STDOUT),
                             plans=plans, done=0, tmp=tmp, log=log))
            if w+1 < len(queue):
                time.sleep(45)      # scene creation peaks in memory, so stagger it
        while any(j['p'].poll() is None for j in jobs):
            time.sleep(3)
            low = min(low, free_mib())
            stop = time.time()-begin > limit or shutil.disk_usage(root).free < 1100*1024**2
            for j in jobs:
                if j['done'] < len(j['plans']):
                    key = root/j['plans'][j['done']][0]['name']
                    if key.with_name(key.name+'.timing').exists():
                        j['done'] += 1
                        tmp = key.with_name(key.name+'.ack.tmp')
                        tmp.write_text('stop' if stop or j['done'] == len(j['plans']) else 'go')
                        tmp.replace(key.with_name(key.name+'.ack'))
            if low < 300 or time.time()-begin > limit+900:
                raise RuntimeError(f'Guard: free {low} MiB, {time.time()-begin:.0f}s')
    finally:
        for j in jobs:
            if j['p'].poll() is None:
                j['p'].terminate()
                try:
                    j['p'].wait(timeout=15)
                except subprocess.TimeoutExpired:
                    j['p'].kill()
                    j['p'].wait()
            j['log'].close()
            j['tmp'].cleanup()
    records = [json.loads((root/(p[0]['name']+'.timing')).read_text()) for j in jobs for p in j['plans'][:j['done']]]
    actions, wall = sum(r['count'] for r in records), time.time()-begin
    steady = sum(r['count']*3600/(r['end']-r['start']) for r in records)/max(1, len(records))*len(jobs)
    result = dict(workers=len(jobs), width=width, actions=actions, wall=round(wall, 1), per_hour_with_startup=round(actions*3600/wall),
                  per_hour_collecting=round(steady), min_free_mib=low, exits=[j['p'].returncode for j in jobs])
    print('POOL', json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    e = os.environ
    r = run(Path(sys.argv[1]).resolve(), e['TASK'], int(e['WORKERS']), int(e['WIDTH']), int(e.get('BATCHES', 1)), float(e['LIMIT']))
    sys.exit(0 if r['actions'] and not any(r['exits']) else 1)
