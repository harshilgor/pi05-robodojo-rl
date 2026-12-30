"""Run several skill_rollout.py processes at once. Usage: python skill_pool.py OUTPUT_DIR MODE WIDTHS BATCHES SECONDS [FIRST_SEED]
WIDTHS is one robot count per worker, for example 3,3,3 or 6,3."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from tempfile import TemporaryDirectory

D, H = Path(__file__).resolve().parent, Path.home()
SCENES = int(os.getenv('SCENES', '30'))         # installed scene files. 0-9 validation, 10-19 test, 20 and up training
DEMOED = [n for n in (*range(120, 129), *range(20, 45)) if n % 10 != 9]     # scenes with a scripted success that the trainer uses


def turns(n):
    """Who drives when. Two in three: the policy drives until it is likely off track, then the script recovers, twice.
    One in three: the script brings the charger to the strip and the policy tries the last step first."""
    rng = np.random.default_rng(n)
    steps = lambda a, b: int(rng.integers(a//25, b//25+1))*25
    if n % 3 == 2:
        return [['script', 'align'], ['policy', steps(100, 200)], ['script', None]]
    return [['policy', steps(50, 400)], ['script', steps(150, 350)], ['policy', steps(50, 150)], ['script', None]]


def replay_scene(path):
    import gzip
    with gzip.open(path, 'rt') as f:
        d = json.load(f)
    return d['layout'], d['seed']


def jobs(mode, widths, batches, first=0):
    """Per worker, a list of batches of robot jobs. Evaluation pairs share scene, seed and noise."""
    train, out, n = SCENES-20, [], first
    for width in widths:
        out.append([])
        for b in range(batches):
            group = []
            while len(group) < width:
                if mode == 'eval':
                    base = dict(mode=mode, layout=n % 10, seed=200000+n)
                    group += [dict(base, name=f'eval{n:04}_{v}', variant=v) for v in ('teacher', 'candidate')]
                elif mode == 'practice':
                    base = dict(mode=mode, layout=20+(n*7) % train, seed=80000+n, variant='teacher')
                    group += [dict(base, name=f'practice{n:04}_{k}', explore=k) for k in range(3)]
                elif mode == 'mix':
                    group.append(dict(mode=mode, layout=DEMOED[n % len(DEMOED)], seed=300000+n, name=f'mix{n:04}', variant='candidate', turns=turns(n)))
                elif mode in ('focus', 'original'):
                    scenes = [int(x) for x in os.environ['FOCUS'].split(',')]
                    group.append(dict(mode=mode, layout=scenes[n % len(scenes)], seed=400000+n, name=f'{mode}{n:04}', variant='candidate' if mode == 'focus' else 'teacher'))
                elif mode == 'replay':
                    path = os.environ['REPLAY'].split(',')[n]
                    layout, seed = replay_scene(path)
                    group.append(dict(mode=mode, layout=layout, seed=seed, name=f'replay{n:04}', path=path))
                elif mode == 'seen':
                    group.append(dict(mode=mode, layout=DEMOED[n % len(DEMOED)], seed=90000+n, name=f'seen{n:04}_candidate', variant='candidate'))
                elif mode == 'demo':
                    group.append(dict(mode=mode, layout=20+n % train, seed=90000+n, name=f'demo{n:04}'))
                else:
                    raise ValueError(mode)
                n += 1
            if len(group) != width:
                raise ValueError('Width must hold whole groups')
            out[-1].append(group)
    return out


def free_mib():
    return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10))


def run(root, mode, widths, batches, seconds, first=0):
    root.mkdir(parents=True, exist_ok=True)
    (root/'stop').unlink(missing_ok=True)
    begin, live, low = time.time(), [], 10**6
    tag = f'{mode}{int(begin)}'
    try:
        for w, plan in enumerate(jobs(mode, widths, batches, first)):
            need = 4300+650*widths[w]
            if w and free_mib() < need+250:
                print('SKIP WORKER', w, 'free', free_mib(), 'needs', need, flush=True)
                break
            file = root/f'{tag}_{w}.plan'
            file.write_text(json.dumps(plan))
            tmp, log = TemporaryDirectory(prefix='skill'), (root/f'{tag}_{w}.log').open('a')
            env = dict(os.environ, POOL_WORKER=f'{tag}_{w}', PLANS_FILE=str(file), TMPDIR=tmp.name, PYTHONPATH=str(H/'sim/deps'),
                       OMNI_KIT_ACCEPT_EULA='YES', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            cmd = [H/'pi05-isaac/.venv/bin/python', D/'skill_rollout.py', '--headless', '--enable_cameras', '--task_name', 'plug_in_charger',
                   '--policy', 'pi05_finetuned', '--execute', '25', '--layouts', str(SCENES), '--out', root]
            start = lambda cmd=cmd, env=env, log=log: subprocess.Popen(cmd, cwd=H/'sim/RoboDojo', env=env, stdout=log, stderr=subprocess.STDOUT)
            live.append([start(), tmp, log, start, 0])
            time.sleep(25)              # loading peaks in memory, so stagger it
        while any(j[0].poll() is None for j in live):
            for w, j in enumerate(live):
                # Two simulators can pick the same temporary folder while loading. Starting again fixes that.
                if j[0].poll() and j[4] < 2 and time.time()-begin < seconds and not list(root.glob(f'done{tag}_{w}_*.json')):
                    j[4] += 1
                    print('RESTART WORKER', w, flush=True)
                    j[0] = j[3]()
            time.sleep(2)
            low = min(low, free_mib())
            if time.time()-begin > seconds or shutil.disk_usage(root).free < 1200*1024**2:
                (root/'stop').write_text('time or disk')
            if low < 250 or time.time()-begin > seconds+900:
                raise RuntimeError(f'Guard: {low} MiB free after {time.time()-begin:.0f}s')
    finally:
        for p, tmp, log, *_ in live:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            log.close()
            tmp.cleanup()
    done = [json.loads(p.read_text()) for p in root.glob(f'done{tag}_*.json')]
    actions = sum(r['count'] for r in done)
    # Overlapping span from the first batch to the last, so waiting on a slow worker is counted.
    span = max(r['end'] for r in done)-min(r['start'] for r in done) if done else 1
    result = dict(mode=mode, workers=len(live), widths=widths[:len(live)], actions=actions, wall=round(time.time()-begin), per_hour_with_startup=round(actions*3600/(time.time()-begin)),
                  per_hour_collecting=round(actions*3600/span), min_free_mib=low, exits=[j[0].returncode for j in live])
    print('POOL', json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    a = sys.argv
    r = run(Path(a[1]).resolve(), a[2], [int(x) for x in a[3].split(',')], int(a[4]), int(a[5]), first=int(a[6]) if len(a) > 6 else 0)
    sys.exit(0 if r['actions'] else 1)
