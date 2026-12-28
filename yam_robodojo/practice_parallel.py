"""Overlap independent simulators while sharing a single verified policy."""
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, Thread
from tempfile import TemporaryDirectory
import time


def serve(listener, predict):
    # Persistent connections must not monopolize the model between requests.
    gate = Lock()

    def client(conn):
        with conn:
            try:
                while True:
                    req = conn.recv()
                    with gate:
                        reply = predict(req)
                    conn.send(reply)
            except (EOFError, ConnectionError):
                return

    while True:
        Thread(target=client, args=(listener.accept(),), daemon=True).start()


def collect(root, task, target):
    report = root / 'report'
    log = root / (task + '.log')
    start = time.monotonic()
    for attempt in (1, 2, 3):
        with (report / 'status').open('a') as out:
            print(task, attempt, file=out)
        with TemporaryDirectory(prefix='yam_'+task+'_') as tmp, log.open('wb') as out:
            code = subprocess.call([sys.executable, str(root / 'practice.py'),
                '--headless', '--enable_cameras', '--task_name', task,
                '--policy', 'pi05_finetuned', '--execute', '25', '--layouts', '24',
                '--out', str(report)], stdout=out, stderr=subprocess.STDOUT,
                env=dict(os.environ,TMPDIR=tmp))
        if not code:
            state = json.loads((report / task / 'state.json').read_text())
            print(task, 'elapsed', time.monotonic()-start, flush=True)
            return len(state['history']) >= target and all(
                (report/task/f'{i}.{ext}').is_file()
                for i in range(target) for ext in ('npz','json.gz'))
        tail = log.read_bytes()[-16384:]
        with (report / 'errors.txt').open('ab') as out:
            out.write(task.encode() + b'\n' + tail)
        if not any(reason in tail for reason in (b'UnStableError', b'.tmp.usd',
                b'Simulation view object is invalidated and cannot be used again to call setDofActuationForces')):
            break
    return False


def run(root, tasks, workers, target):
    if (workers not in (1,2,3) or target < 1 or not tasks or len(tasks)!=len(set(tasks))
            or not all(t.isidentifier() for t in tasks)):
        raise ValueError('Use one to three workers, distinct task names and positive episode count')
    if workers == 3:
        free = int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        if free < 3*5100+1024:
            print('Insufficient GPU headroom for three simulations, using two',flush=True)
            workers = 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(collect,root,t,target) for t in tasks]
        return all([j.result() for j in jobs])


if __name__ == '__main__':
    sys.exit(0 if run(Path(__file__).resolve().parent,
        os.getenv('PRACTICE_TASKS','plug_in_charger insert_tubes hang_mugs').split(),
        int(os.getenv('PRACTICE_WORKERS','1')), int(os.getenv('PRACTICE_EPISODES','3'))) else 1)

