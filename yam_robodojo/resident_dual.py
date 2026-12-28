"""Sequential persistent task blocks, one read-only inference process during parallel collection."""
import os,sys,subprocess,time,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent
tasks={'plug_in_charger':D/'runs','hang_mugs':D/'mugs'}
def launch(task,*args):
    root=tasks[task]
    root.mkdir(exist_ok=True)
    return subprocess.Popen([sys.executable,'-u',D/'campaign.py',*args],
        env=dict(os.environ,WORKERS='1',LEARN_TASK=task,GENERATIONS='1'),
        stdout=(root/'campaign.log').open('a'),stderr=subprocess.STDOUT)

def shared():
    path=D/'shared'
    path.mkdir(exist_ok=True)
    (path/'source.json').write_text('null')
    log=path/'server.log'
    server=subprocess.Popen([sys.executable,'-u',D/'cycle_server.py'],env=dict(os.environ,CYCLE=str(path)),
        stdout=log.open('w'),stderr=subprocess.STDOUT)
    workers=[]
    try:
        for _ in range(150):
            if server.poll()!=None:raise RuntimeError('Shared model failed')
            if 'READY' in log.read_text():break
            time.sleep(3)
        else:raise TimeoutError('Shared server')
        for task in tasks:
            workers.append(launch(task,'--collect'))
            while workers[-1].poll() is None:
                if server.poll()!=None:raise RuntimeError('Server failed')
                time.sleep(4)
        while any(p.poll() is None for p in workers):
            if server.poll()!=None:raise RuntimeError('Lost shared model')
            time.sleep(5)
        if all(p.returncode for p in workers):raise RuntimeError('Both workers failed')
    finally:
        server.terminate()
        server.wait(timeout=60)

def main():
    with (D/'dual.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shared()
        for task,r in sorted(tasks.items(),key=lambda t:not (t[1]/'gen0/mix.json').exists()):
            if (r/'gen0/mix.json').exists() and not (r/'gen0/done.json').exists():
                if launch(task).wait():print('Check task log',task,flush=True)
        print('Finished allocated task blocks',flush=True)
if __name__=='__main__':main()

