import os,sys,subprocess,tempfile,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
def task(t):
    for n in range(2):
        log=root/f'{t}-{n}.log'
        if all((root/'report'/t/f'{l}_{p}.json').exists() for l in range(2) for p in ['iql','pi']): return True
        with tempfile.TemporaryDirectory() as d,log.open('wb') as f:
            print('START',t,n,flush=True)
            subprocess.call([sys.executable,str(root/'eval_iql.py'),'--headless','--enable_cameras','--task_name',t,
                '--policy','pi05_finetuned','--execute','25','--layouts','2','--out',str(root/'report')],
                env=dict(os.environ,TMPDIR=d),stdout=f,stderr=subprocess.STDOUT)
    return len(list((root/'report'/t).glob('*.json')))==4
with ThreadPoolExecutor(2) as pool:
    jobs=[]
    for t in 'plug_in_charger hang_mugs insert_tubes pack_objects_into_box cover_blocks press_by_number classify_objects play_stacking_toy align_blocks classify_objects_by_language'.split():
        jobs.append(pool.submit(task,t))
        if len(jobs)==1: time.sleep(6)
    sys.exit(int(not all([j.result() for j in jobs])))

