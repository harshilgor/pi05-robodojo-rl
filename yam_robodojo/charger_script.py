import os, sys, traceback, json
from pathlib import Path
import run_yam as yam
from yam_tasks import YamTaskEnv
from skill_trace import observe
from PIL import Image
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET

D = Path(__file__).resolve().parent
out = D/'physics'
out.mkdir(exist_ok=True)
chain = []
for j in ET.parse(D/'yam.urdf').getroot().findall('joint'):
    if j.get('type')=='revolute':
        o = j.find('origin')
        chain.append((np.fromstring(o.get('xyz'),sep=' '),
                      R.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' ')).as_matrix(),
                      np.fromstring(j.find('axis').get('xyz'),sep=' ')))


def fk(q, side):
    p = np.array([.305*(2*side-1),-.45,.765])
    a = R.from_euler('z',np.pi/2).as_matrix()
    for angle,(origin,rot,axis) in zip(q,chain):
        p += a@origin
        a = a@rot@R.from_rotvec(angle*axis).as_matrix()
    return p+a[:,2]*.146773,a


def rotation(obj):
    return R.from_quat(np.roll(obj[3:],-1)).as_matrix()


def trial(env, side, log):
    obs,info = env.reset(options={'layout':side})
    home = obs['state'].copy()
    action = home.copy()
    index = slice(7*side,7*side+6)
    phase = 'reset'

    def record():
        f = dict(info,state=obs['state'].tolist(), phase=phase,
                 **observe(env.sim,'20',['charger','socket']))
        log.write(json.dumps(f)+'\n')
        if f['step']%25==0 or f['success']:
            Image.fromarray(obs['images']['topdown_left']).save(out/f"{side}_{f['step']:04}.jpg")
        return f
    frame = record()
    def move(target,n):
        nonlocal action,frame,obs,info
        for a in np.linspace(action,target,n+1)[1:]:
            obs,_,done,timeout,info = env.step(a)
            info.update(terminated=done,truncated=timeout)
            frame = record()
            if done or timeout:
                return False
        action = target.copy()
        return True

    def pose(p,rot,grip,n):
        q = action[index]
        def error(x):
            tip,ori = fk(x,side)
            return np.r_[tip-p,.05*(ori-rot).ravel(),.002*(x-q)]
        res = least_squares(error,np.clip(q,lo,hi),bounds=(lo,hi))
        target = action.copy()
        target[index] = res.x
        target[7*side+6] = grip
        print(side,phase,'IK error',np.linalg.norm(error(res.x)[:3]),flush=True)
        return move(target,n)

    lo = [-2.61799,0,0,-1.69297,-1.5708,-2.0944]
    hi = [3.14159,3.66519,3.14159,1.5708,1.5708,2.0944]
    obj = frame['objects']['charger']
    start = np.array(obj[:3])
    if side==0:
        phase = 'checkpoint_prefix'
        for a in json.loads((D/'prefix.json').read_text(encoding='utf-8-sig')):
            if not move(np.array(a,dtype=np.float32),1): return
    else:
        phase = 'approach'
        action[index] = [0,1.5,1.3,-.9,0,0]
        seed = action.copy()
        action[:] = home
        if not move(seed,75): return
        ori = rotation(obj)@np.diag([1,-1,-1])
        center = start+rotation(obj)[:,1]*.022
        for z,n in [(.09,65),(.005,55)]:
            if not pose(center+[0,0,z],ori,1,n): return
        phase = 'close'
        if not pose(center+[0,0,.005],ori,.05,45): return
        phase = 'lift'
        if not pose(center+[0,0,.10],ori,.05,65): return
    obj = frame['objects']['charger']
    tip,ori = fk(obs['state'][index],side)
    print('measured',obj,tip,frame['hands'][side],flush=True)
    if obj[2]<start[2]+.025 or np.linalg.norm(tip-obj[:3])>.095:
        phase = 'miss'
        move(action,30)
        return
    rel = rotation(obj).T
    off = rel@(tip-obj[:3])
    socket = frame['objects']['socket']
    goal = rotation(socket)@R.from_euler('x',np.pi/2).as_matrix()
    dest = np.array(socket[:3])
    for phase,z,n in [('transport',.15,110),('align',.085,55),('insert',.045,60)]:
        if not pose(dest+[0,0,z]+goal@off,goal@rel@ori,.05,n): return
        if frame['events']['inserted']: break
    phase = 'release'
    release = action.copy()
    release[7*side+6] = 1
    if not move(release,35): return
    phase = 'return'
    if move(home,120): move(home,50)


def main():
    sim = yam.build_env()
    yam.support_weight(sim,yam.args.weight_support)
    env = YamTaskEnv(sim,yam,900)
    for side in range(2):
        with (out/f'{side}.jsonl').open('w',buffering=1) as log:
            trial(env,side,log)

try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
