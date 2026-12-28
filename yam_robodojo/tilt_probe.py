"""insert_probe.py with a grip that leans the hand toward the prongs, so the forearm stays off the table when the charger is upright. Layout 0, physics check only, never training data."""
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
out = D/'tilt_probe'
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


LEAN_SIGN = -1


def rotation(obj):
    return R.from_quat(np.roll(obj[3:],-1)).as_matrix()


def trial(env, side, log, name, outlet, lean):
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
            Image.fromarray(obs['images']['topdown_left']).save(out/f"{name}_{f['step']:04}.jpg")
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
    # Measured in the first probe: the hand in the charger frame, and the fingertip offset.
    held = np.array([[1,0,0],[0,-.99,.14],[0,-.14,-.99]])
    u,_,v = np.linalg.svd(held); held = u@v
    ori = rotation(obj)@R.from_euler('x',LEAN_SIGN*lean,degrees=True).as_matrix()@held
    center = start+rotation(obj)@np.array([-.0013,.0285,-.004])
    phase = 'approach'
    action[7] = -.9          # swing the idle arm away from the socket
    action[index] = [0,1.5,1.3,-.9,0,0]
    seed = action.copy()
    action[:] = home
    if not move(seed,75): return
    back = -ori[:,2]
    for z,n in [(.09,65),(0,55)]:
        if not pose(center+z*back,ori,1,n): return
    phase = 'close'
    if not pose(center,ori,.05,45): return
    phase = 'lift'
    if not pose(center+[0,0,.10],ori,.05,65): return
    if frame['objects']['charger'][2]<start[2]+.025:
        print('PROBE miss',flush=True)
        return
    socket = frame['objects']['socket']
    base = rotation(socket)
    goal = base@R.from_euler('x',np.pi/2).as_matrix()
    spot = np.array(socket[:3])+base@np.r_[outlet,0]
    fix = np.zeros(3)
    def servo(z,n,wiggle=(0,0)):
        """Recompute the hand target from the measured grasp, and integrate the remaining position error."""
        nonlocal fix
        obj = frame['objects']['charger']
        tip,ori = fk(obs['state'][index],side)
        rel = rotation(obj).T
        want = spot+[0,0,z]
        ok = pose(want+fix+base@np.r_[wiggle,0]+goal@(rel@(tip-np.array(obj[:3]))),goal@(rel@ori),.05,n)
        err = want-np.array(frame['objects']['charger'][:3])
        fix = np.clip(fix+.6*np.r_[err[:2],0],-.02,.02)
        return ok
    def show(label):
        d = base.T@(np.array(frame['objects']['charger'][:3])-spot)
        up = rotation(frame['objects']['charger'])[2,1]
        print('PROBE',name,label,'from outlet mm',np.round(1000*d,1).tolist(),'tilt',round(float(np.degrees(np.arccos(min(1,up)))),1),
              'inserted',frame['events']['inserted'],flush=True)
    phase = 'transport'
    if not servo(.15,110): return
    phase = 'align'
    for z in (.10,.06,.045,.045,.045,.042,.042):
        if not servo(z,25): return
    show('aligned')
    phase = 'insert'
    for k in range(26):
        z = max(.012,.038-.0015*k)
        w = .0012*np.array([np.cos(2.4*k),np.sin(2.4*k)])*(k>3)
        if not servo(z,10,w): return
        if k%5==0: show('press%d'%k)
        if frame['events']['inserted']: break
    show('pressed')
    phase = 'release'
    release = action.copy()
    release[7*side+6] = 1
    if not move(release,35): return
    phase = 'return'
    if move(home,120): move(home,50)
    show('after release')
    print('PROBE final',name,frame['reason'],'success',frame['success'],'inserted',frame['events']['inserted'],flush=True)


def main():
    sim = yam.build_env()
    yam.support_weight(sim,yam.args.weight_support)
    env = YamTaskEnv(sim,yam,1500)
    # Outlet centres in the socket frame, from Assets/Object/RoboDojo/Rigid/socket/00000/metadata.json
    for name,outlet,lean in (('outlet1_lean45',(.008,.007),45),('outlet0_lean35',(.044,.005),35)):
        with (out/f'{name}.jsonl').open('w',buffering=1) as log:
            trial(env,0,log,name,outlet,lean)


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)
