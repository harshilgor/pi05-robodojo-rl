"""One simulator process that runs whole batches of robots. Modes per batch: demo (scripted), practice (exploring policy), eval (policy pairs on unseen scenes),
seen (the new policy on scenes it was trained on) or mix (policy and script take turns, so the script shows how to recover),
focus or original (the new or original policy on chosen training scenes) or replay (repeat a recording's exact commands).

Each slot has its own scene. Saves the same episode format as resident_rollout.py. Demonstrations and practice accept training scenes only.
"""
import gzip, json, os, sys, time, traceback
import run_yam as y
import numpy as np
import yam_domain as domain
from yam_tasks import YamTaskEnv
from practice import jpeg
from practice_core import matches
from skill_trace import observe
from explore import perturb
from reward_progress import score
from engine import save
import demo_script, fast_step

WORKER = os.environ['POOL_WORKER']
LIMITS = dict(mix=1700)      # taking turns needs longer than the native 1,250 steps


def batch(sim, env, jobs):
    root, slots, mode = y.args.out, len(jobs), jobs[0]['mode']
    LIMIT = LIMITS.get(mode, 1250)
    wanted = 'validation' if mode == 'eval' else 'train'
    if any(j['mode'] != mode or domain.split(j['layout']) != wanted for j in jobs):
        raise ValueError('Wrong scene split')
    sim.reset(seed=[j['layout'] for j in jobs])
    if any(sim.end_flag):
        raise ArithmeticError('Unstable starting scene')
    labels = sim.reward_manager.func_parser.get_label_by_prefix('')
    prompts = [sim.gen_instruction(i)[0].strip() for i in range(slots)]
    if mode == 'eval':
        looks = [domain.plan(y.args.task_name, j['layout'], 'validation', 'exposure', j['seed'], prompts[i]) for i, j in enumerate(jobs)]
    else:
        looks = [domain.exploration_plan(y.args.task_name, j['layout'], j['seed'], prompts[i]) for i, j in enumerate(jobs)]
    sim.run_reward()
    sim.step_lim = LIMIT

    def snapshot(i, t, reason):
        return dict(task=y.args.task_name, family=env.task.family, layout=jobs[i]['layout'], step=t, reason=reason, success=reason == 'success',
                    state=np.asarray(y.measured_state(sim, i), np.float32).tolist(), **observe(sim, env.task.family, labels[i], i))
    rows = [[dict(snapshot(i, 0, 'reset'), domain=looks[i], labels=sorted(labels[i]))] for i in range(slots)]
    if mode == 'eval' and not all(matches([rows[i][0]], rows[i+1][0]) for i in range(0, slots, 2)):
        raise ValueError('Paired starts differ')
    active, images, chunks, scripts, conn, notes = list(range(slots)), [{} for _ in jobs], {}, {}, None, [{} for _ in jobs]
    see = lambda i: dict(state=np.array(rows[i][-1]['state']), objects=rows[i][-1]['objects'], inserted=bool(rows[i][-1]['events'].get('inserted')))
    recorded = {}
    if mode == 'replay':
        for i, j in enumerate(jobs):
            with gzip.open(j['path'], 'rt') as f:
                recorded[i] = [r['applied_action'] for r in json.load(f)['rows'][1:]]
    elif mode == 'demo':
        for i, j in enumerate(jobs):
            d = demo_script.Demo(see(i), np.random.default_rng(j['seed']))
            scripts[i] = [d, d.run(), False]
    else:
        conn = y.Pi05Client('').connection
    saves, started = mode in ('demo', 'mix', 'practice'), time.monotonic()
    # mix: turns[i] = [turn number, step it began]. Each turn in the job is [driver, steps] or ['script', phase to stop at], and the last has no end.
    turns = {i: [-1, 0] for i in range(slots)} if mode == 'mix' else {}

    def driver(i):
        return jobs[i]['turns'][turns[i][0]][0] if turns else 'script' if mode in ('demo', 'replay') else 'policy'

    def next_turn(i, t):
        plan, (n, since) = jobs[i]['turns'], turns[i]
        if n >= 0:
            until = plan[n][1]
            if until is None or (t-since < until if isinstance(until, int) else scripts[i][0].phase != until):
                return
        turns[i] = [n+1, t]
        if plan[n+1][0] == 'script':
            last = rows[i][-1].get('applied_action')
            d = demo_script.Demo(see(i), np.random.default_rng(jobs[i]['seed']+t), home=None if t == 0 else rows[i][0]['state'], last=last)
            scripts[i] = [d, d.run(), False]
            notes[i].setdefault('takeovers', []).append(t)
    low, high = env.action_space.low, env.action_space.high

    def finish(i, reason):
        rows[i][-1].update(reason=reason, success=reason == 'success')
        active.remove(i)
    for t in range(LIMIT):
        commands = {}
        if turns and t % 25 == 0:
            for i in active:
                next_turn(i, t)
        if mode in ('demo', 'mix'):
            for i in [i for i in active if driver(i) == 'script']:
                d, g, begun = scripts[i]
                try:
                    commands[i] = np.asarray(g.send(see(i)) if begun else next(g), np.float32)
                    scripts[i][2] = True
                except (StopIteration, RuntimeError) as e:
                    notes[i].update(d.info, stopped=repr(e), phase=d.phase)
                    finish(i, 'script_stopped')
        for i in [i for i in active if i in recorded]:
            commands[i] = np.asarray(recorded[i][min(t, len(recorded[i])-1)], np.float32)
        if not active:
            break
        if t % 25 == 0 or mode in ('demo', 'mix') and t % 10 == 0:
            requests = {}
            for i, raw in zip(active, sim.get_obs_batch(env_idx_list=active), strict=True):
                assert raw['env_idx'] == i
                frames = {k: np.ascontiguousarray(raw['vision'][cam]['color'][..., :3], dtype=np.uint8) for cam, k in y.CAMERAS.items()}
                frames = domain.expose(dict(images=frames), looks[i])['images']
                for n, (k, v) in enumerate(frames.items()):
                    if v.shape != (360, 640, 3):
                        raise ValueError(v.shape)
                    if saves:
                        images[i][f'{t}_{k}'] = jpeg(v)
                    elif t % 50 == 0 and k == 'topdown_left':
                        jpeg(v)             # dashboard only
                prev, j = rows[i][-1], jobs[i]
                requests[i] = dict(images={k: (*v.shape[:2], v.tobytes()) for k, v in frames.items()}, state=prev['state'],
                    previous_action=prev.get('applied_action', prev['state']), seed=j['seed']*10000+j.get('explore', 0)*1000+t,
                    instruction=prompts[i], variant=j.get('variant', 'teacher'))
            if conn and t % 25 == 0:
                requests = {i: r for i, r in requests.items() if driver(i) == 'policy'}
                for variant in sorted({r['variant'] for r in requests.values()}):
                    group = [i for i in requests if requests[i]['variant'] == variant]
                    conn.send(dict(command='batch', requests=[requests[i] for i in group]))
                    reply = conn.recv()
                    if 'error' in reply:
                        raise RuntimeError(reply['error'])
                    for i, c in zip(group, np.asarray(reply['actions'], np.float32), strict=True):
                        if c.shape != (50, 14) or not np.isfinite(c).all():
                            raise ValueError('Invalid actions')
                        chunks[i] = perturb(c, requests[i]['seed']+67)[0] if jobs[i].get('explore') else c
        if conn:
            commands.update({i: chunks[i][t % 25] for i in active if driver(i) == 'policy'})
        clipped = {i: np.clip(v, low, high) for i, v in commands.items()}
        sim.take_action_batch([y.to_action(clipped[i]) for i in active], env_idx_list=active)
        if sim.unstable_envs:
            raise ArithmeticError('Unstable physics')
        for i in active.copy():
            done, last = bool(sim.end_flag[i]), t == LIMIT-1
            reason = 'success' if done and sim.success[i] else 'cap' if last else 'native_failure' if done else 'running'
            extra = dict(driver=driver(i), phase=scripts[i][0].phase if driver(i) == 'script' else 'policy') if mode in ('demo', 'mix') else {}
            rows[i].append(dict(snapshot(i, t+1, reason), applied_action=clipped[i].tolist(), terminated=done, truncated=last and not done,
                                clipped_indices=np.flatnonzero(commands[i] != clipped[i]).tolist(), **extra))
            if done or last:
                active.remove(i)
    if conn:
        conn.close()
    for i, r in enumerate(rows):
        name, j = jobs[i]['name'], jobs[i]
        if len(r) < 3:
            print('EMPTY', name, notes[i], flush=True)
            continue
        if i in scripts:
            notes[i].update(scripts[i][0].info, phase=scripts[i][0].phase)
        stats = score(r)
        stats.pop('phi')
        if saves:
            np.savez(root/(name+'.npz'), **images[i])
        tmp = root/(name+'.tmp')
        with gzip.open(tmp, 'wt', compresslevel=4) as f:
            json.dump(dict(name=name, prefix=0, parent='', layout=j['layout'], seed=j['seed'], variant=mode if mode == 'mix' else j.get('variant', mode), explore=j.get('explore', 0),
                           instruction=prompts[i], rows=r, stats=stats, notes=notes[i]), f, allow_nan=False, default=lambda v: v.item())
        tmp.replace(root/(name+'.json.gz'))
        print('EPISODE', name, 'layout', j['layout'], 'steps', len(r)-1, 'success', stats['success'], 'inserted', bool(r[-1]['events'].get('inserted')), notes[i], flush=True)
    return sum(len(r)-1 for r in rows), time.monotonic()-started


def skip_acceleration(sim):
    """Isaac Lab differentiates joint speeds every substep. Nothing here reads that value, and the clock still advances."""
    from isaaclab.assets.articulation.articulation_data import ArticulationData
    if not hasattr(ArticulationData, '_sim_timestamp') and 'joint_acc' not in vars(ArticulationData):
        raise RuntimeError('Unexpected Isaac Lab version')

    def update(self, dt):
        self._sim_timestamp += dt
    ArticulationData.update = update


def main():
    plans = json.loads(open(os.environ['PLANS_FILE']).read())
    slots = len(plans[0])
    sim = y.build_env(slots)
    y.support_weight(sim, y.args.weight_support)
    fast_step.install(sim)
    if os.getenv('SKIP_ACC', '1') == '1':
        skip_acceleration(sim)
    env = YamTaskEnv(sim, y)
    domain.select(env, 'train')
    for n, jobs in enumerate(plans):
        if (y.args.out/'stop').exists():
            break
        begin = time.time()
        try:
            count, running = batch(sim, env, jobs)
        except ArithmeticError as e:
            print('ABANDONED', jobs[0]['name'], e, flush=True)
            continue
        save(y.args.out/f'done{WORKER}_{n}.json', dict(count=count, start=begin, end=time.time(), running=running, slots=slots))


if __name__ == '__main__':
    import live_stream
    live_stream.install(sys.modules[__name__], y.args.out, WORKER)
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
