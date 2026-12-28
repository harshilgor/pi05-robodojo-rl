"""Tiny live log for the dashboard. Reuses values and JPEGs the collector already made: no rendering, GPU or scoring here."""
import json, os, time

EVERY = 5       # keep one tick in five


def install(rr, root, worker):
    out = (root/f'stream{worker}.jsonl').open('a')
    batch, measured, observe, jpeg, score, original_score = rr.batch, rr.y.measured_state, rr.observe, rr.jpeg, rr.score, rr.score
    state = dict(sim=None, grip={}, calls=0, finished=0, jobs=[])

    def write(**row):
        out.write(json.dumps(row, separators=(',', ':'))+'\n')

    def safe(fn):
        # A dashboard problem must never stop data collection.
        def call(*a):
            try:
                fn(*a)
            except Exception as e:
                if not state.get('warned'):
                    state['warned'] = True
                    print('live_stream disabled part:', repr(e), flush=True)
        return call

    def new_batch(sim, env, jobs):
        state.update(sim=sim, calls=0, finished=0, jobs=jobs)
        safe(lambda: (write(k='start', utc=time.time(), jobs=jobs), out.flush()))()
        return batch(sim, env, jobs)

    def new_measured(sim, slot=0):
        value = measured(sim, slot)
        state['grip'][slot] = [round(float(v), 3) for v in value]
        return value

    @safe
    def log_pose(sim, slot, seen, family):
        t = int(sim.take_action_cnt[slot])
        if t % EVERY:
            return
        short = lambda v: [round(float(x), 4) for x in v]
        write(k='f', s=slot, t=t, y=family, h=[short(h) for h in seen['hands']], q=state['grip'].get(slot, [0]*14),
              o={k: short(v) for k, v in seen['objects'].items()}, i=seen['events'].get('inserted', []))
        if t % 25 == 0:
            state['calls'] = 0
            out.flush()

    def new_observe(sim, family, labels, slot=0):
        seen = observe(sim, family, labels, slot)
        log_pose(sim, slot, seen, family)
        return seen

    @safe
    def keep_image(data):
        n, state['calls'] = state['calls'], state['calls']+1
        active = [i for i in range(len(state['jobs'])) if not state['sim'].end_flag[i]]
        if n % 3 == 0 and n//3 < len(active):       # the overhead camera comes first
            path = root/f'cam{worker}_{active[n//3]}.jpg'
            tmp = path.with_suffix('.tmp')
            tmp.write_bytes(data.tobytes() if hasattr(data, 'tobytes') else bytes(data))
            tmp.replace(path)

    def new_jpeg(image):
        data = jpeg(image)
        keep_image(data)
        return data

    def new_score(rows, *a):
        stats = score(rows, *a)
        i, state['finished'] = state['finished'], state['finished']+1
        safe(lambda: (write(k='end', s=i, utc=time.time(), net=round(stats['net'], 5), success=stats['success'], steps=stats['steps'],
                            reason=stats['reason']), out.flush()))()
        return stats

    rr.batch, rr.y.measured_state, rr.observe, rr.jpeg, rr.score = new_batch, new_measured, new_observe, new_jpeg, new_score
    return out
