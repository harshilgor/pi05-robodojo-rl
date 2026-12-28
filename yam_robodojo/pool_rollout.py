"""One worker of the parallel pool: resident_rollout with cached control reads and an optional sampling profile."""
import collections, json, os, sys, threading, time, traceback
import resident_rollout as rr
import fast_step

WORKER = os.environ['POOL_WORKER']


def sample(path, main):
    """Statistical profile of the simulation thread. Inclusive counts, about 1% overhead."""
    counts, total = collections.Counter(), 0
    while True:
        time.sleep(.05)
        frame, seen = sys._current_frames().get(main), set()
        while frame:
            seen.add(f'{os.path.basename(frame.f_code.co_filename)}:{frame.f_code.co_name}')
            frame = frame.f_back
        counts.update(seen)
        total += 1
        if total % 400 == 0:
            rr_save(path, dict(samples=total, inclusive={k: round(v/total, 4) for k, v in counts.most_common(70)}))


rr_save = rr.save


def save(path, value):
    # Workers share a folder. A shared live.json would race on its temporary file.
    rr_save(path.with_name(f'live{WORKER}.json') if path.name == 'live.json' else path, value)


rr.save = save
build = rr.y.build_env


def build_env(slots):
    sim = build(slots)
    if os.getenv('FAST', '1') == '1':
        fast_step.install(sim)
    return sim


rr.y.build_env = build_env

if __name__ == '__main__':
    import live_stream
    live_stream.install(rr, rr.y.args.out, WORKER)
    if os.getenv('SAMPLE') == '1':
        threading.Thread(target=sample, args=(rr.y.args.out/f'profile{WORKER}.json', threading.get_ident()), daemon=True).start()
    try:
        rr.main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
