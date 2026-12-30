"""Train the action expert on scripted successes, rewarded practice and the original real demonstrations.

The frozen image-language part runs once per example, then the trainable part learns from several noise levels of the same example.
Usage: python skill_fit.py OUTPUT_DIR MINUTES RUN_DIR...   Writes candidate.pt and fit.json. Never changes the original checkpoint.
"""
import gzip, io, json, math, os, sys, time
from pathlib import Path
import numpy as np
from reward_progress import positive, score

HARD = ('close', 'align', 'insert', 'release', 'pull')       # short, precise phases get twice the attention


def demo_windows(d):
    """(tick, weight) for a successful scripted episode. Unsuccessful ones teach nothing here."""
    if not d['stats']['success']:
        return []
    rows = d['rows']
    return [(t, 2. if rows[min(t+5, len(rows)-1)].get('phase') in HARD else 1.) for t in range(0, len(rows)-26, 10)]


def run_length(who, t):
    """How many steps from t have the same driver, up to 50."""
    n = 1
    while n < 50 and t+n < len(who) and who[t+n] == who[t]:
        n += 1
    return n


def mixed_windows(d):
    """Split an attempt that the policy and the script shared. Returns (tick, weight) for the script and (tick, progress) for the policy.

    Script windows teach recovery, so the first moments after each takeover count more. They are used only if the attempt succeeded.
    """
    rows = d['rows']
    who = [r.get('driver') for r in rows[1:]]       # who[t] acted at tick t
    script, policy, since = [], [], 0
    for t in range(len(who)):
        since = since+1 if t and who[t] == who[t-1] else 0
        if who[t] == 'script' and d['stats']['success'] and (t % 10 == 0 or t % 25 == 0) and run_length(who, t) >= 25:
            fresh = since < 75 and since < t
            script.append((t, (2. if rows[min(t+5, len(who))].get('phase') in HARD else 1.)*(1.5 if fresh else 1.)))
    for c in positive(score(rows)):
        if set(who[c['t']:c['t']+25]) == {'policy'}:
            policy.append((c['t'], c['immediate']))     # later progress may be the script's, so only the window itself counts
    return script, policy


def practice_windows(group):
    """Reward-weighted choice: keep windows that made real progress and beat the other attempts at the same scene and noise."""
    useful = [{c['t']: c['utility'] for c in positive(s)} for _, s in group]
    out = []
    for (path, s), mine in zip(group, useful):
        for t, u in mine.items():
            edge = u-float(np.median([v.get(t, 0.) for v in useful]))
            if s['success'] or (edge >= 0 and len(group) > 1):
                out.append((path, t, min(10., math.exp(min(2., edge/.025))*(2 if s['success'] else 1))))
    return out


def gather(folders):
    demos, tested, practice, groups, shared, counts = [], [], [], {}, [], dict(demos=0, practice=0, recoveries=0, unrecovered=0)
    for folder in folders:
        for p in sorted(Path(folder).glob('*.json.gz')):
            with gzip.open(p, 'rt') as f:
                d = json.load(f)
            if d['layout'] < 20 or d['rows'][0]['domain']['split'] != 'train' or d['variant'] not in ('demo', 'teacher', 'mix'):
                raise ValueError(f'Not training data: {p}')
            if d['variant'] == 'mix':
                script, policy = mixed_windows(d)
                counts['recoveries' if script else 'unrecovered'] += 1
                (tested if d['layout'] % 10 == 9 else demos).extend((str(p), t, k) for t, k in script)
                shared.extend((str(p), t, u) for t, u in policy)
            elif d['variant'] == 'demo':
                w = [(str(p), t, k) for t, k in demo_windows(d)]
                counts['demos'] += bool(w)
                (tested if d['layout'] % 10 == 9 else demos).extend(w)      # every tenth scene only measures progress
            else:
                counts['practice'] += 1
                groups.setdefault((str(folder), d['layout'], d['seed']), []).append((str(p), score(d['rows'], d['prefix'])))
    for g in groups.values():
        practice.extend(practice_windows(g))
    if shared:
        usual = float(np.median([u for *_, u in shared]))
        practice.extend((p, t, min(7.4, math.exp(min(2., (u-usual)/.025)))) for p, t, u in shared if u >= usual)
    return demos, tested, practice, dict(counts, demo_windows=len(demos), test_windows=len(tested), practice_windows=len(practice))


def main():
    import torch
    import cycle_server as cs
    from fast_server import trim
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    out, minutes, folders = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    demos, tested, practice, counts = gather(folders)
    print('DATA', counts, flush=True)
    if not demos:
        raise ValueError('No successful demonstrations')
    config = cs.read_config(Path('configs/final_command.yaml'))
    policy = cs.Pi05(config, cs.CHECKPOINT, True)
    cs.verify(policy, config)
    net, device = policy.model, policy.device
    trim(net)
    params = cs.params = cs.setup(net)
    real, held = cs.load_pi05_dataset(config, split='train'), cs.load_pi05_dataset(config, split='validation')
    cache = {}

    def episode(path):
        if path not in cache:
            with gzip.open(path, 'rt') as f:
                d = json.load(f)
            cache[path] = dict(prefix=d['prefix'], instruction=d['instruction'], state=np.array([r['state'] for r in d['rows']], np.float32),
                who=[r.get('driver', 'script' if d['variant'] == 'demo' else 'policy') for r in d['rows'][1:]],
                action=np.array([r.get('applied_action', r['state']) for r in d['rows']], np.float32), images=dict(np.load(path[:-8]+'.npz')))
        return cache[path]

    def item(path, t):
        d = episode(path)
        j = d['prefix']+t
        a = d['action'][j+1:j+51]
        mask = np.arange(50) < (run_length(d['who'], j) if d['who'][j] == 'script' else 25)     # practice was only judged on 25 actions
        a = np.concatenate([a, np.repeat(a[-1:], 50-len(a), 0)])
        return dict(images={k: cs.rgb_tensor(cs.Image.open(io.BytesIO(d['images'][f'{t}_{k}'].tobytes()))) for k in cs.CAM},
            state=torch.tensor(d['state'][j]), velocity=torch.zeros(14), previous_action=torch.tensor(d['action'][j]),
            actions=torch.tensor(a), instruction=d['instruction']), mask

    def loss(samples, masks, weights, repeats, check=False):
        obs, actions = cs.torch_policy_batch(samples, policy.preprocess, device)
        n = len(samples)
        noise, time_ = net.sample_noise((n*repeats, *actions.shape[1:]), device), net.sample_time(n*repeats, device)
        state_rng = torch.cuda.get_rng_state()
        with torch.no_grad():
            images, image_masks, tokens, token_masks, state = net._preprocess_observation(obs, train=True)
            embedded, pad, att = net.embed_prefix(images, image_masks, tokens, token_masks)
            half = net.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            net.paligemma_with_expert.paligemma.language_model.config._attn_implementation = 'eager'
            _, kv = net.paligemma_with_expert.forward(attention_mask=net._prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                position_ids=torch.cumsum(pad, 1)-1, past_key_values=None, inputs_embeds=[embedded.to(half), None], use_cache=True)
            kv.batch_repeat_interleave(repeats)
        many = lambda x: x.repeat_interleave(repeats, 0)
        target, s = many(actions), time_[:, None, None]
        guess = net.denoise_step(many(state), many(pad), kv, s*noise+(1-s)*target, time_)
        each = ((guess-(noise-target))[:, :, :14].float()**2).mean(2)
        m, w = many(torch.tensor(np.array(masks), device=device, dtype=torch.float32)), many(torch.tensor(weights, device=device, dtype=torch.float32))
        value = ((each*m).sum(1)/m.sum(1)*w).sum()/w.sum()
        if check:
            torch.cuda.set_rng_state(state_rng)
            original = net(obs, actions, noise=noise, time=time_)[:, :, :14].float().mean(2)
            gap = float((original-each).abs().max()/original.abs().mean())
            print('LOSS CHECK relative gap to the original training loss', round(gap, 4), flush=True)
            if gap > .05:
                raise RuntimeError('Cached training loss differs from the original')
        return value

    full = np.ones(50, bool)

    @torch.no_grad()
    def average(rows, seed=302):
        """Same examples and noise every time, so values are comparable."""
        torch.manual_seed(seed)
        return [float(loss([s], [m], [1.], 4)) for s, m in rows]

    def retention():
        by = {}
        index = np.linspace(0, len(held)-1, 100, dtype=int)
        for i, v in zip(index, average([(held[i], full) for i in index])):
            by.setdefault(held.episodes[held.samples[i][0]]['task_family'], []).append(v)
        return {k: float(np.mean(v)) for k, v in by.items()}
    rng = np.random.default_rng(37)
    check_rows = [item(p, t) for p, t, _ in (tested[k] for k in np.linspace(0, len(tested)-1, 40, dtype=int))] if tested else []
    with torch.no_grad():
        loss([item(*demos[0][:2])[0]], [full], [1.], 1, check=True)
    before = retention()
    if os.getenv('WARM'):           # continue from the last candidate. Retention is still judged against the original
        warm = torch.load(os.environ['WARM'], map_location=device, weights_only=True)
        if warm.keys() != params.keys():
            raise ValueError('Unexpected starting weights')
        cs.restore(warm)
        print('WARM START', os.environ['WARM'], flush=True)
    start_demo = float(np.mean(average(check_rows))) if check_rows else None
    print('START retention', round(float(np.mean(list(before.values()))), 4), 'unseen demos', start_demo, flush=True)
    for v in params.values():
        v.requires_grad_(True)
    peak = float(os.getenv('LR', '1e-4'))
    opt = torch.optim.AdamW(params.values(), lr=peak, weight_decay=.001, betas=(.9, .95))
    average_weights = {k: v.detach().clone() for k, v in params.items()}
    weight = np.array([w for *_, w in demos])
    weight /= weight.sum()
    begin, history, marks, step, total = time.time(), [], [], 0, minutes*60
    while time.time()-begin < total:
        part = (time.time()-begin)/total
        for g in opt.param_groups:
            g['lr'] = peak*min(1, (step+1)/50)*(.05+.95*.5*(1+math.cos(math.pi*part)))
        rows, masks, weights = [], [], []
        for k in range(8):
            if k < 4 or (k < 5 and not practice):
                p, t, _ = demos[rng.choice(len(demos), p=weight)]
                (s, m), w = item(p, t), 1.
            elif k < 5:
                p, t, w = practice[rng.integers(len(practice))]
                s, m = item(p, t)
                w = min(1., w/7.4)          # practice never outweighs a real success
            else:
                s, m, w = real[int(rng.integers(real.full_windows))], full, 1.
            rows.append(s); masks.append(m); weights.append(w)
        value = loss(rows, masks, weights, 4)
        opt.zero_grad(set_to_none=True)
        value.backward()
        if step == 0 and any(v.grad is None for v in params.values()):
            raise RuntimeError('Detached adapter')
        torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        with torch.no_grad():
            keep = min(.99, step/(step+10))
            for k, v in params.items():
                average_weights[k].lerp_(v.detach().to(average_weights[k].dtype), 1-keep)
        history.append(float(value.detach()))
        if step == 20:
            print('SPEED', round((time.time()-begin)/20, 2), 's per update, peak_mb', torch.cuda.max_memory_allocated()//2**20, flush=True)
        if step % 100 == 0:
            unseen = float(np.mean(average(check_rows))) if check_rows else None
            marks.append(dict(step=step, minutes=round((time.time()-begin)/60, 1), train=float(np.mean(history[-100:])), unseen_demos=unseen))
            print('TRAIN', marks[-1], flush=True)
            cs.save(out/'progress.json', marks)
            torch.save({k: v.cpu() for k, v in average_weights.items()}, out/'partial.pt')
    for v in params.values():
        v.requires_grad_(False)
    cs.restore(average_weights)
    after = retention()
    passed = len(before) == 10 and all(after[k] <= 1.10*v for k, v in before.items())
    end_demo = float(np.mean(average(check_rows))) if check_rows else None
    if not all(torch.isfinite(v).all() for v in average_weights.values()):
        raise ValueError('Nonfinite')
    torch.save({k: v.cpu() for k, v in average_weights.items()}, out/'candidate.pt')
    cs.save(out/'fit.json', dict(counts=counts, updates=step, before=before, after=after, retention=passed, unseen_demos=[start_demo, end_demo], marks=marks, loss=history))
    print('DONE updates', step, 'retention', passed, 'unseen demos', start_demo, '->', end_demo, flush=True)
    real.close()
    held.close()


if __name__ == '__main__':
    main()
