"""Train the whole movement part of the policy (about 430 million values) on a few scenes from existing recordings.

The image and language part is frozen, so its output is computed once per example, kept in ordinary memory and reused by every update.
That part is then removed from the GPU. Usage: python expert_fit.py OUTPUT_DIR MINUTES LAYOUTS RUN_DIR...
Writes candidate.pt (all trained values) and fit.json. The original checkpoint is never changed.
"""
import gzip, io, json, math, os, sys, time
from pathlib import Path
import numpy as np
import wide_state
from skill_fit import demo_windows, mixed_windows, run_length

PRECISE = ('close', 'align', 'insert')


def shared_attention(module, query, key, value, attention_mask, scaling, dropout=0., **_):
    """Same result as the original attention, but its eight heads share one copy of the stored images instead of copying them eight times."""
    import torch
    b, heads, n, d = query.shape
    if key.shape[1] != 1 or dropout:
        raise ValueError('Expected one shared key and value head')
    seen = (attention_mask[:, :, :, :key.shape[2]] > -1).expand(b, heads, n, key.shape[2]).reshape(b, 1, heads*n, key.shape[2])
    key, value = key.to(query.dtype), value.to(query.dtype)
    out = torch.nn.functional.scaled_dot_product_attention(query.reshape(b, 1, heads*n, d), key, value, attn_mask=seen, scale=scaling)
    return out.reshape(b, heads, n, d).transpose(1, 2).contiguous(), None


def windows(folders, layouts):
    """(file, tick, weight) from successful scripted attempts and rescues on the chosen training scenes."""
    out, used = [], {}
    for folder in folders:
        for p in sorted(Path(folder).glob('*.json.gz')):
            with gzip.open(p, 'rt') as f:
                d = json.load(f)
            if d['layout'] not in layouts or d['variant'] not in ('demo', 'mix') or not d['stats']['success']:
                continue
            if d['layout'] < 20 or d['rows'][0]['domain']['split'] != 'train':
                raise ValueError(f'Not training data: {p}')
            w = mixed_windows(d)[0] if d['variant'] == 'mix' else demo_windows(d)
            n = len(d['rows'])-1
            out += [(str(p), t, k*(1.5 if d['rows'][min(t+5, n)].get('phase') in PRECISE else 1.)) for t, k in w]
            used.setdefault(d['layout'], []).append(d['name'])
    return out, used


def main():
    import torch
    import cycle_server as cs
    from transformers import DynamicCache
    from fast_server import full_parameters, trim
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from demo_script import fk
    out, minutes, layouts, folders = Path(sys.argv[1]), float(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], sys.argv[4:]
    out.mkdir(parents=True, exist_ok=True)
    skill, used = windows(folders, layouts)
    print('DATA windows', len(skill), 'recordings', used, flush=True)
    if set(used) != set(layouts):
        raise ValueError('A chosen scene has no successful recording')
    config = cs.read_config(Path('configs/final_command.yaml'))
    policy = cs.Pi05(config, cs.CHECKPOINT, True)
    cs.verify(policy, config)
    wide_state.install()
    from openpi.models.tokenizer import PaligemmaTokenizer
    wide_state.check(PaligemmaTokenizer(200))
    wide_state.ON = True
    net, device = policy.model, policy.device
    trim(net)
    net.pretrained_action_projections = None        # an unused spare copy that takes 1.7 GB
    net.eval().requires_grad_(False)
    params = full_parameters(net)
    for v in params.values():
        v.data = v.data.float()             # half precision would round away small updates
    print('TRAINABLE', sum(v.numel() for v in params.values()), 'dtypes', {str(v.dtype) for v in params.values()}, flush=True)
    language = net.paligemma_with_expert.paligemma.language_model
    language.config._attn_implementation = 'eager'
    half = language.layers[0].self_attn.q_proj.weight.dtype
    episodes = {}

    def item(path, t, swap=None):
        """swap: (camera or 'all', other file, other tick) shows the policy a picture from another moment, to see whether it looks."""
        if path not in episodes:
            with gzip.open(path, 'rt') as f:
                d = json.load(f)
            rows = d['rows']
            episodes[path] = dict(instruction=d['instruction'], state=np.array([r['state'] for r in rows], np.float32), images=dict(np.load(path[:-8]+'.npz')),
                who=[r.get('driver', 'script') for r in rows[1:]], phase=[r.get('phase', '') for r in rows], action=np.array([r.get('applied_action', r['state']) for r in rows], np.float32))
        d = episodes[path]
        a = d['action'][t+1:t+51]
        mask = np.arange(50) < run_length(d['who'], t)
        a = np.concatenate([a, np.repeat(a[-1:], 50-len(a), 0)])

        def picture(k):
            e, s = (episodes[swap[1]], swap[2]) if swap and swap[0] in (k, 'all') else (d, t)
            return cs.rgb_tensor(cs.Image.open(io.BytesIO(e['images'][f'{s}_{k}'].tobytes())))
        return dict(images={k: picture(k) for k in cs.CAM}, state=torch.tensor(d['state'][t]), velocity=torch.zeros(14),
                    previous_action=torch.tensor(d['action'][t]), actions=torch.tensor(a), instruction=d['instruction']), mask

    @torch.no_grad()
    def encode(pairs, size=8):
        """Run the frozen part once. Returns one small record per example, in ordinary memory."""
        records = []
        for i in range(0, len(pairs), size):
            part = pairs[i:i+size]
            obs, actions = cs.torch_policy_batch([s for s, _ in part], policy.preprocess, device)
            images, image_masks, tokens, token_masks, state = net._preprocess_observation(obs, train=False)
            keep = int(token_masks.sum(1).max())            # drop padding words that nothing looks at
            embedded, pad, att = net.embed_prefix(images, image_masks, tokens[:, :keep], token_masks[:, :keep])
            _, kv = net.paligemma_with_expert.forward(attention_mask=net._prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                position_ids=torch.cumsum(pad, 1)-1, past_key_values=None, inputs_embeds=[embedded.to(half), None], use_cache=True)
            legacy = kv.to_legacy_cache()
            keys, values = (torch.stack([layer[j] for layer in legacy], 1).to(torch.bfloat16).cpu() for j in (0, 1))
            for b, (_, mask) in enumerate(part):
                n = int(pad[b].sum())
                if not bool(pad[b, :n].all()):
                    raise ValueError('Unexpected padding')
                records.append(dict(k=keys[b, :, :, :n].clone(), v=values[b, :, :, :n].clone(), n=n, state=state[b].cpu(), actions=actions[b].cpu(),
                                    mask=torch.tensor(mask, dtype=torch.float32)))
        return records

    def collate(rows, repeats):
        size = max(r['n'] for r in rows)
        def fill(name):
            x = torch.zeros((len(rows), *rows[0][name].shape[:2], size, rows[0][name].shape[3]), dtype=torch.bfloat16)
            for b, r in enumerate(rows):
                x[b, :, :, :r['n']] = r[name]
            return x.pin_memory().to(device, non_blocking=True)
        k, v = fill('k'), fill('v')
        many = lambda x: x.to(device).repeat_interleave(repeats, 0)
        kv = DynamicCache()
        for layer in range(k.shape[1]):
            kv.update(k[:, layer].repeat_interleave(repeats, 0), v[:, layer].repeat_interleave(repeats, 0), layer)
        pad = torch.arange(size)[None] < torch.tensor([r['n'] for r in rows])[:, None]
        return kv, many(pad), many(torch.stack([r['state'] for r in rows])), many(torch.stack([r['actions'] for r in rows])), many(torch.stack([r['mask'] for r in rows]))

    def loss(rows, repeats, noise=None, time_=None, each_row=False):
        kv, pad, state, target, mask = collate(rows, repeats)
        if noise is None:
            noise, time_ = net.sample_noise(target.shape, device), net.sample_time(len(target), device)
        s = time_[:, None, None]
        with torch.autocast('cuda', torch.bfloat16):
            guess = net.denoise_step(state, pad, kv, s*noise+(1-s)*target, time_)
        each = ((guess.float()-(noise-target))[:, :, :14]**2).mean(2)
        each = (each*mask).sum(1)/mask.sum(1)
        return each.reshape(len(rows), repeats).mean(1) if each_row else each.mean()

    @torch.no_grad()
    def score(rows, seed=302, size=16):
        """Same noise every time, so values are comparable."""
        torch.manual_seed(seed)
        return np.concatenate([loss(rows[i:i+size], 4, each_row=True).cpu().numpy() for i in range(0, len(rows), size)])

    @torch.no_grad()
    def miss(rows, metas, samples=4):
        """How far the fingertip ends up from the demonstration, in millimetres, over the 25 actions the robot would execute."""
        errors = []
        for i in range(0, len(rows), 8):
            part = rows[i:i+8]
            kv, pad, state, target, _ = collate(part, samples)
            torch.manual_seed(5)
            x, now, dt = net.sample_noise(target.shape, device), 1., -.1
            with torch.autocast('cuda', torch.bfloat16):
                for _ in range(10):
                    x = x+dt*net.denoise_step(state, pad, kv, x, torch.full((len(x),), now, device=device)).float()
                    now += dt
            mean = x.reshape(len(part), samples, *x.shape[1:]).mean(1).cpu().numpy()
            for p, (path, t, _) in zip(mean, metas[i:i+8]):
                d = episodes[path]
                a = policy.preprocess.restore_actions(p, d['state'][t], d['action'][t])
                last = min(t+25, len(d['action'])-1)
                errors.append(max(1000*np.linalg.norm(fk(a[last-t-1][c], side)[0]-fk(d['action'][last][c], side)[0]) for side, c in ((0, slice(0, 6)), (1, slice(7, 13)))))
        return errors

    def misses(rows, metas):
        by = {}
        for e, (path, t, _) in zip(miss(rows, metas), metas):
            by.setdefault(episodes[path]['phase'][min(t+5, len(episodes[path]['phase'])-1)], []).append(e)
        return {k: round(float(np.median(v)), 1) for k, v in by.items()}

    begin = time.time()
    rng = np.random.default_rng(37)
    pairs = [item(p, t) for p, t, _ in skill]
    # The cached route must give the same training loss as the original code on the same example, noise and time.
    first = encode(pairs[:1])
    from transformers.models.gemma import modeling_gemma
    plain = modeling_gemma.eager_attention_forward
    with torch.no_grad():
        obs, target = cs.torch_policy_batch([pairs[0][0]], policy.preprocess, device)
        noise, time_ = net.sample_noise(target.shape, device), net.sample_time(1, device)
        real_step = net._preprocess_observation
        net._preprocess_observation = lambda o, train=True: real_step(o, train=False)       # same pictures, without random changes
        with torch.autocast('cuda', torch.bfloat16):
            original = net(obs, target, noise=noise, time=time_)[:, :, :14].float().mean()
        net._preprocess_observation = real_step
        modeling_gemma.eager_attention_forward = shared_attention
        gap = abs(float(loss([dict(first[0], mask=torch.ones(50))], 1, noise, time_)-original))/float(original)
    print('LOSS CHECK relative gap to the original training loss', round(gap, 4), flush=True)
    if gap > .05:
        raise RuntimeError('Cached training loss differs from the original')
    # The frozen part is encoded with the original attention, and training uses the lighter one.
    modeling_gemma.eager_attention_forward = plain
    data = encode(pairs)
    probe = [int(k) for k in np.linspace(0, len(skill)-1, 48, dtype=int)]
    other = [skill[(k+len(skill)//2) % len(skill)] for k in probe]
    looks = {cam: encode([item(*skill[k][:2], swap=(cam, o[0], o[1])) for k, o in zip(probe, other)]) for cam in (*cs.CAM, 'all')}
    train, held = cs.load_pi05_dataset(config, split='train'), cs.load_pi05_dataset(config, split='validation')
    full = np.ones(50, bool)
    real = []
    for k in rng.choice(train.full_windows, int(os.getenv('REAL', '240')), replace=False):
        real.append((train[int(k)], full))
    real = encode(real)
    index = np.linspace(0, len(held)-1, 100, dtype=int)
    families = [held.episodes[held.samples[int(i)][0]]['task_family'] for i in index]
    kept = encode([(held[int(i)], full) for i in index])
    train.close()
    held.close()
    del pairs
    both = net.paligemma_with_expert
    both.paligemma.to('meta')               # never needed again in this process
    torch.cuda.empty_cache()
    print('ENCODED', len(data)+len(real)+len(kept)+4*len(probe), 'examples in', round(time.time()-begin), 's, GPU MB left in use', torch.cuda.memory_allocated()//2**20, flush=True)

    modeling_gemma.eager_attention_forward = shared_attention

    def report():
        by = {}
        for f, v in zip(families, score(kept)):
            by.setdefault(f, []).append(float(v))
        base = float(score([data[k] for k in probe]).mean())
        return dict(retention={k: float(np.mean(v)) for k, v in by.items()}, skill=base, miss_mm=misses([data[k] for k in probe], [skill[k] for k in probe]),
                    wrong_picture={cam: round(float(score(r).mean())/base-1, 3) for cam, r in looks.items()})
    before = report()
    print('BEFORE', json.dumps(before), flush=True)
    for v in params.values():
        v.requires_grad_(True)
    peak = float(os.getenv('LR', '5e-5'))
    opt = torch.optim.AdamW(params.values(), lr=peak, weight_decay=1e-4, betas=(.9, .95), fused=True)
    average = {k: v.detach().clone() for k, v in params.items()}
    weight = np.array([w for *_, w in skill])
    weight /= weight.sum()
    begin, history, marks, step, total, batch, many = time.time(), [], [], 0, minutes*60, int(os.getenv('BATCH', '16')), 4
    while time.time()-begin < total:
        part = (time.time()-begin)/total
        for g in opt.param_groups:
            g['lr'] = peak*min(1, (step+1)/100)*(.05+.95*.5*(1+math.cos(math.pi*part)))
        rows = [data[k] for k in rng.choice(len(data), batch*3//4, p=weight)]+[real[k] for k in rng.integers(len(real), size=batch//4)]
        value = loss(rows, many)
        opt.zero_grad(set_to_none=True)
        value.backward()
        if step == 0:
            missing = [k for k, v in params.items() if v.grad is None]
            if missing:
                raise RuntimeError(f'Not trained: {missing[:5]}')
        torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        with torch.no_grad():
            keep = min(.995, step/(step+10))
            torch._foreach_lerp_(list(average.values()), [v.detach() for v in params.values()], 1-keep)
        history.append(value.detach())
        if step in (20, 100):
            print('SPEED', round((time.time()-begin)/step, 3), 's per update of', batch, 'examples, peak_mb', torch.cuda.max_memory_allocated()//2**20, flush=True)
        if step % 250 == 0:
            recent = float(torch.stack(history[-100:]).mean())
            marks.append(dict(step=step, minutes=round((time.time()-begin)/60, 1), train=recent, unseen_demos=None))
            print('TRAIN', marks[-1], flush=True)
            cs.save(out/'progress.json', marks)
    for v in params.values():
        v.requires_grad_(False)
    opt = None
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(average[k])
    if not all(bool(torch.isfinite(v).all()) for v in params.values()):
        raise ValueError('Nonfinite')
    torch.save({k: v.cpu() for k, v in average.items()}, out/'candidate.pt')
    after = report()
    print('AFTER', json.dumps(after), flush=True)
    worst = max(after['retention'][k]/v for k, v in before['retention'].items())
    cs.save(out/'fit.json', dict(layouts=layouts, recordings=used, windows=len(skill), updates=step, batch=batch, minutes=minutes, before=before, after=after,
                                 worst_retention_ratio=worst, marks=marks))
    print('DONE updates', step, 'examples', step*batch, 'worst retention ratio', round(worst, 3), flush=True)


if __name__ == '__main__':
    main()
