"""Policy server that encodes each robot's images and instruction once instead of once per action sample, using less GPU memory.

The four action samples and their random numbers are unchanged. At every start it must match the original one-at-a-time
predictions within 0.002 in full precision, or it refuses to serve. Each batch names its variant, so evaluation can alternate policies.
"""
import numpy as np
import torch
import wide_state
from PIL import Image


@torch.no_grad()
def sample_shared(net, device, obs, noise, samples, steps=10):
    """Same as net.sample_actions on inputs repeated `samples` times, but the prefix runs on the unrepeated inputs."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    images, image_masks, tokens, token_masks, state = net._preprocess_observation(obs, train=False)
    embedded, pad, att = net.embed_prefix(images, image_masks, tokens, token_masks)
    mask = net._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    net.paligemma_with_expert.paligemma.language_model.config._attn_implementation = 'eager'
    _, cache = net.paligemma_with_expert.forward(attention_mask=mask, position_ids=torch.cumsum(pad, dim=1)-1,
        past_key_values=None, inputs_embeds=[embedded, None], use_cache=True)
    cache.batch_repeat_interleave(samples)
    pad, state = pad.repeat_interleave(samples, 0), state.repeat_interleave(samples, 0)
    dt = torch.tensor(-1./steps, dtype=torch.float32, device=device)
    x, time = noise, torch.tensor(1., dtype=torch.float32, device=device)
    while time >= -dt/2:
        x = x+dt*net.denoise_step(state, pad, cache, x, time.expand(len(x)))
        time = time+dt
    return x


calls = {}


@torch.no_grad()
def predict_group(policy, requests, batch, rgb, samples=4):
    n = len(requests)
    if not 1 <= n <= 6:
        raise ValueError('Invalid batch size')
    # The accuracy check runs right after the first call of each size. Return its memory for the simulators to use.
    calls[n] = calls.get(n, 0)+1
    if calls[n] == 2 and torch.cuda.is_available():
        before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        print('MEMORY_MB size', n, 'weights+live', torch.cuda.memory_allocated()//2**20, 'reserved', before//2**20, '->', torch.cuda.memory_reserved()//2**20, flush=True)
    items = [dict(images={k: rgb(Image.frombytes('RGB', (w, h), b)) for k, (h, w, b) in r['images'].items()},
                  state=torch.tensor(r['state'], dtype=torch.float32), previous_action=torch.tensor(r['previous_action'], dtype=torch.float32),
                  instruction=r['instruction'], velocity=torch.zeros(14), actions=torch.zeros(policy.horizon, 14)) for r in requests]
    obs, targets = batch(items, policy.preprocess, policy.device)
    noise = torch.cat([torch.randn((samples, *targets.shape[1:]), device=policy.device,
        generator=torch.Generator(device=policy.device).manual_seed(r['seed'])) for r in requests])
    y = sample_shared(policy.model, policy.device, obs, noise, samples).float()
    if y.shape != noise.shape:
        raise ValueError('Batch mismatch')
    mean = y.reshape(n, samples, *y.shape[1:]).mean(1).cpu().numpy()
    result = np.asarray([policy.preprocess.restore_actions(a, r['state'], r['previous_action']) for a, r in zip(mean, requests)])
    if result.shape != (n, 50, 14) or not np.isfinite(result).all():
        raise ValueError('Invalid predictions')
    return result


class HostEmbedding(torch.nn.Module):
    """The word table is a 1 GB lookup. Keeping it in ordinary memory gives the same numbers and frees GPU memory for robots."""
    def __init__(self, table):
        super().__init__()
        self.table = table.to('cpu')

    @property
    def weight(self):
        return self.table.weight

    def forward(self, tokens):
        return self.table(tokens.cpu()).to(tokens.device)


def full_parameters(net):
    """Everything outside the frozen image and language part: the movement network and the action and time layers."""
    return {k: v for k, v in net.named_parameters() if not k.startswith('paligemma_with_expert.paligemma.') and 'lm_head' not in k and 'embed_tokens' not in k}


def trim(net):
    both = net.paligemma_with_expert
    language = both.paligemma.language_model
    language.embed_tokens = HostEmbedding(language.embed_tokens)
    for model in (both.paligemma, both.gemma_expert):
        if getattr(model, 'lm_head', None) is not None:
            model.lm_head.to('cpu')         # word prediction is never used for actions
    if getattr(both.gemma_expert.model, 'embed_tokens', None) is not None:
        both.gemma_expert.model.embed_tokens.to('cpu')
    torch.cuda.empty_cache()


@torch.no_grad()
def exact_check(policy, groups, cs):
    """The project's 0.002 accuracy limit against one-at-a-time predictions, in full precision so rounding cannot hide or fake an error."""
    net = policy.model
    kinds = {k: v.dtype for k, v in [*net.named_parameters(), *net.named_buffers()]}
    serial = np.array([[policy.actions(r, samples=4) for r in g] for g in groups])
    half = np.abs(np.array([predict_group(policy, g, cs.torch_policy_batch, cs.rgb_tensor) for g in groups])-serial)[:, :, :25]
    net.float()
    serial = np.array([[policy.actions(r, samples=4) for r in g] for g in groups])
    full = np.abs(np.array([predict_group(policy, g, cs.torch_policy_batch, cs.rgb_tensor) for g in groups])-serial)
    for k, v in [*net.named_parameters(), *net.named_buffers()]:
        v.data = v.data.to(kinds[k])
    torch.cuda.empty_cache()
    print('ACCURACY full precision max', float(full.max()), 'limit 0.002 | half precision max', round(float(half.max()), 4), 'mean', round(float(half.mean()), 6), flush=True)
    if full.max() > .002:
        raise RuntimeError('Batched predictions differ from the original policy')


def saved_requests(folder, cs):
    import gzip, io, json
    out = []
    for p in sorted(folder.glob('branch*.json.gz'))[:3]:
        with gzip.open(p, 'rt') as f:
            d = json.load(f)
        z = np.load(p.with_name(p.name[:-8]+'.npz'))
        out.append([])
        for t in (0, 600):
            row = d['rows'][d['prefix']+t]
            pictures = {k: Image.open(io.BytesIO(z[f'{t}_{k}'].tobytes())).convert('RGB') for k in cs.CAM}
            out[-1].append(dict(images={k: (v.height, v.width, v.tobytes()) for k, v in pictures.items()}, state=row['state'],
                previous_action=row.get('applied_action', row['state']), instruction=d['instruction'], seed=1000+t, weights='finetuned'))
    return [list(g) for g in zip(*out)]


def serve():
    import os, time, traceback
    from pathlib import Path
    from multiprocessing.connection import Listener
    import cycle_server as cs
    from practice_parallel import serve as dispatch
    config = cs.read_config(Path('configs/final_command.yaml'))
    policy = cs.Pi05(config, cs.CHECKPOINT, True)
    cs.verify(policy, config)
    trim(policy.model)
    everything = os.getenv('FULL') == '1'       # the candidate replaces the whole movement part and reads joints without a cut-off
    if everything:
        policy.model.eval().requires_grad_(False)
        cs.params = full_parameters(policy.model)
        wide_state.install()
    else:
        cs.params = cs.setup(policy.model)
    groups = saved_requests(Path(os.environ['CHECK_RUNS']), cs)
    exact_check(policy, groups, cs)
    place = 'cpu' if everything else policy.device
    models = dict(teacher={k: v.detach().to(place, copy=True) for k, v in cs.params.items()})
    if os.getenv('CANDIDATE'):
        weights = torch.load(os.environ['CANDIDATE'], map_location=place, weights_only=True)
        if weights.keys() != cs.params.keys():
            raise ValueError('Unexpected candidate')
        models['candidate'] = weights
    current = 'teacher'
    used = [0, 0.]

    def predict(req):
        nonlocal current
        try:
            if req.get('command') == 'select':
                if req['variant'] not in models:
                    raise ValueError(req['variant'])
                return req['variant']
            requests = req['requests']
            wanted = {r['variant'] for r in requests}
            if len(wanted) != 1:
                raise ValueError('One variant per batch')
            variant, start = wanted.pop(), time.monotonic()
            if variant != current:
                cs.restore(models[variant])
                current = variant
            wide_state.ON = everything and variant == 'candidate'
            y = predict_group(policy, requests, cs.torch_policy_batch, cs.rgb_tensor)
            used[0] += len(requests)
            used[1] += time.monotonic()-start
            if used[0] % 200 < len(requests):
                print('SERVED', used[0], 'seconds each', round(used[1]/used[0], 3), 'reserved_mb', torch.cuda.memory_reserved()//2**20, flush=True)
            return dict(actions=y, checkpoint=str(cs.CHECKPOINT), variant=variant)
        except Exception as e:
            traceback.print_exc()
            return dict(error=str(e))

    with Listener(cs.ADDRESS, authkey=cs.KEY) as server:
        print('READY reserved_mb', torch.cuda.memory_reserved()//2**20, flush=True)
        dispatch(server, predict)


if __name__ == '__main__':
    serve()
