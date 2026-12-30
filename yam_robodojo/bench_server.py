"""Compare the current and image-sharing policy calls on saved camera images. Changes nothing."""
import gzip, io, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
import cycle_server as cs, vector_policy, fast_server

runs = Path(sys.argv[1])
cfg = cs.read_config(Path('configs/final_command.yaml'))
policy = cs.Pi05(cfg, cs.CHECKPOINT, True)
cs.params = cs.setup(policy.model)
MB = 2**20


def request(i, t):
    d = json.load(gzip.open(runs/f'branch{i:03}.json.gz', 'rt'))
    row = d['rows'][d['prefix']+t]
    z = np.load(runs/f'branch{i:03}.npz')
    images = {}
    for k in cs.CAM:
        im = Image.open(io.BytesIO(z[f'{t}_{k}'].tobytes())).convert('RGB')
        images[k] = (im.height, im.width, im.tobytes())
    return dict(images=images, state=row['state'], previous_action=row.get('applied_action', row['state']), instruction=d['instruction'], seed=1000*i+t, weights='tuned')


groups = [[request(i, t) for i in (3, 4, 5)] for t in (0, 400, 800, 1200)]
print('BENCH weights_mb', torch.cuda.memory_allocated()//MB, flush=True)
answers = {}
for name, f in (('current', vector_policy.predict_group), ('shared', fast_server.predict_group), ('current', vector_policy.predict_group), ('shared', fast_server.predict_group)):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    f(policy, groups[0], cs.torch_policy_batch, cs.rgb_tensor)
    times, out = [], []
    for g in groups*2:
        s = time.monotonic(); out.append(f(policy, g, cs.torch_policy_batch, cs.rgb_tensor)); times.append(time.monotonic()-s)
    answers[name] = np.array(out)
    print('BENCH', name, 'median_s', round(float(np.median(times)), 3), 'peak_mb', torch.cuda.max_memory_allocated()//MB, 'reserved_mb', torch.cuda.memory_reserved()//MB, flush=True)
print('BENCH largest_action_difference', float(np.abs(answers['current']-answers['shared']).max()), 'allowed 0.002', flush=True)
serial = np.array([[policy.actions(r, samples=4) for r in g] for g in groups])
print('BENCH vs_serial current', float(np.abs(answers['current'][:4]-serial).max()), 'shared', float(np.abs(answers['shared'][:4]-serial).max()), flush=True)
six = groups[1]+groups[2]
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
fast_server.predict_group(policy, six, cs.torch_policy_batch, cs.rgb_tensor)
s = time.monotonic(); y = fast_server.predict_group(policy, six, cs.torch_policy_batch, cs.rgb_tensor)
print('BENCH six_robots_s', round(time.monotonic()-s, 3), 'peak_mb', torch.cuda.max_memory_allocated()//MB, 'difference', float(np.abs(y-np.concatenate([answers['shared'][1], answers['shared'][2]])).max()), flush=True)
