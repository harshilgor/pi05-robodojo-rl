"""Is the image-sharing difference only half-precision rounding? Repeat the comparison in full precision, and measure ordinary batch-size variation. Changes nothing."""
import sys, time
import numpy as np, torch
sys.argv = sys.argv[:2]
src = open(__file__.replace('bench_exact', 'bench_server')).read().split('groups = ')[0]
exec(src)
groups = [[request(i, t) for i in (3, 4, 5)] for t in (0, 400, 800, 1200)]


def run(f, size):
    out = []
    for g in groups:
        out.append(np.concatenate([f(policy, g[i:i+size], cs.torch_policy_batch, cs.rgb_tensor) for i in range(0, 3, size)]))
    return np.array(out)[:, :, :25]                 # the 25 actions the robot executes


def show(name, a, b):
    d = np.abs(a-b)
    print('EXACT', name, 'max', round(float(d.max()), 5), 'p99', round(float(np.quantile(d, .99)), 5), 'mean', round(float(d.mean()), 6), flush=True)


old, new = vector_policy.predict_group, fast_server.predict_group
one, three, share1, share3 = run(old, 1), run(old, 3), run(new, 1), run(new, 3)
show('half  current3 vs current1', three, one)
show('half  shared3  vs current1', share3, one)
show('half  shared1  vs current1', share1, one)
for g in groups:
    for r in g: r['seed'] += 7
show('half  different random numbers', run(old, 3), three)
for g in groups:
    for r in g: r['seed'] -= 7
torch.cuda.empty_cache()
policy.model.float()
one, three, share3 = run(old, 1), run(old, 3), run(new, 3)
show('full  current3 vs current1', three, one)
show('full  shared3  vs current1', share3, one)
print('EXACT peak_mb', torch.cuda.max_memory_allocated()//MB, flush=True)
