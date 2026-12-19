"""Gated residual screening: final = rule + gate * residual. Causal inputs only (q, v, e at time t)."""
import numpy as np, json, torch, time, sys
from abl3 import Ftr, Fva, T1tr, T1va, K, H, small, large, reversal, stopping, starting, ep_va, va, E, metrics, sp
torch.set_num_threads(2)
fam = np.array([sp["family"][str(x)][-2:] for x in E[va]])
ramp = np.minimum(K + 1, 10)[None, :, None] / 30
def prior(F, e=None): e = F["e"] if e is None else e; return e[:, None] + F["v"][:, None] * ramp
Ytr = T1tr - prior(Ftr)
lo, hi = np.quantile(Ytr.reshape(-1, 12), [.01, .99], 0); sc = np.maximum(hi - lo, .02); mid = (hi + lo) / 2
inp = ["q", "v", "e"]
X = np.concatenate([Ftr[k] for k in inp], 1); xm, xs = X.mean(0), X.std(0) + 1e-6
Xt = torch.tensor((X - xm) / xs, dtype=torch.float32); Yt = torch.tensor((Ytr - mid) / (sc / 2), dtype=torch.float32)
Mid, Sc = torch.tensor(mid, dtype=torch.float32), torch.tensor(sc / 2, dtype=torch.float32)
def mlp(o): return torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, o))
GATE = {"none": None, "scalar": 1, "per_joint": 12, "per_step": 50}
class Net(torch.nn.Module):
    def __init__(s, gate):
        super().__init__(); s.r = mlp(H * 12); s.kind = gate
        if GATE[gate]:
            s.g = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 128), torch.nn.GELU(), torch.nn.Linear(128, GATE[gate]))
    def gate(s, x):
        g = torch.sigmoid(s.g(x))
        return {"scalar": g[:, :, None], "per_joint": g[:, None, :], "per_step": g[:, :, None]}[s.kind]
    def forward(s, x):
        r = s.r(x).view(-1, H, 12) * Sc + Mid        # physical residual (rad)
        if s.kind == "none": return r, None
        g = s.gate(x); assert g.dim() == 3 and g.shape[0] == r.shape[0]
        return r * g, g
def fit(gate, seed, epochs=2):
    torch.manual_seed(seed); net = Net(gate); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    steps = epochs * len(Xt) // 256; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for _ in range(steps):
        b = torch.randint(0, len(Xt), (256,)); out, _ = net(Xt[b])
        loss = (((out - Mid) / Sc - Yt[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()
def predict(net, e=None):
    F = dict(Fva) if e is None else {**Fva, "e": e}
    x = torch.tensor((np.concatenate([F[k] for k in inp], 1) - xm) / xs, dtype=torch.float32)
    with torch.no_grad(): out, g = net(x)
    return out.numpy() + prior(F), (None if g is None else g.numpy())
def per_task(P):
    err = np.abs(P - T1va).mean((1, 2)); h = np.abs(T1va).mean((1, 2))
    return {f: float(1 - err[fam == f].sum() / h[fam == f].sum()) for f in sorted(set(fam))}
rng = np.random.default_rng(5)
res = {}
rule = prior(Fva); res["rule"] = {**metrics(rule), "tasks": per_task(rule)}
for name in ["standard"] + list(GATE):
    runs = []
    for seed in (0, 1):
        t = time.time()
        if name == "standard":   # plain MLP on measured-relative targets, same inputs and budget
            from abl3 import fit as plain
            m = plain(inp, "measured", "shared", 0, epochs=2, seed=seed); runs.append(m); print(name, seed, "skill %+.3f small %+.3f" % (m["skill"], m["small"]), flush=True); continue
        net = fit(name, seed); P, g = predict(net); m = metrics(P); m["tasks"] = per_task(P)
        for d in (.01, .03, .05):   # the previous command is wrong by d: it shifts both the input and the rule
            e2 = Fva["e"] + d * rng.choice([-1, 1], Fva["e"].shape); m[f"cmd_off_{d}"] = metrics(predict(net, e2)[0])["skill"]
        if g is not None:
            gm = g.reshape(len(g), -1).mean(1)
            m["gate"] = {c: [float(np.mean(gm[s])), float(np.percentile(gm[s], 10)), float(np.percentile(gm[s], 90))] for c, s in
                         [("all", slice(None)), ("small", small), ("large", large), ("starting", starting), ("stopping", stopping), ("reversal", reversal)]}
            m["gate_near0_%"] = float(100 * (g < .05).mean()); m["gate_near1_%"] = float(100 * (g > .95).mean())
            if name == "per_step": m["gate_by_step"] = [float(x) for x in g.mean((0, 2))[[0, 4, 9, 24, 49]]]
        runs.append(m); print(name, seed, "%.0fs" % (time.time() - t), "skill %+.3f small %+.3f" % (m["skill"], m["small"]), flush=True)
    res[name] = {"seed_runs": runs}
json.dump(res, open("gated_res.json", "w"), indent=1, default=float)
