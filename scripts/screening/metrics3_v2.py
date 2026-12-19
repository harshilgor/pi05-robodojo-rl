"""python metrics3.py OUT.json control.npz other.npz ...  (first file is the reference for paired differences)
All errors in physical units: joints in rad, hand in mm, grippers 0-1. Skill = 1 - error / error of holding still.
Model modes: single = first sample (what the robot would run), expected = average error of the 8 samples,
mean_traj = error of the averaged trajectory."""
import sys, json, numpy as np
from fk import fk
J = np.array([*range(6), *range(7, 13)]); G = [6, 13]; STEPS = [0, 4, 9, 24, 49]; K = np.arange(50)
files = sys.argv[2:]; Z = [np.load(f) for f in files]; N = [f.split("/")[-1][:-4] for f in files]
z0 = Z[0]; q, y, v, a = (z0["validation_" + k].astype("f8") for k in "qyva"); t, ep = z0["validation_t"], z0["validation_e"]
for z in Z: assert np.allclose(z["validation_y"], y) and np.array_equal(z["validation_e"], ep)
n = len(q); Y = (y - q[:, None])[..., J]; E = (a - q)[:, J]
ramp = np.minimum(K + 1, 10)[None, :, None] / 30
base = {"hold": np.repeat(q[:, None], 50, 1), "repeat_command": np.repeat(a[:, None], 50, 1)}
cv = np.repeat(q[:, None], 50, 1).copy(); cv[..., J] += v[:, None, J] * ramp; base["constant_velocity"] = cv
rv = np.repeat(a[:, None], 50, 1).copy(); rv[..., J] += v[:, None, J] * ramp; base["repeat_command+velocity"] = rv
def ee(rows):  # (m,14) -> (m,2,3) in metres
    return np.array([[fk(r[:6])[:3, 3], fk(r[7:13])[:3, 3]] for r in rows])
EE = {s: ee(y[:, s]) for s in (9, 49)}; EE0 = ee(q)
def window_metrics(P):  # P: (n,50,14) predicted absolute commands
    D = (P - q[:, None])[..., J]; err = np.abs(D - Y); r = {"mae": err.mean((1, 2)), "hold": np.abs(Y).mean((1, 2)), "se": ((D - Y) ** 2).mean((1, 2))}
    for s in STEPS: r[f"mae_step{s+1}"] = err[:, s].mean(1); r[f"hold_step{s+1}"] = np.abs(Y[:, s]).mean(1)
    r["mae_left"], r["mae_right"] = err[..., :6].mean((1, 2)), err[..., 6:].mean((1, 2))
    r["hold_left"], r["hold_right"] = np.abs(Y[..., :6]).mean((1, 2)), np.abs(Y[..., 6:]).mean((1, 2))
    for j in range(12): r[f"mae_j{j}"] = err[..., j].mean(1); r[f"hold_j{j}"] = np.abs(Y[..., j]).mean(1)
    f1, f2 = D.reshape(n, -1), Y.reshape(n, -1); r["cos"] = (f1 * f2).sum(1) / np.maximum(np.linalg.norm(f1, axis=1) * np.linalg.norm(f2, axis=1), 1e-9)
    C, Ct = D - E[:, None], Y - E[:, None]; big = np.abs(Ct[:, [9, 24, 49]]) > .05   # direction of the command change
    r["dir_num"] = ((np.sign(C[:, [9, 24, 49]]) == np.sign(Ct[:, [9, 24, 49]])) & big).sum((1, 2)); r["dir_den"] = big.sum((1, 2)).astype(float)
    for s in (9, 49):
        r[f"hand_mm_step{s+1}"] = 1000 * np.linalg.norm(ee(P[:, s]) - EE[s], axis=-1).mean(1); r[f"hand_hold_step{s+1}"] = 1000 * np.linalg.norm(EE[s] - EE0, axis=-1).mean(1)
    g, gy = P[..., G], y[..., G]; r["grip"] = np.abs(g - gy).mean((1, 2)); r["grip_hold"] = np.abs(gy - q[:, None, G]).mean((1, 2))
    sw = (gy[:, 0] > .5) != (gy[:, -1] > .5); r["switch_num"] = (((g[:, -1] > .5) == (gy[:, -1] > .5)) & sw).sum(1); r["switch_den"] = sw.sum(1).astype(float)
    return r
def average(rs): return {k: np.mean([r[k] for r in rs], 0) for k in rs[0]}
def summary(r, i):
    s = lambda k: r[k][i].sum(); out = {"joint_mae_rad": s("mae") / len(i), "joint_rmse_rad": float(np.sqrt(s("se") / len(i))), "skill": 1 - s("mae") / s("hold")}
    for st in STEPS: out[f"mae_step{st+1}"] = s(f"mae_step{st+1}") / len(i); out[f"skill_step{st+1}"] = 1 - s(f"mae_step{st+1}") / s(f"hold_step{st+1}")
    for arm in ("left", "right"): out[f"skill_{arm}"] = 1 - s(f"mae_{arm}") / s(f"hold_{arm}")
    for j in range(12): out[f"skill_j{j}"] = 1 - s(f"mae_j{j}") / s(f"hold_j{j}")
    out["cosine"] = r["cos"][i].mean(); out["direction"] = s("dir_num") / max(s("dir_den"), 1)
    for st in (10, 50): out[f"hand_mm_step{st}"] = s(f"hand_mm_step{st}") / len(i); out[f"hand_skill_step{st}"] = 1 - s(f"hand_mm_step{st}") / s(f"hand_hold_step{st}")
    out["grip_mae"] = s("grip") / len(i); out["grip_skill"] = 1 - s("grip") / s("grip_hold"); out["grip_switch"] = s("switch_num") / max(s("switch_den"), 1)
    return out
# subsets
hold_err = np.abs(Y).mean((1, 2)); qt = np.quantile(hold_err, [.25, .5, .75]); speed = np.abs(v[:, J]).max(1)
fut = Y[:, 9] - E
SUB = {"all": np.arange(n)}
for b, nm in enumerate(["movement_q1_smallest", "movement_q2", "movement_q3", "movement_q4_largest"]): SUB[nm] = np.flatnonzero(np.digitize(hold_err, qt) == b)
SUB["holding"] = np.flatnonzero((speed < .05) & (hold_err <= qt[0])); SUB["precision"] = np.flatnonzero((speed >= .05) & (hold_err <= qt[0]))
SUB["starting"] = np.flatnonzero((speed < .05) & (hold_err >= qt[1])); SUB["stopping"] = np.flatnonzero((speed > .3) & (hold_err <= qt[1]))
SUB["reversal"] = np.flatnonzero(((np.sign(v[:, J]) * np.sign(fut) < 0) & (np.abs(v[:, J]) > .2) & (np.abs(fut) > .02)).any(1))
gy = y[..., G]; SUB["gripper_transition"] = np.flatnonzero(((gy[:, 0] > .5) != (gy[:, -1] > .5)).any(1))
for u in np.unique(t): SUB["task_" + str(u)] = np.flatnonzero(t == u)
# rows: baselines + models in three modes
R = {nm: window_metrics(P) for nm, P in base.items()}
for nm, z in zip(N, Z):
    P = z["validation_p"].astype("f8"); R[nm + " | single"] = window_metrics(P[:, 0])
    R[nm + " | expected"] = average([window_metrics(P[:, k]) for k in range(P.shape[1])])
    for k in (2, 4): R[nm + f" | mean_of_{k}"] = window_metrics(P[:, :k].mean(1))
    R[nm + " | mean_traj"] = window_metrics(P.mean(1))
# paired differences vs the first model, resampling whole episodes within each task
rng = np.random.default_rng(0); groups = [[np.flatnonzero(ep == e) for e in np.unique(ep[t == u])] for u in np.unique(t)]
boots = [np.concatenate([np.concatenate([g[j] for j in rng.integers(len(g), size=len(g))]) for g in groups]) for _ in range(1000)]
def paired(ra, rb, sub):
    m = np.isin(np.arange(n), sub); out = {}
    for k in ("skill", "joint_mae_rad", "direction", "hand_mm_step50"):
        d = [summary(rb, b[m[b]])[k] - summary(ra, b[m[b]])[k] for b in boots if m[b].sum() > 3]
        out[k] = [summary(rb, sub)[k] - summary(ra, sub)[k], *np.quantile(d, [.025, .975])]
    return out
res = {"names": N, "n_windows": n, "subsets": {k: len(v) for k, v in SUB.items()}, "summary": {}, "paired_vs_" + N[0]: {}, "train": {}, "shortcuts": {}}
for row, r in R.items(): res["summary"][row] = {k: summary(r, i) for k, i in SUB.items() if len(i)}
ref = R[N[0] + " | expected"]
for nm in N[1:] + list(base):
    rb = R[nm if nm in base else nm + " | expected"]; res["paired_vs_" + N[0]][nm] = {k: paired(ref, rb, SUB[k]) for k in ("all", "movement_q1_smallest", "movement_q4_largest", "precision", "holding", "starting", "stopping", "reversal", "task_35") if k in SUB and len(SUB[k]) > 3}
# train / validation gap (expected error)
for nm, z in zip(N, Z):
    P, yt, qt_ = z["train_p"].astype("f8"), z["train_y"].astype("f8"), z["train_q"].astype("f8")
    Yt = (yt - qt_[:, None])[..., J]; mae = np.mean([np.abs((P[:, k] - qt_[:, None])[..., J] - Yt).mean() for k in range(P.shape[1])])
    res["train"][nm] = {"train_skill": 1 - mae / np.abs(Yt).mean(), "validation_skill": res["summary"][nm + " | expected"]["all"]["skill"]}
# shortcut tests: compare with the same model's first 4 samples
for nm, z in zip(N, Z):
    tests = [k for k in z.files if k.startswith("test_")]
    if not tests: continue
    clean = average([window_metrics(z["validation_p"][:, k].astype("f8")) for k in range(4)]); cs = summary(clean, SUB["all"])
    res["shortcuts"][nm] = {"clean": {k: cs[k] for k in ("joint_mae_rad", "skill", "direction")}}
    for k in tests:
        r = average([window_metrics(z[k][:, j].astype("f8")) for j in range(4)]); s = summary(r, SUB["all"])
        res["shortcuts"][nm][k[5:]] = {"joint_mae_rad": s["joint_mae_rad"], "skill": s["skill"], "direction": s["direction"], "error_change_%": 100 * (s["joint_mae_rad"] / cs["joint_mae_rad"] - 1)}
json.dump(res, open(sys.argv[1], "w"), indent=1, default=float)
# short printout
print("windows", n, "subsets", res["subsets"])
keys = ["all", "movement_q1_smallest", "movement_q4_largest", "holding", "precision", "starting", "stopping", "reversal", "gripper_transition", "task_35"]
print("%-40s" % "skill vs hold (joint MAE rad for all)", *["%10s" % k[:10] for k in keys])
for row in res["summary"]:
    S = res["summary"][row]; print("%-40s" % row[:40], *["%10s" % ("%+.3f" % S[k]["skill"] if k in S else "-") for k in keys], " mae %.4f rmse %.4f dir %.2f hand50 %.0fmm grip %.3f" % (S["all"]["joint_mae_rad"], S["all"]["joint_rmse_rad"], S["all"]["direction"], S["all"]["hand_mm_step50"], S["all"]["grip_mae"]))
print("paired skill difference vs", N[0], "(expected error), 95% by episode:")
for nm, d in res["paired_vs_" + N[0]].items(): print("  %-26s" % nm, *["%s %+.3f [%+.3f,%+.3f]" % (k[:12], *v["skill"]) for k, v in d.items()])
print("train vs validation skill:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in res["train"].items()})
for nm, d in res["shortcuts"].items(): print("shortcuts", nm, {k: round(v.get("error_change_%", 0), 1) for k, v in d.items()})
# Previous-command error for models that measure targets from it: that command is only added to the output,
# so a wrong command shifts every predicted joint by exactly that amount (computed here instead of on the GPU).
for nm, z in zip(N, Z):
    if not nm.startswith(("VC", "C_", "CE")): continue   # models whose targets are measured from the previous command
    res["shortcuts"].setdefault(nm, {})
    P = z["validation_p"][:, :4].astype("f8"); clean = summary(average([window_metrics(P[:, k]) for k in range(4)]), SUB["all"])
    sg = np.random.default_rng(3).choice([-1.0, 1.0], size=(n, 14)) * np.isin(np.arange(14), J)
    for d in (.01, .03, .05):
        s = summary(average([window_metrics(P[:, k] + d * sg[:, None]) for k in range(4)]), SUB["all"])
        res["shortcuts"][nm][f"command_off_{d}"] = {"joint_mae_rad": s["joint_mae_rad"], "skill": s["skill"], "direction": s["direction"], "error_change_%": 100 * (s["joint_mae_rad"] / clean["joint_mae_rad"] - 1)}
    print("command offsets", nm, {k: round(v["error_change_%"], 1) for k, v in res["shortcuts"][nm].items() if k.startswith("command")})
json.dump(res, open(sys.argv[1], "w"), indent=1, default=float)
