"""Rescore identical saved telemetry with the live reward and the proposed one. Reads runs, writes one CSV."""
import csv, gzip, json, sys
from pathlib import Path
import numpy as np
import reward_climb as live
import reward_progress as new

ROOT = Path(__file__).resolve().parents[1]/'results'
SOURCES = ('climb1/report/*.json.gz', 'climb2/report/*.json.gz', 'practice1/report/plug_in_charger/*.json.gz',
           'practice1/report/hang_mugs/*.json.gz', 'hybrid/report/plug_in_charger/*.json.gz', 'hybrid/report/hang_mugs/*.json.gz',
           'skills_11000/results/plug_in_charger/*/*.jsonl', 'skills_11000/results/hang_mugs/*/*.jsonl',
           'mrbc_physical/report/plug_in_charger*.jsonl.gz', 'mrbc_physical/report/hang_mugs*.jsonl.gz',
           'charger_validation/physics/*.jsonl')


def load(path):
    text = (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()).read()
    if '.jsonl' in path.name:
        return [json.loads(x) for x in text.splitlines()], 0
    d = json.loads(text)
    return d['rows'], d.get('prefix', 0)


def held_ticks(rows):
    names = ['charger'] if rows[0]['family'] == '20' else ['mug0', 'mug1', 'mug2']
    best = 0
    for k in names:
        _, _, _, _, _, held, height = new._series(rows, k)
        best = max(best, int(((held > .3) & (height > .4)).sum()))
    return best


def main():
    out, skipped = [], []
    for pattern in SOURCES:
        for path in sorted(ROOT.glob(pattern)):
            try:
                rows, prefix = load(path)
                a, b = live.score(rows, prefix), new.score(rows, prefix)
            except (KeyError, ValueError, IndexError) as e:
                skipped.append((str(path.relative_to(ROOT)), repr(e)[:80]))
                continue
            c = np.array(a['components'])
            wa, wb = {x['t'] for x in live.positive(a)}, {x['t'] for x in new.positive(b)}
            out.append(dict(run=path.relative_to(ROOT).as_posix(), family=rows[0]['family'], steps=a['steps'], held=held_ticks(rows[prefix:]),
                live_net=round(a['net'], 4), live_charges=round(float(c[c < 0].sum()), 4), new_net=round(b['net'], 4),
                live_windows=len(wa), new_windows=len(wb), shared=len(wa & wb), tiny_live=sum(x['immediate'] < .004 for x in live.positive(a)),
                hung=round(b['peak'].get('hung', 0), 3), align=round(b['peak'].get('align', 0), 3)))
    folder = ROOT/'reward_v2'
    folder.mkdir(exist_ok=True)
    with (folder/'comparison.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(*r.values(), sep='  ')
    for fam in ('20', '05'):
        g = [r for r in out if r['family'] == fam]
        h = np.array([r['held'] for r in g], float)
        rank = lambda v: np.argsort(np.argsort(v)).astype(float)
        print(fam, 'runs', len(g), *(f"{k}: mean net {np.mean([r[k+'_net'] for r in g]):.3f}, windows {sum(r[k+'_windows'] for r in g)}, rank corr with held-lift ticks {np.corrcoef(rank(h), rank([r[k+'_net'] for r in g]))[0,1]:.2f}" for k in ('live', 'new')),
              'live windows with negligible progress', sum(r['tiny_live'] for r in g), 'hung runs', sum(r['hung'] > 0 for r in g), sep=' | ')
    print('skipped', skipped)


if __name__ == '__main__':
    main()
