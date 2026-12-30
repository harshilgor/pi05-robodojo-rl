"""Pack audited episodes for chunk-level RL. Keep camera frames indexed in original NPZ."""
from pathlib import Path
import csv, sys
import numpy as np
from practice_audit import audit, chunks, read


def export(root):
    audit(root)
    output = root / 'replay'
    output.mkdir(exist_ok=True)
    total = 0
    with (root/'episodes.csv').open() as f:
        for s in csv.DictReader(f):
            task, ep = s['task'], s['episode']
            path = root/task/(ep+'.json.gz')
            data = read(path)
            items = list(chunks(path))
            n = len(items)
            lengths = np.array([len(x['actions']) for x in items])
            mask = np.arange(25)[None,:] < lengths[:,None]
            actions = np.zeros((n,25,14), dtype=np.float32)
            actions[mask] = np.concatenate([x['actions'] for x in items])
            array = {k:np.array([x[k] for x in items]) for k in
                ('state','previous','next_state','reward','discount','terminated','truncated','offset')}
            assert int(mask.sum()) == int(s['steps'])
            assert np.isfinite(actions).all()
            assert not array['terminated'][:-1].any() and not array['truncated'][:-1].any()
            assert np.all(array['discount'][array['terminated']]==0)
            dest = output / f'{task}_{ep}.npz'
            np.savez_compressed(dest, **array, actions=actions, mask=mask,
                next_offset=array['offset']+lengths, task=task, episode=int(ep),
                instruction=data['instruction'], checkpoint=data['checkpoint'],
                layout=int(s['layout']), group=s['group'], source=s['source'],
                frames=f'../{task}/{ep}.npz', gamma=data['gamma'])
            with np.load(dest,allow_pickle=False) as result:
                np.testing.assert_array_equal(result['actions'][result['mask']],actions[mask])
            total += int(mask.sum())
    print('Packed',total,'fresh actions',output)


if __name__ == '__main__':
    export(Path(sys.argv[1]))

