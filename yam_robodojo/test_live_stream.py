import json, tempfile, types, unittest
from pathlib import Path
import live_stream


class Live(unittest.TestCase):
    def test_passthrough_and_log(self):
        sim = types.SimpleNamespace(take_action_cnt=[0, 0, 0], end_flag=[False]*3)
        seen = lambda s, f, l, slot=0: dict(hands=[[slot, 0, 0]]*2, objects=dict(charger=[slot]*7), events={})
        rr = types.SimpleNamespace(y=types.SimpleNamespace(measured_state=lambda s, i=0: [.5]*14), observe=seen, jpeg=lambda im: im,
                                   score=lambda r, *a: dict(net=.1, success=False, steps=50, reason='cap'))
        saved = []

        def batch(sim, env, jobs):
            for t in range(51):
                for i in range(3):
                    sim.take_action_cnt[i] = t
                    rr.y.measured_state(sim, i)
                    self.assertEqual(rr.observe(sim, '20', ['charger'], i), seen(sim, '20', [], i))
                if t % 25 == 0:
                    for i in range(3):
                        for cam in range(3):
                            saved.append(rr.jpeg(bytes([t, i, cam])))
            for i in range(3):
                self.assertEqual(rr.score([])['net'], .1)
            return 153
        rr.batch = batch
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = live_stream.install(rr, root, '0')
            self.assertEqual(rr.batch(sim, None, [dict(name=f'b{i}', layout=20) for i in range(3)]), 153)
            rows = [json.loads(x) for x in (root/'stream0.jsonl').read_text().splitlines()]
            self.assertEqual([sum(r['k'] == k for r in rows) for k in ('start', 'f', 'end')], [1, 33, 3])
            for i in range(3):
                self.assertEqual((root/f'cam0_{i}.jpg').read_bytes(), bytes([50, i, 0]))
            self.assertEqual(len(saved), 27)
            sim.take_action_cnt = None      # a broken log must not break collection
            rr.observe(sim, '20', ['charger'], 0)
            out.close()


if __name__ == '__main__':
    unittest.main(warnings='ignore')
