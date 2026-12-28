import json, unittest
from live_dashboard import State
from test_reward_progress import REACH, LIFT, CARRY


def message(text, cams={}):
    return dict(utc=1100., up=60., off=None, load=1., gpu=[[5., 9000.]], stage='STAGE x', new={'runs/0': text}, cams=cams)


class Dashboard(unittest.TestCase):
    def test_split_messages_and_scores(self):
        rows = (REACH+LIFT+CARRY)[::5]
        jobs = [dict(name='branch000', layout=20)]
        lines = [json.dumps(dict(k='start', utc=1000., jobs=jobs))]
        for i, r in enumerate(rows):
            lines.append(json.dumps(dict(k='f', s=0, t=i*5, y='20', h=r['hands'], g=[r['state'][6], r['state'][13]], o=r['objects'], i=[])))
        s = State()
        s.ingest(message('\n'.join(lines[:20])+'\n', {'runs/0_0': 'YWJj'}))
        self.assertEqual(s.view()['busy'], 1)
        s.ingest(message('\n'.join(lines[20:])+'\n'))
        v = s.view()
        self.assertEqual(v['robots'][0]['did'], 'Carrying toward the socket')
        self.assertGreater(v['robots'][0]['now'], .25)
        self.assertEqual(v['rate'], (len(rows)-1)*5*36)
        self.assertEqual(s.images['runs/0_0'], b'abc')
        s.ingest(message(json.dumps(dict(k='end', s=0, utc=1090., net=-.2, success=False, steps=1250, reason='cap'))+'\n'))
        v = s.view()
        self.assertEqual((v['busy'], v['attempts'], v['wins'], v['actions'], v['done'][0]['net']), (0, 1, 0, 1250, -.2))
        json.dumps(v, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
