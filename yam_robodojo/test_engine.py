import unittest,tempfile
from engine import *
class Tests(unittest.TestCase):
    def test_gate(self):
        def row(i,l):
            return dict(layout=i%10,seed=i,level=l,failure=False,clip_ticks=0,success=False,lift_last10=False)
        p=[(row(i,1),row(i,2)) for i in range(50)]
        self.assertEqual(gate(p[:20]),'confirm')
        self.assertEqual(gate(p[:49],True),'pending')
        self.assertEqual(gate(p,True),'promote')
        p[1][1]['failure']=True
        self.assertEqual(gate(p,True),'reject')
        self.assertEqual(gate(p[:1]*50,True),'pending')
    def test_policy(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            f=root/'weights'
            f.write_bytes(b'test')
            publish(root,f,'promote')
            publish(root,None,'rollback')
            self.assertEqual(json.loads((root/'policy.json').read_text()),[None])
            with self.assertRaises(ValueError):publish(root,None,'rollback')
    def test_trigger(self):
        r=[dict(layout=20+i%10,seed=i,file=i,steps=1000,level=2,success=False) for i in range(50)]
        w=[[i,25*j,1.] for i in range(50) for j in range(5)]
        self.assertTrue(trigger(r,w)[1])
        self.assertFalse(trigger(r,w[:-1])[1])
        for a in r[:5]:a['success']=True
        self.assertTrue(trigger(r[:5],w)[1])
        with self.assertRaises(ValueError):replay([dict(layout=1)])

