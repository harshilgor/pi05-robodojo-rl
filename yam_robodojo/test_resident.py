from pathlib import Path
import tempfile,unittest
from resident import make_plans,next_width
class Tests(unittest.TestCase):
    def test_plans(self):
        with tempfile.TemporaryDirectory() as folder:
            r=Path(folder)
            (r/'branch001.json.gz').touch()
            for task in ('hang_mugs','plug_in_charger'):
                plans=make_plans(r,task,6)
                self.assertEqual(plans[0][0]['index'],3)
                for batch in plans:
                    self.assertEqual(len(batch),6)
                    self.assertEqual(len({j['layout'] for j in batch}),2)
                    self.assertTrue(all(20<=j['layout']<30 for j in batch))
                    self.assertEqual(len({j['seed'] for j in batch[:3]}),1)
    def test_width(self):
        self.assertEqual(next_width({3:[10]},5000,set()),3)
        self.assertEqual(next_width({3:[10,10]},5000,set()),6)
        self.assertEqual(next_width({3:[10,10]},1600,set()),3)
        self.assertEqual(next_width({3:[10,10],6:[7]},6000,set()),3)
        self.assertEqual(next_width({3:[10,10],6:[17]},6000,{6,9,12}),3)

