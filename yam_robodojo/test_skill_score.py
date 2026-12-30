import unittest
from skill_score import score
from skill_trace import tip
import numpy as np


def fixture(moving):
    rows=[]
    for i in range(51):
        c=min(i/8,1)
        z=min(max((i-10)/10,0),1)*.06
        x=min(max((i-20)/20,0),1)*.1
        state=[0.]*14
        state[6]=1-c*.55
        pos=[x,0,z] if moving else [0,0,0]
        r=dict(task="hang_mugs",family="05",layout=0,step=i,state=state,applied_action=state,
               hands=[[x,.15*(1-c),z],[1,1,1]],objects={"mug0":pos+[1,0,0,0]},
               policy="pi05_finetuned",execute=25,events={},checkpoint="final_command_torch/11000",
               clipped_indices=[],reason="timeout",success=False,truncated=i==50)
        if i in (1,26):
            r["replan"]=dict(seconds=.8,averaged=True,samples=4,previous=list(rows[-1]["state"]))
        rows.append(r)
    return rows


class TraceChecks(unittest.TestCase):
    def test_carry(self):
        stats,spans=score(fixture(True))
        self.assertTrue(spans)
        for k in ("reach","gripper tracking","grasp proxy","lift","hold","transport"):
            self.assertTrue(stats[k],k)
        self.assertIsNone(stats["placement"])
        self.assertFalse(stats["rotation"])

    def test_empty_close(self):
        stats,spans=score(fixture(False))
        self.assertFalse(spans)
        self.assertFalse(stats["grasp proxy"])
        self.assertIsNone(stats["transport"])

    def test_command_and_terminal(self):
        bad=fixture(False)
        bad[26]["replan"]["previous"][6]=0
        with self.assertRaises(AssertionError):
            score(bad)
        with self.assertRaises(ValueError):
            score(bad[:-1])

    def test_tip(self):
        np.testing.assert_allclose(tip([0,0,0,1,0,0,0]), [0,0,.146773])


if __name__=="__main__":
    unittest.main()

