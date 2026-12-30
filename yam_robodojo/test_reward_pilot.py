import unittest
import numpy as np
import torch
from yam_rewards import Progress, potential, ShapedYam
from residual_pilot import ResidualPilot


def scene(t,x=0.,z=0.,aperture=.2,offset=0.,inserted=False,ending=None):
    return dict(step=t, family="20",layout=0,objects={"charger":[x,0.,z],"socket":[.4,0.,0.]},
                hands=[[x+offset,0,z],[1.,1.,1.]],state=[0.]*6+[aperture]+[0.]*6+[1.],
                events={"inserted":["charger"] if inserted else []},
                terminated=ending in ("failure","success"),truncated=ending=="timeout",success=ending=="success")


class Tests(unittest.TestCase):
    def test_ranking(self):
        base=scene(0)
        def score(**kw):
            return Progress(base).step(scene(1,**kw))["reward"]
        self.assertEqual(score(),0.)
        self.assertEqual(score(aperture=1),0.)
        self.assertEqual(score(z=.1,aperture=1),0.)
        self.assertLessEqual(score(z=.1,offset=.2),0.)
        self.assertGreater(score(x=.25,z=.1),score(z=.1))
        self.assertEqual(score(x=-.25,z=.1),score(z=.1))
        self.assertGreater(score(inserted=True,aperture=1),score(x=.35,z=.08))
        self.assertGreater(score(ending="success"),score(inserted=True))
        self.assertLess(score(ending="failure"),0.)

    def test_no_cycle_farming(self):
        for g in [1.,.997]:
            p=Progress(scene(0),g)
            rewards=[p.step(scene(1,x=.3,z=.10))["reward"],p.step(scene(2))["reward"]]
            self.assertLessEqual(rewards[0]+g*rewards[1],1e-8)

    def test_drop_and_timeout(self):
        p=Progress(scene(0))
        p.step(scene(1,x=.15,z=.1))
        self.assertEqual(p.step(scene(2,x=.15,z=.1))["reward"],0)
        self.assertLess(p.step(scene(3,x=.15,z=0))["reward"],0)
        r=p.step(scene(4,ending="timeout"))
        self.assertEqual(r["outcome"],0)
        with self.assertRaises(ValueError):
            p.step(scene(5))

    def test_outcome_only_and_mismatch(self):
        p=Progress(dict(scene(0),family="17"))
        with self.assertRaises(ValueError):
            p.step(scene(1))
        self.assertEqual(p.step(dict(scene(1),family="17"))["reward"],0)
        self.assertEqual(p.step(dict(scene(2,ending="success"),family="17"))["reward"],1)

    def test_wrapper(self):
        from test_yam_tasks import Scene
        from yam_tasks import YamTaskEnv, TASKS
        sim=Scene(TASKS[3])
        env=ShapedYam(YamTaskEnv(sim,sim,3))
        obs,info=env.reset()
        self.assertTrue(info["reward_enabled"])
        sim.mode="win"
        self.assertEqual(env.step(obs["state"])[1:4],(1.,True,False))
        env.close()

    def test_zero_and_saturation(self):
        net=ResidualPilot()
        x=torch.randn(8,14)
        lo,hi=-torch.ones(14),torch.ones(14)
        result,context,u=net.propose(x,x,x,x,lo,hi)
        self.assertTrue(torch.equal(result,x.clamp(-1,1)))
        self.assertFalse(u.any())
        with torch.no_grad():
            net.actor[-1].bias.fill_(100)
        result,context,u=net.propose(x,x,x,x,lo,hi)
        self.assertTrue((result.abs()<=1).all())
        self.assertTrue((u.abs()<=1.00001).all())
        a,b=net.values(context,u)
        self.assertEqual(a.shape,(8,1))
        self.assertIsNot(net.q1,net.q2)
        with self.assertRaises(ValueError):
            net.propose(x*float("nan"),x,x,x,lo,hi)


if __name__=="__main__":
    unittest.main()

