"""Controlled states, never counted as successful rollouts."""
import unittest
from copy import deepcopy
from yam_tasks import TASKS
from yam_rewards import Progress, potential, TARGETS


def fixture(task):
    labels = task.labels.replace('*','_0').split()
    objects = {label:[0.,0.,0.] for label in labels}
    if task.family in TARGETS:
        _,goal = TARGETS[task.family]
        if goal:
            objects[goal] = [.5,0,0]
        else:
            objects.update(basket0=[.5,0,0],basket1=[-.5,0,0],basket2=[0,.5,0])
    return dict(step=0,family=task.family,layout=0,state=[0.]*14,hands=[[0.,0.,0.],[1.,1.,1.]],
                objects=objects,events=dict(inserted=[],pushed=[],lifted=[],aligned=False),
                remaining=6,terminated=False,truncated=False,success=False)


def advance(start):
    f = deepcopy(start)
    f['step'] = 1
    family = f['family']
    if family in ('13','17'):
        f['remaining'] -= 1
    elif family=='35':
        f['events']['pushed']=['cube0']
    else:
        labels,_ = TARGETS[family]
        key = labels[0] if labels else 'cat0_0'
        f['hands'][0] = f['objects'][key] = [.4,0,.08]
    return f


class AllRewards(unittest.TestCase):
    def test_discounted_outcomes(self):
        for task in TASKS:
            for g in (1.,.997):
                for ending in ('win','loss','timeout'):
                    with self.subTest(task=task.name,g=g,ending=ending):
                        a = fixture(task)
                        b = advance(a)
                        p = Progress(a,g)
                        total = 0
                        for t in range(1,21):
                            f = dict(b if t%2 else a,step=t)
                            total += g**(t-1)*p.step(f)['reward']
                        initial = sum(potential(a,a).values())
                        self.assertAlmostEqual(total,(g**20-1)*initial)
                        last = dict(b,step=21,terminated=ending!='timeout',
                                    truncated=ending=='timeout',success=ending=='win')
                        r = p.step(last)
                        target = {'win':1,'loss':-1,'timeout':g*sum(potential(b,a).values())}[ending]
                        self.assertAlmostEqual(total+g**20*r['reward'],g**20*target-initial)
                        with self.assertRaises(ValueError):
                            p.step(last)

    def test_progress_and_shortcuts(self):
        for task in TASKS:
            with self.subTest(task=task.name):
                a = fixture(task)
                b = advance(a)
                def score():
                    return potential(b,a)
                if task.family in ('13','17'):
                    self.assertGreater(score()['stage'],0)
                    b['remaining']=6
                    self.assertEqual(score()['stage'],0)
                    b['remaining']=7
                    with self.assertRaises(ValueError):
                        score()
                elif task.family=='35':
                    e = b['events']
                    self.assertGreater(score()['push'],0)
                    e.update(aligned=True,pushed=[])
                    self.assertEqual(score()['push'],0)
                    e.update(pushed=['cube0','cube1','cube2'])
                    self.assertAlmostEqual(score()['push'],.4)
                    e.update(lifted=['cube2'])
                    self.assertEqual(score()['push'],0)
                else:
                    self.assertGreater(score()['lift'],0)
                    self.assertEqual(score()['carry']>0,task.family!='28')
                    if task.family=='39':
                        b['objects']['cat0_0'] = b['hands'][0] = [-.5,0,.08]
                        self.assertEqual(score()['carry'],0)
                    b['state'][6]=1
                    self.assertEqual(score()['lift']+score()['carry'],0)
                    if task.family in ('20','21'):
                        b['events']['inserted']=[TARGETS[task.family][0][0]]
                        self.assertGreater(score()['insert'],0)
                        self.assertEqual(Progress(a).step(b)['outcome'],0)
                        b['events']['inserted']=[]
                        self.assertEqual(score()['insert'],0)

