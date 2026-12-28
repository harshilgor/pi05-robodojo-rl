import json, unittest
from pathlib import Path
import numpy as np
import skill_pool, make_scenes, skill_fit
from test_reward_progress import REACH, LIFT, CARRY


class Skill(unittest.TestCase):
    def test_jobs_are_unique_and_keep_splits(self):
        for mode, w in (('demo', 3), ('practice', 6), ('eval', 4), ('seen', 4), ('mix', 6)):
            all_jobs = [j for plan in skill_pool.jobs(mode, [w]*3, 5) for b in plan for j in b]
            self.assertEqual(len({j['name'] for j in all_jobs}), 3*w*5)
            self.assertTrue(all((j['layout'] < 10) == (mode == 'eval') and not 10 <= j['layout'] < 20 for j in all_jobs))
        pair = skill_pool.jobs('eval', [2], 1)[0][0]
        self.assertEqual([{k: v for k, v in j.items() if k not in ('name', 'variant')} for j in pair][0], {k: v for k, v in pair[1].items() if k not in ('name', 'variant')})

    def test_uneven_workers(self):
        plans = skill_pool.jobs('practice', [6, 3], 4)
        self.assertEqual([len(b) for p in plans for b in p], [6]*4+[3]*4)
        self.assertEqual(len({j['name'] for p in plans for b in p for j in b}), 36)

    def test_new_scenes(self):
        t = json.loads((Path(__file__).parent/'../results/td3_layouts/plug_in_charger_20.json').read_text())
        old = json.dumps(t)
        for i in range(30, 60):
            d = make_scenes.make(t, i)['Rigid']
            for p in (d['charger'][0], d['socket'][0]):
                self.assertTrue(any(a <= p['default_pos'][0] <= b for a, b in p['xlim']) and p['ylim'][0] <= p['default_pos'][1] <= p['ylim'][1])
                self.assertAlmostEqual(np.linalg.norm(p['default_ori']), 1)
        self.assertEqual(old, json.dumps(t))

    def test_turns_end_with_the_script(self):
        for n in range(60):
            plan = skill_pool.turns(n)
            self.assertEqual(plan[-1], ['script', None])
            self.assertTrue(all(u % 25 == 0 for _, u in plan if isinstance(u, int)))
            self.assertIn('policy', [d for d, _ in plan])

    def test_mixed_windows_never_cross_a_change_of_driver(self):
        from unittest import mock
        who = ['policy']*100+['script']*200+['policy']*50+['script']*150
        d = dict(stats=dict(success=True), rows=[{}]+[dict(driver=w, phase='align' if w == 'script' else 'policy') for w in who])
        chunk = lambda t: dict(t=t, n=25, immediate=.05, utility=.05)
        with mock.patch.object(skill_fit, 'score', return_value=dict(chunks=[chunk(t) for t in range(0, 500, 25)])):
            script, policy = skill_fit.mixed_windows(d)
            failed, _ = skill_fit.mixed_windows(dict(d, stats=dict(success=False)))
        for t, _ in script:
            self.assertEqual(set(who[t:t+skill_fit.run_length(who, t)]), {'script'})
        self.assertEqual({t for t, _ in policy}, {0, 25, 50, 75, 300, 325})
        self.assertGreater(dict(script)[100], dict(script)[200])
        self.assertEqual(skill_fit.run_length(who, 270), 30)
        self.assertEqual(failed, [])

    def test_windows(self):
        d = dict(stats=dict(success=True), rows=[dict(phase='align')]*100)
        self.assertEqual(skill_fit.demo_windows(d)[-1], (70, 2.))
        self.assertEqual(skill_fit.demo_windows(dict(d, stats=dict(success=False))), [])
        good, idle = [dict(success=False, chunks=[dict(t=25, n=25, immediate=u, utility=u)]) for u in (.05, .0)]
        self.assertEqual([w[:2] for w in skill_fit.practice_windows([('a', good), ('b', idle), ('c', idle)])], [('a', 25)])


if __name__ == '__main__':
    unittest.main()
