"""Runs the real worker loop with stand-in physics, cameras and policy, then the real data loader on what it saved."""
import gzip, json, random, sys, tempfile, types, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from test_demo_script import Fake, HOME
import demo_script as ds, skill_fit, skill_pool


class Sim:
    def __init__(self, n):
        self.robots, self.end_flag, self.success, self.unstable_envs, self.ticks = [Fake(s) for s in range(n)], [False]*n, [False]*n, [], [0]*n
        self.reward_manager = types.SimpleNamespace(func_parser=types.SimpleNamespace(get_label_by_prefix=lambda p: [{'charger'}]*n))
        self.step_lim, self.reset, self.run_reward = 0, lambda seed: None, lambda: None

    gen_instruction = lambda self, i: ['plug in']

    def get_obs_batch(self, env_idx_list):
        return [dict(env_idx=i, vision={c: dict(color=np.zeros((360, 640, 3), np.uint8)) for c in ('a', 'b', 'c')}) for i in env_idx_list]

    def take_action_batch(self, actions, env_idx_list):
        assert len(actions) == len(env_idx_list)
        for a, i in zip(actions, env_idx_list):
            r = self.robots[i]
            r.step(a)
            self.ticks[i] += 1
            home = np.abs(r.state-HOME).max() < .02
            self.success[i] = r.obs()['inserted'] and home
            self.end_flag[i] = self.success[i] or self.ticks[i] >= self.step_lim


class Policy:
    """Drifts at random and checks that it is asked only on its own turns, at chunk boundaries."""
    asked = 0

    def send(self, r):
        self.r = r

    def recv(self):
        out = []
        for q in self.r['requests']:
            Policy.asked += 1
            assert q['variant'] == 'candidate' and (q['seed']-q['seed']//10000*10000) % 25 == 0
            rng = np.random.default_rng(q['seed'])
            out.append(np.array(q['previous_action'])+np.cumsum(np.tile(rng.normal(0, .004, 14), (50, 1)), 0))
        return dict(actions=np.array(out))

    close = lambda self: None


def observe(sim, family, labels, i):
    o = sim.robots[i].obs()
    return dict(objects={k: v.tolist() for k, v in o['objects'].items()}, hands=[ds.fk(o['state'][7*s:7*s+6], s)[0].tolist() for s in (0, 1)],
                events=dict(inserted=['charger'] if o['inserted'] else []))


class Mixed(unittest.TestCase):
    def test_worker_and_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            y = types.ModuleType('run_yam')
            y.args = types.SimpleNamespace(out=root, task_name='plug_in_charger')
            y.CAMERAS = dict(a='topdown_left', b='left', c='right')
            y.measured_state, y.to_action = lambda sim, i: sim.robots[i].state, lambda a: a
            y.Pi05Client = lambda _: types.SimpleNamespace(connection=Policy())
            domain = types.ModuleType('yam_domain')
            domain.split = lambda n: 'validation' if n < 10 else 'test' if n < 20 else 'train'
            domain.exploration_plan = lambda *a: dict(split='train')
            domain.expose = lambda x, _: x
            stubs = dict(run_yam=y, yam_domain=domain, fast_step=types.ModuleType('fast_step'))
            for name, items in dict(yam_tasks=dict(YamTaskEnv=None), practice=dict(jpeg=lambda v: np.zeros(4, np.uint8)), practice_core=dict(matches=None),
                                    skill_trace=dict(observe=observe), explore=dict(perturb=None), engine=dict(save=None)).items():
                stubs[name] = types.ModuleType(name)
                vars(stubs[name]).update(items)
            with mock.patch.dict(sys.modules, stubs), mock.patch.dict('os.environ', POOL_WORKER='0'):
                import skill_rollout
                jobs = skill_pool.jobs('mix', [6], 1)[0][0]
                box = types.SimpleNamespace(low=np.full(14, -4.), high=np.full(14, 4.))
                env = types.SimpleNamespace(action_space=box, task=types.SimpleNamespace(family='20'))
                count, _ = skill_rollout.batch(Sim(6), env, jobs)
            files = sorted(root.glob('*.json.gz'))
            self.assertEqual(len(files), 6)
            good = 0
            for f, j in zip(files, jobs):
                with gzip.open(f, 'rt') as g:
                    d = json.load(g)
                who = [r['driver'] for r in d['rows'][1:]]
                changes = [t for t in range(1, len(who)) if who[t] != who[t-1]]
                self.assertTrue(all(t % 25 == 0 for t in changes), changes)
                self.assertEqual(who[0], j['turns'][0][0])
                good += d['stats']['success']
                saved = np.load(str(f)[:-8]+'.npz').files
                script, policy = skill_fit.mixed_windows(d)
                self.assertTrue(all(f'{t}_topdown_left' in saved for t, _ in script+policy))
                print(d['name'], 'success', d['stats']['success'], 'steps', len(who), 'handovers', changes, 'script windows', len(script), d['notes'].get('stopped', ''))
            self.assertGreaterEqual(good, 3)
            self.assertGreater(Policy.asked, 10)
            counts = skill_fit.gather([root])[3]
            print(counts)
            self.assertEqual(counts['recoveries'], good)
            # Repeating a recording's exact commands must give the same result.
            done = [f for f in files if json.load(gzip.open(f, 'rt'))['stats']['success']][:2]
            again = root/'again'
            again.mkdir()
            y.args.out = again
            with mock.patch.dict(sys.modules, stubs), mock.patch.dict('os.environ', POOL_WORKER='0', REPLAY=','.join(map(str, done))):
                jobs = skill_pool.jobs('replay', [2], 1)[0][0]
                sim = Sim(6)
                keep = [int(f.name[3:7]) for f in done]
                sim.robots = [Fake(k) for k in keep]
                skill_rollout.LIMITS['replay'] = 1700
                skill_rollout.batch(sim, env, jobs)
            for f in again.glob('*.json.gz'):
                self.assertTrue(json.load(gzip.open(f, 'rt'))['stats']['success'], f)
            self.assertEqual(len(list(again.glob('*.json.gz'))), 2)


if __name__ == '__main__':
    unittest.main()
