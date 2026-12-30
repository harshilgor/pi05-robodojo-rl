import importlib.util, os, tempfile, types, unittest
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import fast_step
from pool import assign
from resident import make_plans

VENDOR = Path(os.getenv('ROBODOJO', Path.home()/'yam-dojo-audit'))/'env/robot_manager/control_manager.py'


class Pool(unittest.TestCase):
    def test_disjoint_triplets(self):
        with tempfile.TemporaryDirectory() as d:
            for width in (3, 6):
                parts = assign(make_plans(Path(d), 'plug_in_charger', width), 2, 4)
                names = [[j['name'] for b in p for j in b] for p in parts]
                self.assertEqual([len(n) for n in names], [4*width]*2)
                self.assertFalse(set(names[0]) & set(names[1]))
                for p in parts:
                    for b in p:
                        for k in range(0, width, 3):
                            self.assertEqual(len({(j['layout'], j['seed']) for j in b[k:k+3]}), 1)


@unittest.skipUnless(VENDOR.exists(), 'RoboDojo source not available')
class FastStep(unittest.TestCase):
    def simulate(self, fast):
        spec = importlib.util.spec_from_file_location('control_manager', VENDOR)
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        n = 3
        q = torch.rand(2, n, 8, generator=torch.Generator().manual_seed(5))*.047
        robots = [types.SimpleNamespace(ee_type='gripper', arm_name=a+'_arm', gripper_name=a+'_ee', gripper_scale=[0, .047],
                  gripper_joint_indices=[6, 7], gripper_move=dict(sign=1, mimic=['j', 1., 0.])) for a in ('left', 'right')]
        reads = [0]

        def read(robot, env_idx_list=None):
            reads[0] += 1
            j = q[robots.index(robot)].clone()
            return {i: np.array(j[i][[6, 7]]) if env_idx_list is None or i in env_idx_list else None for i in range(n)}
        rm = types.SimpleNamespace(num_envs=n, robot_list=robots, robot_key=[types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=q[i])) for i in (0, 1)],
            process_name=lambda x: x+'_joint_state', restore_name=lambda x: x[:-12], get_end_effector_real_val=read,
            get_robot_by_gripper_name=lambda x: next(r for r in robots if r.gripper_name == x))
        rm.get_robot_obs_name = lambda: [rm.process_name(k) for r in robots for k in (r.arm_name, r.gripper_name)]
        control = cm.ControlManager(n, rm)
        sent = []

        def physics():
            for i in (0, 1):
                q[i] += .1*(.047*torch.sin(torch.arange(24.).reshape(3, 8)+len(sent))-q[i])

        def step(ids):
            metas = control.pop(ids)
            sent.append([deepcopy(metas[e].get_action(rm, e)) if e in ids else None for e in range(n)])
            sim.sim_step()
        sim = types.SimpleNamespace(robot_manager=rm, step=step, sim_step=physics)
        if fast:
            fast_step.install(sim)
        rng = np.random.default_rng(0)
        for ids in ([0, 1, 2], [0, 2], [2]):
            control.push(ids, [[{rm.process_name(r.arm_name): dict(position=rng.random(6).tolist()) for r in robots} |
                {rm.process_name(r.gripper_name): dict(position=[float(rng.random()*.047)]*2) for r in robots} for _ in range(8)] for _ in ids])
            for _ in range(8):
                sim.step(ids)
        return sent, reads[0]

    def test_commands_identical(self):
        (slow, before), (fast, after) = self.simulate(False), self.simulate(True)
        self.assertEqual(len(slow), 24)
        for a, b in zip(slow, fast):
            for x, y in zip(a, b):
                if x is None:
                    self.assertIsNone(y)
                    continue
                for k in x:
                    np.testing.assert_allclose(np.asarray(x[k]['position'], float), np.asarray(y[k]['position'], float), rtol=0, atol=0)
        self.assertEqual(before, 288)     # 6 active station-steps x 8 substeps x 6 reads
        self.assertEqual(after, 0)


if __name__ == '__main__':
    unittest.main()
