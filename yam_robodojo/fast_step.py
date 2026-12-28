"""Remove repeated gripper reads inside one physics substep. Commands sent to the robots are unchanged.

RoboDojo reads each gripper eight times per robot station per substep although physics has not moved.
The cache lives only between the start of EvalEnv.step and the physics call within it.
"""
import numpy as np


def install(sim):
    rm = sim.robot_manager
    read, step, physics = rm.get_end_effector_real_val, sim.step, sim.sim_step
    cache = None

    def cached_read(robot, env_idx_list=None):
        if cache is None:
            return read(robot, env_idx_list)
        key = id(robot)
        if key not in cache:
            joints = rm.robot_key[rm.robot_list.index(robot)].data.joint_pos
            cache[key] = joints[:, robot.gripper_joint_indices].detach().cpu().numpy().copy()
        wanted = range(rm.num_envs) if env_idx_list is None else env_idx_list
        return {i: cache[key][i].copy() if i in wanted else None for i in range(rm.num_envs)}

    def cached_step(*a, **k):
        nonlocal cache
        cache = {}
        try:
            return step(*a, **k)
        finally:
            cache = None

    def clearing_physics(*a, **k):
        nonlocal cache
        cache = None
        return physics(*a, **k)

    rm.get_end_effector_real_val = cached_read
    sim.step, sim.sim_step = cached_step, clearing_physics
