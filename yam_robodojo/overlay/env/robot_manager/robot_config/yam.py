import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
import isaaclab.sim as sim_utils

from env.global_configs import ROBOTS_PATH


def get_robot_config():
    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            # Isaac Lab converts the URDF to USD on first use and caches it.
            asset_path=os.path.abspath(f"{ROBOTS_PATH}/yam/yam.urdf"),
            fix_base=True,
            merge_fixed_joints=False,
            collider_type="convex_decomposition",
            # The actuators below set the real gains.
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                # The real arm carries part of its own weight. run_yam.py adds that support.
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                # Neighbouring YAM meshes overlap at the joints. The two arms still collide with each other.
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # Median start pose of the real recordings, shared by both arms, with the gripper open.
            joint_pos={
                "joint1": 0.0,
                "joint2": 0.185,
                "joint3": 0.0175,
                "joint4": -0.06,
                "joint5": 0.0,
                "joint6": 0.0,
                "joint7": 0.04695,
                "joint8": 0.04695,
            },
            pos=(0.25, -0.25, 0.0),
            rot=(0.707, 0, 0, 0.707),
        ),
        actuators={
            # Gains from I2RT's yam_v1.yml. Torque and speed limits are the motors' ratings (DM4340 and DM4310).
            "shoulder_elbow": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-3]"],
                effort_limit_sim=28.0,
                velocity_limit_sim=10.0,
                stiffness=80.0,
                damping=5.0,
                armature=0.01,
            ),
            "wrist": ImplicitActuatorCfg(
                joint_names_expr=["joint[4-6]"],
                effort_limit_sim=10.0,
                velocity_limit_sim=30.0,
                stiffness=10.0,
                damping=1.5,
                armature=0.01,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["joint7", "joint8"],
                # I2RT limits the grip to 50 N. The speed is the fastest seen in the recordings.
                effort_limit_sim=50.0,
                velocity_limit_sim=0.35,
                stiffness=2300,
                damping=100,
            ),
        },
    )
