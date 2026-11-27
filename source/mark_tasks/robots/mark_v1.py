"""mark_v1 articulation config."""

from math import radians
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

_MARK_V1_USD = str(Path(__file__).resolve().parents[3] / "assets" / "mark_v1.usd")


MARK_V1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_MARK_V1_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Body_lower is the PhysX root link. With this pose the feet are flat
        # (hip + knee + ankle = 0 deg), the centre of mass is ~3 cm from the foot
        # centre (was ~10 cm with hip=0/knee=-12/ankle=10) and the soles sit
        # ~7 mm above the ground at z=1.285, so spawn 1.29 does not penetrate.
        pos=(0.0, 0.0, 1.29),
        joint_pos={
            "Spine": radians(0.0),
            "Lbody_hip": radians(5.0),
            "Lhip_shin": radians(-12.0),
            "Lshin_foot": radians(7.0),
            "Rbody_hip": radians(5.0),
            "Rhip_shin": radians(-12.0),
            "Rshin_foot": radians(7.0),
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*body_hip", ".*hip_shin"],
            effort_limit_sim=150.0,
            stiffness={
                ".*body_hip": 150.0,
                ".*hip_shin": 150.0,
            },
            damping={
                ".*body_hip": 5.0,
                ".*hip_shin": 5.0,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*shin_foot"],
            # Robot is ~72 kg: the old 40 Nm / kp=20 could shift the centre of
            # pressure by only ~5 cm and needed saturated actions to hold the pose.
            effort_limit_sim=80.0,
            stiffness=100.0,
            damping=5.0,
        ),
        "spine": ImplicitActuatorCfg(
            joint_names_expr=["Spine"],
            effort_limit_sim=40.0,
            stiffness=80.0,
            damping=5.0,
        ),
    },
)
