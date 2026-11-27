"""Flat velocity-tracking env for mark_v1

Robot/Humanoid/Body/Body_upper       (rigid body)
Robot/Humanoid/Body/Body_lower       (rigid body; joined to Body_upper via Spine)
Robot/Humanoid/Left_leg/Left_hip     (rigid body)
Robot/Humanoid/Left_leg/Left_shin    (rigid body)
Robot/Humanoid/Left_leg/Left_foot    (rigid body)
Robot/Humanoid/Right_leg/Right_hip   (rigid body)
Robot/Humanoid/Right_leg/Right_shin  (rigid body)
Robot/Humanoid/Right_leg/Right_foot  (rigid body)
"""

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
)

from mark_tasks.robots.mark_v1 import MARK_V1_CFG

from . import mdp as mark_mdp

# Root link is Body_lower (hip height); standing height is ~1.28 m with the default
# pose. A crouched walking gait stays above ~1.1 m; below MIN_BASE_HEIGHT_M the
# robot is falling/lying and the episode is cut.
TARGET_BASE_HEIGHT_M = 1.25
MIN_BASE_HEIGHT_M = 0.85
MAX_BASE_TILT_RAD = 0.8  # same limit as mark_v2
TORSO_BODIES = "Body_.*"  # Body_lower + Body_upper (contact ends the episode)


@configclass
class MarkCurriculumCfg:
    """Flat-ground curricula (no terrain levels).

    ``lin_vel_x`` widens the command range only after the policy *survives* enough
    episodes *with* a minimum gait metric at the current range (see ``mdp/curriculums.py``).
    """

    terrain_levels = None
    lin_vel_x = CurrTerm(
        func=mark_mdp.lin_vel_x_performance_levels,
        params={
            "command_name": "base_velocity",
            "levels": list(mark_mdp.DEFAULT_LIN_VEL_X_LEVELS),
            "window_episodes": mark_mdp.DEFAULT_PROMOTE_WINDOW_EPISODES,
            "promote_success_rate": mark_mdp.DEFAULT_PROMOTE_SUCCESS_RATE,
            "max_steps_per_level": mark_mdp.DEFAULT_MAX_STEPS_PER_LEVEL,
            "promote_gait_metric_min": mark_mdp.DEFAULT_PROMOTE_GAIT_METRIC_MIN,
            "gait_air_weight": mark_mdp.DEFAULT_GAIT_AIR_WEIGHT,
        },
    )


@configclass
class MarkObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        # Mirrored by mdp/symmetry.py (left/right swap = half-cycle shift).
        gait_phase = ObsTerm(
            func=mark_mdp.gait_phase_obs,
            params={"command_name": "base_velocity", "period": mark_mdp.GAIT_PERIOD_S},
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class MarkRewardsCfg(RewardsCfg):
    termination_penalty = RewTerm(func=base_mdp.is_terminated, weight=-50.0)
    # Small constant bonus: staying up must beat any "fall and drag" strategy.
    alive = RewTerm(func=base_mdp.is_alive, weight=0.5)
    base_height = RewTerm(
        func=base_mdp.base_height_l2,
        weight=-5.0,
        params={"target_height": TARGET_BASE_HEIGHT_M},
    )
    lin_vel_z_l2 = None
    track_lin_vel_xy_exp = RewTerm(
        func=base_mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.2},
    )
    # Linear tracking is in the yaw frame, so without this term turning is free: PPO
    # 2026-11-20_11-28-29 zig-zagged +-10 deg per step and drifted -35 deg in 20 s.
    # Weight 1.0 still left ~1.8 m lateral drift over 19 m; match lin-vel weight.
    track_ang_vel_z_exp = RewTerm(
        func=base_mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    feet_air_time = RewTerm(
        func=mark_mdp.feet_air_time_positive_biped_split,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.6,
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            # Pay for single stance only while progressing along the command
            # (otherwise balancing on one leg in place is rewarded).
            "asset_cfg": SceneEntityCfg("robot"),
            "speed_gate": True,
        },
    )
    gait_contact = RewTerm(
        func=mark_mdp.gait_contact_match,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "period": mark_mdp.GAIT_PERIOD_S,
            "stance_ratio": mark_mdp.GAIT_STANCE_RATIO,
        },
    )
    swing_foot_height = RewTerm(
        func=mark_mdp.swing_foot_height,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["Left_foot", "Right_foot"], preserve_order=True
            ),
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "period": mark_mdp.GAIT_PERIOD_S,
            "stance_ratio": mark_mdp.GAIT_STANCE_RATIO,
        },
    )
    # Touchdowns hit 2.7-3.5 kN (~4-5x body weight); allow ~1.5x.
    feet_impact_left = RewTerm(
        func=base_mdp.contact_forces,
        weight=-2.0e-4,
        params={"threshold": 1100.0, "sensor_cfg": SceneEntityCfg("left_foot_contact")},
    )
    feet_impact_right = RewTerm(
        func=base_mdp.contact_forces,
        weight=-2.0e-4,
        params={
            "threshold": 1100.0,
            "sensor_cfg": SceneEntityCfg("right_foot_contact"),
        },
    )
    # PPO 2026-11-20_12-02-19 walked with the knees bent 37-73 deg in stance.
    stance_knee = RewTerm(
        func=mark_mdp.stance_knee_flexion,
        weight=-0.3,
        params={
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["Lhip_shin", "Rhip_shin"], preserve_order=True
            ),
        },
    )
    feet_slide_left = RewTerm(
        func=base_mdp.feet_slide,
        weight=-0.125,
        params={
            "sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "asset_cfg": SceneEntityCfg("robot", body_names="Left_foot"),
        },
    )
    feet_slide_right = RewTerm(
        func=base_mdp.feet_slide,
        weight=-0.125,
        params={
            "sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "asset_cfg": SceneEntityCfg("robot", body_names="Right_foot"),
        },
    )
    feet_slide = None
    # All leg joints: SAC runs parked the ankles (and earlier the hips) on their limits
    # to hold a static lean instead of balancing.
    dof_pos_limits = RewTerm(
        func=base_mdp.joint_pos_limits,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*body_hip", ".*hip_shin", ".*shin_foot"]
            )
        },
    )
    # The spine sat on its -5 deg limit for the whole gait at -0.1.
    joint_deviation_torso = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="Spine")},
    )
    undesired_contacts = None


@configclass
class MarkTerminationsCfg(TerminationsCfg):
    """Episode ends when the torso touches anything, the base is low or tilted.

    Runs before 2026-11-19 only terminated on ``Body_lower`` contact, so the robot
    could lie on its side (``Body_upper`` / legs on the floor) and still collect
    time-out episodes of ~900 steps.
    """

    base_height = DoneTerm(
        func=base_mdp.root_height_below_minimum,
        params={"minimum_height": MIN_BASE_HEIGHT_M},
    )
    bad_orientation = DoneTerm(
        func=base_mdp.bad_orientation,
        params={"limit_angle": MAX_BASE_TILT_RAD},
    )


@configclass
class MarkEnvCfg(LocomotionVelocityRoughEnvCfg):
    """mark_v1 flat ground velocity tracking"""

    observations: MarkObservationsCfg = MarkObservationsCfg()
    rewards: MarkRewardsCfg = MarkRewardsCfg()
    terminations: MarkTerminationsCfg = MarkTerminationsCfg()
    curriculum: MarkCurriculumCfg = MarkCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None

        self.scene.robot = MARK_V1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.contact_forces.prim_path = (
            "{ENV_REGEX_NS}/Robot/Humanoid/Body/Body_.*"
        )
        self.scene.left_foot_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Humanoid/Left_leg/Left_foot",
            history_length=3,
            track_air_time=True,
        )
        self.scene.right_foot_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Humanoid/Right_leg/Right_foot",
            history_length=3,
            track_air_time=True,
        )

        self.scene.num_envs = 4096

        self.events.push_robot = None
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.base_external_force_torque.params["asset_cfg"].body_names = [
            "Body_lower"
        ]
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (0, 0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        self.terminations.base_contact.params["sensor_cfg"].body_names = TORSO_BODIES

        self.rewards.flat_orientation_l2.weight = -3.0
        self.rewards.dof_torques_l2.weight = 0.0
        self.rewards.action_rate_l2.weight = -0.02
        self.rewards.dof_acc_l2.weight = -1.25e-7

        # MarkCurriculumCfg.lin_vel_x expands this to (-1.0, 0.0); balance at zero
        # command is trained through the standing envs.
        self.commands.base_velocity.ranges.lin_vel_x = (
            mark_mdp.DEFAULT_LIN_VEL_X_LEVELS[0]
        )
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        # Hold the spawn heading: the yaw-rate command is the heading controller's
        # output, clipped to ang_vel_z (a (0, 0) range disabled the correction).
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)


@configclass
class MarkEnvCfg_PLAY(MarkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 40.0
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_base.params = {
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        self.curriculum.lin_vel_x = None
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, -1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
