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

from mark_tasks.robots.mark_v2 import MARK_V2_CFG
from mark_tasks.tasks.locomotion.mark_v1.mdp import curriculums as v1_curriculums

from . import mdp as mark_v2_mdp

# Tunable scales (see rewards.py for the term definitions)
TARGET_BASE_HEIGHT_M = 1.25
MIN_BASE_HEIGHT_M = 0.85
MAX_BASE_TILT_RAD = 0.8  # terminate when torso is tilted further than this from upright
HIP_ANTIPHASE_CAP = 0.1  # rad^2, saturation of the hip-product term
ARM_ANTIPHASE_CAP = 0.1  # rad^2, saturation of the shoulder-pitch product term
MOTION_SYNC_CAP = 0.5  # rad^2, saturation of the hip-arm product term
TORSO_BODIES = "Body_.*"  # Body_lower + Body_upper (contact ends the episode)


@configclass
class MarkCurriculumCfg:
    """Flat-ground curricula (no terrain levels).

    Same gait-gated ``lin_vel_x`` promotion as mark_v1 so SAC/PPO cannot skip to
    -1 m/s on skating timeouts.
    """

    terrain_levels = None
    lin_vel_x = CurrTerm(
        func=v1_curriculums.lin_vel_x_performance_levels,
        params={
            "command_name": "base_velocity",
            "levels": list(v1_curriculums.DEFAULT_LIN_VEL_X_LEVELS),
            # Wider / stricter than v1 defaults: SAC te75/refine slammed L0→L2 in
            # ~2–15k steps once gait_metric cleared the gate, leaving a fragile -1 m/s
            # policy (falls in play). Same change applies to PPO for fairness.
            "window_episodes": 4096,
            "promote_success_rate": 0.7,
            "max_steps_per_level": v1_curriculums.DEFAULT_MAX_STEPS_PER_LEVEL,
            "promote_gait_metric_min": v1_curriculums.DEFAULT_PROMOTE_GAIT_METRIC_MIN,
            "gait_air_weight": v1_curriculums.DEFAULT_GAIT_AIR_WEIGHT,
        },
    )


@configclass
class MarkObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        # Mirrored by mdp/symmetry.py (left/right swap = half-cycle shift).
        gait_phase = ObsTerm(
            func=mark_v2_mdp.gait_phase_obs,
            params={
                "command_name": "base_velocity",
                "period": mark_v2_mdp.GAIT_PERIOD_S,
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class MarkRewardsCfg(RewardsCfg):
    termination_penalty = RewTerm(func=base_mdp.is_terminated, weight=-50.0)
    alive = RewTerm(func=base_mdp.is_alive, weight=0.5)
    base_height = RewTerm(
        func=base_mdp.base_height_l2,
        weight=-5.0,
        params={"target_height": TARGET_BASE_HEIGHT_M},
    )
    # vertical bobbing / one-leg hopping must not be free (arms make hopping cheaper)
    lin_vel_z_l2 = RewTerm(func=base_mdp.lin_vel_z_l2, weight=-0.5)
    track_lin_vel_xy_exp = RewTerm(
        func=base_mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.2},
    )
    track_ang_vel_z_exp = RewTerm(
        func=base_mdp.track_ang_vel_z_world_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.5},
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
    # All leg joints: prevent parking hips/knees/ankles on soft limits to hold a lean.
    dof_pos_limits = RewTerm(
        func=base_mdp.joint_pos_limits,
        weight=-5.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*body_hip", ".*hip_shin", ".*shin_foot"]
            )
        },
    )
    joint_deviation_torso = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="Spine")},
    )
    head_stabilisation = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["Neck_body", "Head_neck"])
        },
    )

    # Abduction / elbow only — do not pin *shoulder_upperarm (pitch swing DOF).
    # Weight -0.5 (was -0.1): SAC refined policies still flailed (~-0.11 Episode_Reward).
    joint_deviation_arms = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*body_shoulder", ".*upperarm_forearm"]
            )
        },
    )

    undesired_contacts = None

    feet_air_time = RewTerm(
        func=mark_v2_mdp.feet_air_time_positive_biped_split,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.6,
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "asset_cfg": SceneEntityCfg("robot"),
            "speed_gate": True,
        },
    )

    gait_contact = RewTerm(
        func=mark_v2_mdp.gait_contact_match,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "period": mark_v2_mdp.GAIT_PERIOD_S,
            "stance_ratio": mark_v2_mdp.GAIT_STANCE_RATIO,
        },
    )
    swing_foot_height = RewTerm(
        func=mark_v2_mdp.swing_foot_height,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["Left_foot", "Right_foot"], preserve_order=True
            ),
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "period": mark_v2_mdp.GAIT_PERIOD_S,
            "stance_ratio": mark_v2_mdp.GAIT_STANCE_RATIO,
        },
    )
    # Touchdowns: allow ~1.5x body weight (same threshold as mark_v1 shared skeleton).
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
    stance_knee = RewTerm(
        func=mark_v2_mdp.stance_knee_flexion,
        weight=-0.3,
        params={
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["Lhip_shin", "Rhip_shin"], preserve_order=True
            ),
        },
    )

    feet_air_time_asymmetry = RewTerm(
        func=mark_v2_mdp.feet_air_time_asymmetry,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "left_sensor_cfg": SceneEntityCfg("left_foot_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_foot_contact"),
        },
    )

    motion_synchronisation = RewTerm(
        func=mark_v2_mdp.motion_synchronisation_impl,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "max_value": MOTION_SYNC_CAP,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "Lbody_hip",
                    "Rbody_hip",
                    "Lshoulder_upperarm",
                    "Rshoulder_upperarm",
                ],
                preserve_order=True,
            ),
        },
    )
    hip_antiphase = RewTerm(
        func=mark_v2_mdp.hip_antiphase_impl,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "max_value": HIP_ANTIPHASE_CAP,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Lbody_hip", "Rbody_hip"],
                preserve_order=True,
            ),
        },
    )
    # Pitch arms: symmetry swap-only does not break same-phase swing; reward opposition
    # and explicitly penalise both arms flying the same way (play observation).
    arm_antiphase = RewTerm(
        func=mark_v2_mdp.arm_antiphase_impl,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "max_value": ARM_ANTIPHASE_CAP,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Lshoulder_upperarm", "Rshoulder_upperarm"],
                preserve_order=True,
            ),
        },
    )
    arm_same_phase = RewTerm(
        func=mark_v2_mdp.arm_same_phase_l2,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Lshoulder_upperarm", "Rshoulder_upperarm"],
                preserve_order=True,
            ),
        },
    )


@configclass
class MarkTerminationsCfg(TerminationsCfg):
    # Without this the torso could lean arbitrarily far; Body_.* contact also cuts
    # episodes where Body_upper / the side lies on the floor while Body_lower is clear.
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
    """mark_v2 flat ground velocity tracking"""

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

        self.scene.robot = MARK_V2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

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

        # Match mark_v1 orientation weight; -5 over-penalized with strong gait rewards.
        self.rewards.flat_orientation_l2.weight = -3.0
        self.rewards.dof_torques_l2.weight = 0.0
        # 15 DoF L2 sum: slightly softer than v1's -0.02, harder than the old -0.005.
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.dof_acc_l2.weight = -1.25e-7

        # Curriculum expands this to (-1.0, 0.0); standing via rel_standing_envs.
        self.commands.base_velocity.ranges.lin_vel_x = (
            v1_curriculums.DEFAULT_LIN_VEL_X_LEVELS[0]
        )
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        # Hold spawn heading: yaw-rate command is the heading controller output.
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)


# SAC-only training MDP (task Mark-Flat-v2-SAC-Train). PPO keeps MarkEnvCfg; both are
# evaluated on MarkEnvCfg (Mark-Flat-v2-Train) with the curriculum off and fixed
# commands, so eval metrics stay comparable — only the training shaping differs.
#
# Why (thesis batch 2026-11-28 + from-scratch pilot 2026-11-29, seed 3): SAC sits
# ~50M+ env steps in a "stand / shuffle" basin at L0. At L0 (-0.3, 0) a command
# segment is near-zero (|cmd| < 0.1, where feet_air_time / swing_foot_height /
# the gait clock pay nothing and gait_contact pays 1.0 for both feet down) with
# p = 0.1 + 0.9/3 = 0.4, and standing still already earns ~60% of track_lin_vel at
# |cmd| <= 0.3 (std 0.2). Per-second sums at 42M: tracking + gait_contact + alive
# ~5.0, swing + air ~0.014. PPO's much larger action noise (std 1.0-1.5) gets it out;
# SAC (std ~0.3) does not.
SAC_LIN_VEL_X_LEVELS: tuple[tuple[float, float], ...] = (
    # L0 has no near-zero walking commands: standing earns ~20% of track_lin_vel here,
    # so stepping pays. Standing is still trained via rel_standing_envs (10%).
    (-0.4, -0.15),
    (-0.6, 0.0),
    (-1.0, 0.0),
)


@configclass
class MarkEnvCfg_SAC(MarkEnvCfg):
    """mark_v2 training MDP for SAC: L0 without near-zero commands, de-farmed arm terms."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.lin_vel_x.params["levels"] = list(SAC_LIN_VEL_X_LEVELS)
        self.commands.base_velocity.ranges.lin_vel_x = SAC_LIN_VEL_X_LEVELS[0]
        # -0.5 is a near-constant offset (~-0.65/s for random, PPO and SAC policies
        # alike: resting arm sag) with no learning signal; back to the te75 value.
        self.rewards.joint_deviation_arms.weight = -0.1
        # 1.5 can be farmed with a static scissor + opposite-arm pose; back to 1.0.
        self.rewards.motion_synchronisation.weight = 1.0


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
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
