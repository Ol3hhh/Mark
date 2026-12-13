"""MDP helpers specific to mark_v2"""

# Shared gait clock with mark_v1 (same biped rhythm / foot naming).
from mark_tasks.tasks.locomotion.mark_v1.mdp.gait import (
    GAIT_PERIOD_S,
    GAIT_STANCE_RATIO,
    gait_contact_match,
    gait_phase_obs,
    stance_knee_flexion,
    swing_foot_height,
)

from .rewards import (
    arm_antiphase_impl,
    arm_same_phase_l2,
    feet_air_time_asymmetry,
    feet_air_time_positive_biped_split,
    hip_antiphase_impl,
    motion_synchronisation_impl,
    yaw_rate_l2,
)

__all__ = [
    "GAIT_PERIOD_S",
    "GAIT_STANCE_RATIO",
    "arm_antiphase_impl",
    "arm_same_phase_l2",
    "feet_air_time_asymmetry",
    "feet_air_time_positive_biped_split",
    "gait_contact_match",
    "gait_phase_obs",
    "hip_antiphase_impl",
    "motion_synchronisation_impl",
    "stance_knee_flexion",
    "swing_foot_height",
    "yaw_rate_l2",
]
