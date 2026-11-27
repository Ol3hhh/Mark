"""Periodic gait clock for mark_v1: phase observation and phase-based rewards.

Without a reference rhythm PPO converged to a fast shuffle (220 steps/min, 0.1 s swing,
61% double support, knees bent 37-73 deg). The clock gives the policy a cycle of
``period`` seconds in which the left foot is expected on the ground for the first
``stance_ratio`` of the cycle and the right foot half a cycle later, so with
``stance_ratio > 0.5`` both feet overlap in two short double-support phases.

The phase only runs while a walking command is active; for standing commands the
observation is zero and both feet are expected on the ground.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor

GAIT_PERIOD_S = 1.0
GAIT_STANCE_RATIO = 0.6
MOVING_COMMAND_THRESHOLD = 0.1  # same threshold as feet_air_time's zero-command gate
FOOT_STANCE_Z_M = (
    0.048  # Left/Right_foot body origin height with the sole on the ground
)
SWING_HEIGHT_M = 0.10


def gait_phase(steps: torch.Tensor, step_dt: float, period: float) -> torch.Tensor:
    """Phase in [0, 1) after ``steps`` env steps of ``step_dt`` seconds."""
    return torch.remainder(steps.float() * step_dt / period, 1.0)


def expected_stance(phase: torch.Tensor, stance_ratio: float) -> torch.Tensor:
    """(num_envs, 2) bool: whether the (left, right) foot should be on the ground.

    The right foot runs half a cycle behind the left one.
    """
    return foot_phases(phase) < stance_ratio


def foot_phases(phase: torch.Tensor) -> torch.Tensor:
    """(num_envs, 2) per-foot phase: left = phase, right = phase + 0.5."""
    return torch.stack([phase, torch.remainder(phase + 0.5, 1.0)], dim=1)


def swing_height_target(
    foot_phase: torch.Tensor,
    stance_ratio: float,
    swing_height: float,
    stance_z: float = FOOT_STANCE_Z_M,
) -> torch.Tensor:
    """Foot height reference: ``stance_z`` in stance, a half-sine arc of
    ``swing_height`` over the swing window, back on the ground when it ends."""
    progress = torch.clamp((foot_phase - stance_ratio) / (1.0 - stance_ratio), 0.0, 1.0)
    return stance_z + swing_height * torch.sin(math.pi * progress)


def _is_moving(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    return torch.norm(command[:, :2], dim=1) > MOVING_COMMAND_THRESHOLD


def _env_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    return gait_phase(env.episode_length_buf, env.step_dt, period)


def gait_phase_obs(
    env: ManagerBasedRLEnv,
    command_name: str,
    period: float = GAIT_PERIOD_S,
) -> torch.Tensor:
    """Observation ``[sin(2 pi phase), cos(2 pi phase)]``, zero for standing commands."""
    angle = 2.0 * math.pi * _env_phase(env, period)
    clock = torch.stack([torch.sin(angle), torch.cos(angle)], dim=1)
    return clock * _is_moving(env, command_name).unsqueeze(1).float()


def feet_contact(
    left: ContactSensor,
    right: ContactSensor,
    left_ids,
    right_ids,
) -> torch.Tensor:
    """(num_envs, 2) bool contact state of (left, right) foot."""
    return torch.cat(
        [
            left.data.current_contact_time[:, left_ids] > 0.0,
            right.data.current_contact_time[:, right_ids] > 0.0,
        ],
        dim=1,
    )


def gait_contact_match(
    env: ManagerBasedRLEnv,
    command_name: str,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    period: float = GAIT_PERIOD_S,
    stance_ratio: float = GAIT_STANCE_RATIO,
) -> torch.Tensor:
    """Fraction of feet (0, 0.5 or 1) whose contact state matches the gait clock."""
    contact = feet_contact(
        env.scene.sensors[left_sensor_cfg.name],
        env.scene.sensors[right_sensor_cfg.name],
        left_sensor_cfg.body_ids,
        right_sensor_cfg.body_ids,
    )
    expected = expected_stance(_env_phase(env, period), stance_ratio)
    expected = torch.where(
        _is_moving(env, command_name).unsqueeze(1), expected, torch.ones_like(expected)
    )
    return (contact == expected).float().mean(dim=1)


def swing_foot_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    period: float = GAIT_PERIOD_S,
    stance_ratio: float = GAIT_STANCE_RATIO,
    swing_height: float = SWING_HEIGHT_M,
    std: float = 0.05,
) -> torch.Tensor:
    """Tracking of :func:`swing_height_target` by the foot in its swing window.

    Only pays while the foot is actually airborne. Without the contact gate, PPO
    raised the heel (foot body origin ~18 cm) while toes stayed planted (~400-500 N)
    until phase ~0.76 instead of lifting off at ``stance_ratio``. ``asset_cfg.body_names``
    must be the (left, right) foot with ``preserve_order=True``. Returns 0..1 (one foot
    swings at a time); 0 for standing commands.
    """
    robot = env.scene[asset_cfg.name]
    phases = foot_phases(_env_phase(env, period))
    contact = feet_contact(
        env.scene.sensors[left_sensor_cfg.name],
        env.scene.sensors[right_sensor_cfg.name],
        left_sensor_cfg.body_ids,
        right_sensor_cfg.body_ids,
    )
    swinging = (
        (phases >= stance_ratio)
        & ~contact
        & _is_moving(env, command_name).unsqueeze(1)
    )
    target = swing_height_target(phases, stance_ratio, swing_height)
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    tracking = torch.exp(-torch.square(foot_z - target) / std**2)
    return torch.sum(tracking * swinging.float(), dim=1)


def stance_knee_flexion(
    env: ManagerBasedRLEnv,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Sum of |knee - default| over feet in contact (penalizes walking crouched).

    ``asset_cfg.joint_names`` must list the (left, right) knee in that order with
    ``preserve_order=True``. Swing-leg knee flexion is not penalized.
    """
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    deviation = torch.abs(
        robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    )
    contact = feet_contact(
        env.scene.sensors[left_sensor_cfg.name],
        env.scene.sensors[right_sensor_cfg.name],
        left_sensor_cfg.body_ids,
        right_sensor_cfg.body_ids,
    )
    return torch.sum(deviation * contact.float(), dim=1)
