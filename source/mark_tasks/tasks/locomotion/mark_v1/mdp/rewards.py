"""Custom MDP reward terms specific to the mark_v1 USD hierarchy.

The Mark asset groups leg links under separate ``Left_leg`` / ``Right_leg`` Xforms
(unlike the flat, sibling-body hierarchy used by Isaac Lab's reference robots, e.g. H1).
Isaac Lab's ``ContactSensorCfg`` only resolves one literal parent prim plus a single
wildcard leaf level, so a single sensor cannot see both feet at once here. We instead
use one sensor per foot and recombine them below to reproduce the standard biped
"single stance" air-time reward from
``isaaclab_tasks.manager_based.locomotion.velocity.mdp.feet_air_time_positive_biped``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def command_progress_ratio(
    command_xy: torch.Tensor,
    root_quat_w: torch.Tensor,
    root_lin_vel_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fraction of the commanded speed achieved *along* the command direction, in [0, 1].

    The command is expressed in the yaw-aligned base frame, so the world-frame root
    velocity is rotated by ``-yaw`` first (same frame as ``track_lin_vel_xy_yaw_frame_exp``).
    Moving against the command or standing still gives 0; matching it (or faster) gives 1.
    """
    w, x, y, z = (root_quat_w[:, i] for i in range(4))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
    vx_w, vy_w = root_lin_vel_w[:, 0], root_lin_vel_w[:, 1]
    vx = cos_y * vx_w + sin_y * vy_w
    vy = -sin_y * vx_w + cos_y * vy_w
    cmd_norm = torch.norm(command_xy, dim=1)
    along = (vx * command_xy[:, 0] + vy * command_xy[:, 1]) / cmd_norm.clamp(min=eps)
    return torch.clamp(along / cmd_norm.clamp(min=eps), 0.0, 1.0)


def feet_air_time_positive_biped_split(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg | None = None,
    speed_gate: bool = False,
) -> torch.Tensor:
    """Same reward as ``feet_air_time_positive_biped``, reading each foot from its own sensor.

    With ``speed_gate=True`` (requires ``asset_cfg``) the reward is scaled by
    :func:`command_progress_ratio`, so balancing on one leg without moving along the
    command earns ~0 (the original term pays for single stance regardless of motion).
    """
    left: ContactSensor = env.scene.sensors[left_sensor_cfg.name]
    right: ContactSensor = env.scene.sensors[right_sensor_cfg.name]

    air_time = torch.cat(
        [
            left.data.current_air_time[:, left_sensor_cfg.body_ids],
            right.data.current_air_time[:, right_sensor_cfg.body_ids],
        ],
        dim=1,
    )
    contact_time = torch.cat(
        [
            left.data.current_contact_time[:, left_sensor_cfg.body_ids],
            right.data.current_contact_time[:, right_sensor_cfg.body_ids],
        ],
        dim=1,
    )
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(
        torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1
    )[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    command_xy = env.command_manager.get_command(command_name)[:, :2]
    reward *= torch.norm(command_xy, dim=1) > 0.1
    if speed_gate:
        if asset_cfg is None:
            raise ValueError("speed_gate=True requires asset_cfg")
        robot = env.scene[asset_cfg.name]
        reward = reward * command_progress_ratio(
            command_xy, robot.data.root_quat_w, robot.data.root_lin_vel_w
        )
    return reward
