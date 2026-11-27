"""Unit tests for the mark_v1 gait clock (no Isaac Sim)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from conftest import _load_module, _stub_isaaclab_managers
from helpers import MARK_V1_MDP


@pytest.fixture(scope="module")
def gait_mod():
    _stub_isaaclab_managers()
    return _load_module("mark_v1_mdp_gait", MARK_V1_MDP / "gait.py")


def test_gait_phase_wraps_every_period(gait_mod):
    steps = torch.tensor([0, 25, 50, 75])
    phase = gait_mod.gait_phase(steps, step_dt=0.02, period=1.0)
    assert torch.allclose(phase, torch.tensor([0.0, 0.5, 0.0, 0.5]))


def test_expected_stance_alternates_with_double_support(gait_mod):
    phase = torch.linspace(0.0, 0.99, 100)
    stance = gait_mod.expected_stance(phase, stance_ratio=0.6)
    left, right = stance[:, 0], stance[:, 1]
    assert left.float().mean().item() == pytest.approx(0.6, abs=0.011)
    assert right.float().mean().item() == pytest.approx(0.6, abs=0.011)
    # never both feet in the air, 20% double support, legs half a cycle apart
    assert not (~left & ~right).any()
    assert (left & right).float().mean().item() == pytest.approx(0.2, abs=0.011)
    assert torch.equal(right, gait_mod.expected_stance((phase + 0.5) % 1.0, 0.6)[:, 0])


def _sensor(contact_time):
    return SimpleNamespace(
        data=SimpleNamespace(
            current_contact_time=torch.tensor(contact_time).unsqueeze(1)
        )
    )


def _env(steps, cmd_x, left_contact, right_contact):
    n = len(steps)
    command = torch.zeros(n, 3)
    command[:, 0] = torch.tensor(cmd_x)
    sensors = {"left": _sensor(left_contact), "right": _sensor(right_contact)}
    return SimpleNamespace(
        episode_length_buf=torch.tensor(steps),
        step_dt=0.02,
        command_manager=SimpleNamespace(get_command=lambda _name: command),
        scene=SimpleNamespace(sensors=sensors),
    )


def _cfg(name):
    return SimpleNamespace(name=name, body_ids=slice(None))


def test_gait_contact_match(gait_mod):
    # step 0 -> phase 0: both feet expected down; step 15 -> phase 0.3: left only
    env = _env(
        steps=[0, 15, 15, 15],
        cmd_x=[-0.5, -0.5, -0.5, 0.0],
        left_contact=[0.1, 0.1, 0.0, 0.1],
        right_contact=[0.1, 0.0, 0.1, 0.1],
    )
    out = gait_mod.gait_contact_match(env, "cmd", _cfg("left"), _cfg("right"), 1.0, 0.6)
    # matched both / matched both / both wrong / standing with both feet down
    assert out.tolist() == [1.0, 1.0, 0.0, 1.0]


def test_gait_phase_obs_zero_when_standing(gait_mod):
    env = _env(
        steps=[25, 25], cmd_x=[-0.5, 0.0], left_contact=[0, 0], right_contact=[0, 0]
    )
    obs = gait_mod.gait_phase_obs(env, "cmd", period=1.0)
    assert torch.allclose(obs[0], torch.tensor([0.0, -1.0]), atol=1e-6)
    assert torch.equal(obs[1], torch.zeros(2))


def test_swing_height_target_arc(gait_mod):
    phase = torch.tensor([0.3, 0.6, 0.8, 1.0])
    z = gait_mod.swing_height_target(
        phase, stance_ratio=0.6, swing_height=0.1, stance_z=0.05
    )
    # stance, swing start, mid swing (apex), swing end
    assert torch.allclose(z, torch.tensor([0.05, 0.05, 0.15, 0.05]), atol=1e-6)


class _Scene(dict):
    """Minimal scene: ``env.scene[name]`` and ``env.scene.sensors``."""

    def __init__(self, robot, sensors):
        super().__init__(robot=robot)
        self.sensors = sensors


def _swing_env(steps, cmd_x, left_contact, right_contact, foot_z):
    env = _env(steps, cmd_x, left_contact, right_contact)
    n = len(steps)
    robot = SimpleNamespace(data=SimpleNamespace(body_pos_w=torch.zeros(n, 2, 3)))
    robot.data.body_pos_w[:, :, 2] = torch.tensor(foot_z, dtype=torch.float32)
    env.scene = _Scene(
        robot,
        {"left": _sensor(left_contact), "right": _sensor(right_contact)},
    )
    return env


def test_swing_foot_height_rewards_only_swinging_foot(gait_mod):
    # step 40 -> phase 0.8: left foot at mid swing (target 0.148), right in stance
    env = _swing_env(
        steps=[40, 40, 40],
        cmd_x=[-0.5, -0.5, 0.0],
        left_contact=[0.0, 0.0, 0.0],
        right_contact=[0.0, 0.0, 0.0],
        foot_z=[[0.148, 0.5], [0.048, 0.048], [0.148, 0.048]],
    )
    asset_cfg = SimpleNamespace(name="robot", body_ids=[0, 1])
    out = gait_mod.swing_foot_height(
        env, "cmd", asset_cfg, _cfg("left"), _cfg("right"), 1.0, 0.6, 0.1, 0.05
    )
    # apex reached / foot left on the ground mid swing / standing command
    assert out[0].item() == pytest.approx(1.0, abs=1e-4)
    assert out[1].item() == pytest.approx(
        float(torch.exp(torch.tensor(-(0.1**2) / 0.05**2))), abs=1e-4
    )
    assert out[2].item() == 0.0


def test_swing_foot_height_zero_while_toes_still_in_contact(gait_mod):
    # Same mid-swing height as the apex case, but left foot still in contact (toe roll).
    env = _swing_env(
        steps=[40],
        cmd_x=[-0.5],
        left_contact=[0.1],
        right_contact=[0.0],
        foot_z=[[0.148, 0.048]],
    )
    asset_cfg = SimpleNamespace(name="robot", body_ids=[0, 1])
    out = gait_mod.swing_foot_height(
        env, "cmd", asset_cfg, _cfg("left"), _cfg("right"), 1.0, 0.6, 0.1, 0.05
    )
    assert out[0].item() == 0.0
