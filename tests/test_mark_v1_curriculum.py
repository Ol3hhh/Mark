"""Unit tests for mark_v1 lin_vel_x command curriculum (no Isaac Sim)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import MARK_V1_MDP


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def curriculum_mod():
    # curriculums.py only needs TYPE_CHECKING imports from isaaclab at runtime.
    return _load_module("mark_v1_mdp_curriculums", MARK_V1_MDP / "curriculums.py")


def test_resolve_lin_vel_x_range_stages(curriculum_mod):
    resolve = curriculum_mod.resolve_lin_vel_x_range
    assert resolve(0) == (-0.3, 0.0)
    assert resolve(11999) == (-0.3, 0.0)
    assert resolve(12000) == (-0.6, 0.0)
    assert resolve(23999) == (-0.6, 0.0)
    assert resolve(24000) == (-1.0, 0.0)
    assert resolve(48000) == (-1.0, 0.0)


def test_resolve_rejects_empty_stages(curriculum_mod):
    with pytest.raises(ValueError, match="non-empty"):
        curriculum_mod.resolve_lin_vel_x_range(0, stages=())


def test_lin_vel_x_command_levels_mutates_command_cfg(curriculum_mod):
    ranges = SimpleNamespace(lin_vel_x=(-0.3, 0.0))
    term = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges))
    env = SimpleNamespace(
        common_step_counter=15000,
        command_manager=SimpleNamespace(get_term=lambda _name: term),
    )
    out = curriculum_mod.lin_vel_x_command_levels(env, env_ids=[0])
    assert ranges.lin_vel_x == (-0.6, 0.0)
    assert out == {"lin_vel_x_min": -0.6, "lin_vel_x_max": 0.0}


def test_next_level_waits_for_full_window(curriculum_mod):
    nxt = curriculum_mod.next_lin_vel_x_level
    # 100% success but window not yet full -> stay, window stays open
    assert nxt(0, episodes=2047, successes=2047, num_levels=3) == (0, False)


def test_next_level_promotes_only_above_success_rate(curriculum_mod):
    nxt = curriculum_mod.next_lin_vel_x_level
    kw = {"num_levels": 3, "promote_success_rate": 0.8}
    assert nxt(0, episodes=2048, successes=1639, **kw) == (1, True)  # 0.80
    assert nxt(0, episodes=2048, successes=1638, **kw) == (0, True)  # <0.80
    assert nxt(1, episodes=4096, successes=4096, **kw) == (2, True)


def test_default_success_rate_is_half(curriculum_mod):
    nxt = curriculum_mod.next_lin_vel_x_level
    assert nxt(0, episodes=2048, successes=1024, num_levels=3) == (1, True)
    assert nxt(0, episodes=2048, successes=1023, num_levels=3) == (0, True)


def test_next_level_stops_at_last_level(curriculum_mod):
    nxt = curriculum_mod.next_lin_vel_x_level
    assert nxt(2, episodes=2048, successes=2048, num_levels=3) == (2, True)


def test_step_fallback_promotes_without_success(curriculum_mod):
    nxt = curriculum_mod.next_lin_vel_x_level
    kw = {"num_levels": 3, "max_steps_per_level": 8000}
    assert nxt(0, episodes=10, successes=0, steps_at_level=7999, **kw) == (0, False)
    assert nxt(0, episodes=10, successes=0, steps_at_level=8000, **kw) == (1, True)
    # never past the last level, falls back to the window rule there
    assert nxt(2, episodes=10, successes=0, steps_at_level=99999, **kw) == (2, False)
    # disabled fallback
    assert nxt(0, 10, 0, num_levels=3, steps_at_level=99999) == (0, False)


def test_default_levels_match_command_ranges(curriculum_mod):
    assert curriculum_mod.DEFAULT_LIN_VEL_X_LEVELS == (
        (-0.3, 0.0),
        (-0.6, 0.0),
        (-1.0, 0.0),
    )


def _fake_env(
    curriculum_mod,
    lengths,
    time_outs,
    step=0,
    *,
    swing=None,
    air=None,
    max_episode_length_s=20.0,
):
    import torch

    ranges = SimpleNamespace(lin_vel_x=curriculum_mod.DEFAULT_LIN_VEL_X_LEVELS[0])
    term = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges))
    n = len(lengths)
    # Episode_Reward scale = sum / max_episode_length_s; store raw sums.
    if swing is None:
        swing = [0.0] * n
    if air is None:
        air = [0.0] * n
    reward_manager = SimpleNamespace(
        _episode_sums={
            "swing_foot_height": torch.tensor(swing, dtype=torch.float32)
            * max_episode_length_s,
            "feet_air_time": torch.tensor(air, dtype=torch.float32)
            * max_episode_length_s,
        }
    )
    env = SimpleNamespace(
        common_step_counter=step,
        device="cpu",
        max_episode_length_s=max_episode_length_s,
        episode_length_buf=torch.tensor(lengths),
        termination_manager=SimpleNamespace(time_outs=torch.tensor(time_outs)),
        command_manager=SimpleNamespace(get_term=lambda _name: term),
        reward_manager=reward_manager,
    )
    return env, ranges


def test_performance_levels_term_counts_only_finished_episodes(curriculum_mod):
    import torch

    # 4 resets: one is the initial reset (length 0), two timed out with gait, one fell
    env, ranges = _fake_env(
        curriculum_mod,
        [0, 1000, 1000, 80],
        [False, True, True, False],
        swing=[0.0, 0.35, 0.35, 0.0],
        air=[0.0, 0.07, 0.07, 0.0],
    )
    out = curriculum_mod.lin_vel_x_performance_levels(
        env, torch.arange(4), window_episodes=3, promote_success_rate=0.6
    )
    # window = 3 real episodes, 2/3 >= 0.6 -> promoted to level 1
    assert out["level"] == 1.0
    assert ranges.lin_vel_x == (-0.6, 0.0)
    assert out["window_success_rate"] == pytest.approx(2 / 3)
    assert env._mark_lin_vel_curriculum["episodes"] == 0


def test_performance_levels_rejects_skating_timeouts(curriculum_mod):
    import torch

    # Two full timeouts but skate-level swing/air -> not successes; no promote
    env, ranges = _fake_env(
        curriculum_mod,
        [1000, 1000],
        [True, True],
        swing=[0.06, 0.06],
        air=[0.002, 0.002],
    )
    out = curriculum_mod.lin_vel_x_performance_levels(
        env, torch.arange(2), window_episodes=2, promote_success_rate=0.5
    )
    assert out["level"] == 0.0
    assert ranges.lin_vel_x == (-0.3, 0.0)
    assert out["window_success_rate"] == pytest.approx(0.0)
    assert out["last_gait_metric"] == pytest.approx(0.06 + 5.0 * 0.002)


def test_performance_levels_term_step_fallback(curriculum_mod):
    import torch

    env, ranges = _fake_env(curriculum_mod, [0, 80], [False, False])
    term = curriculum_mod.lin_vel_x_performance_levels
    ids = torch.arange(2)
    assert term(env, ids, max_steps_per_level=100)["level"] == 0.0
    env.common_step_counter = 100
    assert term(env, ids, max_steps_per_level=100)["level"] == 1.0
    assert ranges.lin_vel_x == (-0.6, 0.0)
    # the step budget restarts at the new level
    env.common_step_counter = 199
    assert term(env, ids, max_steps_per_level=100)["level"] == 1.0
    env.common_step_counter = 200
    assert term(env, ids, max_steps_per_level=100)["level"] == 2.0
