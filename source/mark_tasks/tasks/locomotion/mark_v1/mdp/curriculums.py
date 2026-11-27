"""Command-range curriculum for mark_v1 velocity tracking.

Expands ``base_velocity.ranges.lin_vel_x`` from a narrow band toward the full
backward-walking range so off-policy SAC can discover a gait before facing −1 m/s.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# (common_step_counter threshold, lin_vel_x range). Thresholds are vectorized
# env.step counts (skrl SequentialTrainer timesteps), not per-env transitions.
DEFAULT_LIN_VEL_X_STAGES: tuple[tuple[int, tuple[float, float]], ...] = (
    (0, (-0.3, 0.0)),
    (12000, (-0.6, 0.0)),
    (24000, (-1.0, 0.0)),
)


def resolve_lin_vel_x_range(
    step: int,
    stages: Sequence[tuple[int, tuple[float, float]]] = DEFAULT_LIN_VEL_X_STAGES,
) -> tuple[float, float]:
    """Return the lin_vel_x command range active at the given common step counter."""
    if not stages:
        raise ValueError("stages must be non-empty")
    chosen = stages[0][1]
    for threshold, rng in stages:
        if step >= int(threshold):
            chosen = (float(rng[0]), float(rng[1]))
    return chosen


def lin_vel_x_command_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    stages: Sequence[tuple[int, tuple[float, float]]] = DEFAULT_LIN_VEL_X_STAGES,
) -> dict[str, float]:
    """Curriculum term: widen ``commands.<name>.ranges.lin_vel_x`` by step count.

    Mutates the live command-term cfg so the next resample draws from the new range.
    """
    del env_ids  # unused; curriculum applies globally
    new_range = resolve_lin_vel_x_range(int(env.common_step_counter), stages)
    term = env.command_manager.get_term(command_name)
    term.cfg.ranges.lin_vel_x = new_range
    return {"lin_vel_x_min": new_range[0], "lin_vel_x_max": new_range[1]}


# ---------------------------------------------------------------------------
# Performance-based curriculum
# ---------------------------------------------------------------------------
# The step-based schedule above widened the command range at a fixed time even when
# the policy was at its best (run 2026-11-19: ep length 840 -> 580 right after the
# 12000-step switch). This variant promotes to the next range only when enough
# recent episodes *timed out* (= survived the whole episode) instead of terminating.
#
# Run 2026-11-20_08-38-54 started with a pure standing level (0, 0) and an 80% timeout
# threshold: the SAC policy never exceeded ~65% timeouts, so the command stayed at 0
# for all 48k steps (feet_air_time == 0 throughout) and walking was never trained.
# Hence: no standing level (rel_standing_envs still gives zero-command episodes) and
# a 50% threshold.

DEFAULT_LIN_VEL_X_LEVELS: tuple[tuple[float, float], ...] = (
    (-0.3, 0.0),
    (-0.6, 0.0),
    (-1.0, 0.0),
)
DEFAULT_PROMOTE_WINDOW_EPISODES = 2048
DEFAULT_PROMOTE_SUCCESS_RATE = 0.5
# Step-based fallback promotion (vectorized env steps), disabled. At 8000 it pushed SAC
# (run 2026-11-20_22-14-49_v1_squash) from -0.3 to -0.6 m/s at its peak (ep 300 -> 140,
# ~5% timeouts) and to -1.0 at 16k, where it never recovered. PPO promotes on success
# by ~2.4k/4.8k steps and never reached the fallback, so disabling it changes nothing
# for PPO.
DEFAULT_MAX_STEPS_PER_LEVEL: int | None = None
# Survival alone promotes skating (SAC nstep5: timeout ~99% with swing_foot_height ~0.06).
# Require Episode_Reward-scale gait metric
# ``swing_foot_height + GAIT_AIR_WEIGHT * feet_air_time`` above this gate.
# PPO walk ~0.35 + 5*0.068 ≈ 0.69; SAC skate ~0.064 + 5*0.002 ≈ 0.074.
DEFAULT_PROMOTE_GAIT_METRIC_MIN = 0.20
DEFAULT_GAIT_AIR_WEIGHT = 5.0
DEFAULT_GAIT_REWARD_TERMS: tuple[str, ...] = ("swing_foot_height", "feet_air_time")


def next_lin_vel_x_level(
    level: int,
    episodes: int,
    successes: int,
    *,
    num_levels: int,
    window_episodes: int = DEFAULT_PROMOTE_WINDOW_EPISODES,
    promote_success_rate: float = DEFAULT_PROMOTE_SUCCESS_RATE,
    steps_at_level: int = 0,
    max_steps_per_level: int | None = None,
) -> tuple[int, bool]:
    """Pure promotion rule. Returns ``(new_level, window_closed)``.

    The window closes once ``window_episodes`` episodes were collected at the current
    level; the level goes up by one if ``successes / episodes >= promote_success_rate``
    (and a higher level exists). Independently, the level goes up once
    ``steps_at_level >= max_steps_per_level``. Counters must be reset by the caller
    when closed.
    """
    has_next = level + 1 < num_levels
    if (
        max_steps_per_level is not None
        and has_next
        and steps_at_level >= max_steps_per_level
    ):
        return level + 1, True
    if episodes < window_episodes:
        return level, False
    rate = successes / max(episodes, 1)
    if rate >= promote_success_rate and has_next:
        return level + 1, True
    return level, True


def episode_gait_metric(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    *,
    swing_term: str = "swing_foot_height",
    air_term: str = "feet_air_time",
    air_weight: float = DEFAULT_GAIT_AIR_WEIGHT,
):
    """Per-env Episode_Reward-scale gait score from reward ``_episode_sums``.

    Called from curriculum *before* ``reward_manager.reset``, so sums still hold the
    finished episode. Missing terms or reward manager yield zeros (fail the gait gate).
    """
    import torch

    n = len(env_ids) if not isinstance(env_ids, slice) else 0
    device = getattr(env, "device", "cpu")
    zeros = torch.zeros(n, dtype=torch.float32, device=device)
    reward_manager = getattr(env, "reward_manager", None)
    if reward_manager is None:
        return zeros
    sums = getattr(reward_manager, "_episode_sums", None)
    if not isinstance(sums, dict):
        return zeros
    max_s = float(getattr(env, "max_episode_length_s", 0.0) or 0.0)
    if max_s <= 0.0:
        return zeros

    def _norm(name: str):
        buf = sums.get(name)
        if buf is None:
            return zeros
        return buf[env_ids].float() / max_s

    return _norm(swing_term) + float(air_weight) * _norm(air_term)


def lin_vel_x_performance_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "base_velocity",
    levels: Sequence[tuple[float, float]] = DEFAULT_LIN_VEL_X_LEVELS,
    window_episodes: int = DEFAULT_PROMOTE_WINDOW_EPISODES,
    promote_success_rate: float = DEFAULT_PROMOTE_SUCCESS_RATE,
    max_steps_per_level: int | None = DEFAULT_MAX_STEPS_PER_LEVEL,
    promote_gait_metric_min: float = DEFAULT_PROMOTE_GAIT_METRIC_MIN,
    gait_air_weight: float = DEFAULT_GAIT_AIR_WEIGHT,
) -> dict[str, float]:
    """Curriculum term: promote ``lin_vel_x`` when episodes survive *and* walk.

    State lives on ``env._mark_lin_vel_curriculum`` (level, window counters, last rate,
    step at which the current level started). ``env_ids`` are the envs being reset
    *now*: a timeout counts as a success only if the Episode_Reward-scale gait metric
    ``swing_foot_height + gait_air_weight * feet_air_time`` is at least
    ``promote_gait_metric_min``. Falls and skating timeouts count as failures.
    ``max_steps_per_level`` (vectorized env steps) promotes regardless of success rate;
    ``None`` disables it.
    """
    if not levels:
        raise ValueError("levels must be non-empty")
    step = int(getattr(env, "common_step_counter", 0))
    state = getattr(env, "_mark_lin_vel_curriculum", None)
    if state is None:
        state = {
            "level": 0,
            "episodes": 0,
            "successes": 0,
            "last_rate": 0.0,
            "last_gait_metric": 0.0,
            "level_start_step": step,
        }
        env._mark_lin_vel_curriculum = state

    if len(env_ids) > 0:
        # Skip the initial env.reset(): those "episodes" have length 0 and no outcome.
        ran = env.episode_length_buf[env_ids] > 0
        timed_out = env.termination_manager.time_outs[env_ids] & ran
        gait_metric = episode_gait_metric(
            env, env_ids, air_weight=gait_air_weight
        )
        gait_ok = gait_metric >= float(promote_gait_metric_min)
        successes = timed_out & gait_ok
        state["episodes"] += int(ran.sum().item())
        state["successes"] += int(successes.sum().item())
        if ran.any():
            state["last_gait_metric"] = float(gait_metric[ran].mean().item())

    new_level, closed = next_lin_vel_x_level(
        state["level"],
        state["episodes"],
        state["successes"],
        num_levels=len(levels),
        window_episodes=window_episodes,
        promote_success_rate=promote_success_rate,
        steps_at_level=step - state["level_start_step"],
        max_steps_per_level=max_steps_per_level,
    )
    if closed:
        state["last_rate"] = state["successes"] / max(state["episodes"], 1)
        state["episodes"] = 0
        state["successes"] = 0
        if new_level != state["level"]:
            state["level_start_step"] = step
        state["level"] = new_level

    rng = levels[state["level"]]
    term = env.command_manager.get_term(command_name)
    term.cfg.ranges.lin_vel_x = (float(rng[0]), float(rng[1]))
    return {
        "level": float(state["level"]),
        "lin_vel_x_min": float(rng[0]),
        "lin_vel_x_max": float(rng[1]),
        "window_success_rate": float(state["last_rate"]),
        "last_gait_metric": float(state.get("last_gait_metric", 0.0)),
    }
