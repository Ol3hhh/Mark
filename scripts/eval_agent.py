"""Deterministic, fixed-condition evaluation of trained Mark checkpoints (PPO and SAC).

Training-time TensorBoard metrics are not a fair PPO-vs-SAC comparison: both use a
stochastic policy, SAC additionally injects explorer noise into 30% of the envs, and
the velocity curriculum level differs between runs. This module re-runs every saved
checkpoint of one training run under identical conditions:

* the training MDP (same rewards, terminations, observation noise, episode length),
  but **curriculum disabled** and a **fixed forward-velocity command** per level;
* command-free balance tasks (mark_v3) instead get one level per **reset-perturbation
  scale**: the ``reset_base`` event ranges of the training cfg multiplied by the
  scale (1 = training disturbance, 2 / 3 = robustness beyond it, never trained on),
  with the same seeded start states for every checkpoint and run;
* **deterministic actions** (PPO: Gaussian mean; SAC: ``limit * tanh(mean)``);
* ``num_envs`` parallel robots = one episode each, started together from reset;
* the same eval seed for every run.

Results go to ``<run_dir>/eval/eval.json`` and ``eval.csv`` (one row per
checkpoint x level), written after every checkpoint so partial results
survive a crash. :func:`record_video` writes ``<run_dir>/eval/video.mp4``.

Mode-module pattern: plain functions taking an already-created ``env``; the Isaac Sim
app is owned by ``scripts/cli.py`` and the dispatch by ``scripts/agent.py``.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from run_info import git_state, log_step_to_env_steps, read_run_info

COMMAND_NAME = "base_velocity"
DEFAULT_EVAL_LEVELS: tuple[float, ...] = (0.0, -0.3, -0.6, -1.0)
DEFAULT_EVAL_NUM_ENVS = 128
# One robot only: neighbouring envs would walk through the side-view frame.
DEFAULT_VIDEO_NUM_ENVS = 1
DEFAULT_VIDEO_LEVEL = -1.0
DEFAULT_VIDEO_LENGTH_S = 10.0
EVAL_SEED = 2026
EVAL_DIR = "eval"
# Same gait score the curriculum gate uses (mdp/curriculums.py, Episode_Reward scale).
GAIT_SWING_TERM = "swing_foot_height"
GAIT_AIR_TERM = "feet_air_time"
GAIT_AIR_WEIGHT = 5.0
# Cost of transport is undefined for (near) standing episodes.
MIN_COT_DISTANCE_M = 0.5
GRAVITY = 9.81
FOOT_SENSORS = ("left_foot_contact", "right_foot_contact")
# Side view following env 0's robot base (Mark v1 base ~1.3 m above ground); ~7 m away
# so the whole robot (feet to head) and a few steps of travel fit the 16:9 frame.
VIDEO_EYE = (2.0, 6.5, 0.3)
VIDEO_LOOKAT = (0.0, 0.0, -0.4)
VIDEO_RESOLUTION = (1280, 720)
# Balance tasks (mark_v3): the root is the wheel axle (~0.37 m), the head ~2 m higher.
BALANCE_VIDEO_EYE = (2.0, 6.5, 1.0)
BALANCE_VIDEO_LOOKAT = (0.0, 0.0, 0.7)
# Reset-perturbation levels of command-free balance tasks (see module docstring).
PERTURB_EVENT = "reset_base"
PERTURB_RANGE_KEYS = ("pose_range", "velocity_range")
DEFAULT_PERTURB_SCALES: tuple[float, ...] = (1.0, 2.0, 3.0)
DEFAULT_VIDEO_PERTURB_SCALE = 1.0

_CKPT_PATTERNS = {
    "ppo": (re.compile(r"^model_(\d+)\.pt$"), ""),
    "sac": (re.compile(r"^agent_(\d+)\.pt$"), "checkpoints"),
}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without Isaac Sim)
# ---------------------------------------------------------------------------


def algo_from_entry_point(agent_entry_point: str) -> str:
    return "sac" if agent_entry_point.startswith("skrl") else "ppo"


def parse_levels(spec: str | None) -> tuple[float, ...]:
    """``"0,-0.3,-1"`` -> ``(0.0, -0.3, -1.0)``; empty / None -> defaults."""
    if not spec:
        return DEFAULT_EVAL_LEVELS
    return tuple(float(x) for x in spec.split(",") if x.strip())


def parse_scales(spec: str | None) -> tuple[float, ...]:
    """``"1,2,3"`` -> ``(1.0, 2.0, 3.0)``; empty / None -> defaults (all must be >= 0)."""
    if not spec:
        return DEFAULT_PERTURB_SCALES
    scales = tuple(float(x) for x in spec.split(",") if x.strip())
    if not scales or any(x < 0.0 for x in scales):
        raise ValueError(f"perturbation scales must be >= 0: {spec!r}")
    return scales


def scale_ranges(ranges: dict, scale: float) -> dict:
    """``{"pitch": (-0.15, 0.15), ...}`` with every bound multiplied by ``scale``."""
    return {k: (float(lo) * scale, float(hi) * scale) for k, (lo, hi) in ranges.items()}


def perturb_seed(scale: float) -> int:
    """Torch seed for one perturbation level: identical start states in every run."""
    return EVAL_SEED + int(round(scale * 1000))


def list_checkpoints(run_dir: str | Path, algo: str) -> list[tuple[int, Path]]:
    """Numbered checkpoints of a run, sorted by index (``best_agent.pt`` is ignored)."""
    pattern, sub = _CKPT_PATTERNS[algo]
    folder = Path(run_dir, sub) if sub else Path(run_dir)
    if not folder.is_dir():
        return []
    found = []
    for path in folder.iterdir():
        match = pattern.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def select_checkpoints(
    checkpoints: list[tuple[int, Path]], spec: str = "all"
) -> list[tuple[int, Path]]:
    """``all`` | ``final`` | ``N`` (every N-th checkpoint, always incl. the final one)."""
    if not checkpoints or spec == "all":
        return list(checkpoints)
    if spec == "final":
        return [checkpoints[-1]]
    every = int(spec)
    if every <= 0:
        raise ValueError("checkpoint stride must be > 0")
    chosen = checkpoints[::every]
    if chosen[-1] != checkpoints[-1]:
        chosen.append(checkpoints[-1])
    return chosen


def flatten_record(record: dict) -> dict:
    """Nested ``episode_reward`` / ``terminations`` dicts -> ``rew/<term>`` /
    ``term/<term>`` columns for CSV."""
    flat = {
        k: v for k, v in record.items() if k not in ("episode_reward", "terminations")
    }
    for term, value in (record.get("episode_reward") or {}).items():
        flat[f"rew/{term}"] = value
    for term, value in (record.get("terminations") or {}).items():
        flat[f"term/{term}"] = value
    return flat


def write_eval_outputs(out_dir: Path, meta: dict, records: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(
        json.dumps({"meta": meta, "records": records}, indent=2, default=float)
    )
    rows = [flatten_record(r) for r in records]
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with open(out_dir / "eval.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _nanmean(values: torch.Tensor) -> float:
    values = values[~torch.isnan(values)]
    return float(values.mean()) if values.numel() else float("nan")


# ---------------------------------------------------------------------------
# Env cfg
# ---------------------------------------------------------------------------


def prepare_eval_env_cfg(
    env_cfg,
    *,
    num_envs: int,
    episode_length_s: float | None = None,
    seed: int | None = None,
    video: bool = False,
) -> None:
    """Turn a ``*-Train`` env cfg into the fixed evaluation condition (in place)."""
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.seed = EVAL_SEED if seed is None else int(seed)
    if episode_length_s is not None:
        env_cfg.episode_length_s = float(episode_length_s)
    curriculum = getattr(env_cfg, "curriculum", None)
    if curriculum is not None:
        for name, value in list(vars(curriculum).items()):
            if value is not None and not name.startswith("_"):
                setattr(curriculum, name, None)
    commands = getattr(env_cfg, "commands", None)
    command = getattr(commands, COMMAND_NAME, None) if commands is not None else None
    if command is not None:
        command.rel_standing_envs = 0.0
    if video:
        balance = command is None
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = BALANCE_VIDEO_EYE if balance else VIDEO_EYE
        env_cfg.viewer.lookat = BALANCE_VIDEO_LOOKAT if balance else VIDEO_LOOKAT
        env_cfg.viewer.resolution = VIDEO_RESOLUTION


# ---------------------------------------------------------------------------
# Policy backends
# ---------------------------------------------------------------------------


class _PpoPolicy:
    def __init__(self, env, agent_cfg) -> None:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        self.env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        self.runner = OnPolicyRunner(
            self.env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
        )
        self._policy = None
        self._obs = None

    def load(self, path: Path) -> None:
        self.runner.load(str(path))
        self._policy = self.runner.get_inference_policy(
            device=self.env.unwrapped.device
        )

    def reset(self) -> None:
        self.env.reset()
        self._obs = self.env.get_observations()

    def act(self) -> torch.Tensor:
        return self._policy(self._obs)

    def step(self, actions: torch.Tensor) -> None:
        self._obs, _, _, _ = self.env.step(actions)


class _SacPolicy:
    def __init__(self, env, agent_cfg: dict) -> None:
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from play_agent_skrl import prepare_skrl_eval_cfg
        from train_agent_skrl import MarkRunner, attach_sac_entropy_checkpoint_hook

        self.env = SkrlVecEnvWrapper(env, ml_framework="torch")
        self.runner = MarkRunner(self.env, prepare_skrl_eval_cfg(agent_cfg))
        attach_sac_entropy_checkpoint_hook(self.runner.agent)
        self._obs = None
        self._states = None

    def load(self, path: Path) -> None:
        self.runner.agent.load(str(path))
        self.runner.agent.enable_training_mode(False, apply_to_models=True)

    def reset(self) -> None:
        # skrl's Isaac Lab wrapper only resets the env on its first reset() call.
        self.env._reset_once = True
        self._obs, _ = self.env.reset()
        self._states = self.env.state()

    def act(self) -> torch.Tensor:
        outputs = self.runner.agent.act(
            self._obs, self._states, timestep=0, timesteps=0
        )
        return outputs[-1].get("mean_actions", outputs[0])

    def step(self, actions: torch.Tensor) -> None:
        self._obs, *_ = self.env.step(actions)
        self._states = self.env.state()


def _load_run_agent_cfg(run_dir: Path, algo: str, agent_cfg):
    """SAC: prefer the run's own ``params/agent.yaml`` (model extras must match the checkpoint)."""
    if algo != "sac":
        return agent_cfg
    params = run_dir / "params" / "agent.yaml"
    if not params.is_file():
        return agent_cfg
    from isaaclab.utils.io import load_yaml

    return copy.deepcopy(load_yaml(str(params)))


def _make_policy(env, algo: str, agent_cfg):
    return _SacPolicy(env, agent_cfg) if algo == "sac" else _PpoPolicy(env, agent_cfg)


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def has_velocity_command(base_env) -> bool:
    """False for command-free tasks (e.g. mark_v3 stationary unicycle balance)."""
    manager = getattr(base_env, "command_manager", None)
    return manager is not None and COMMAND_NAME in manager.active_terms


_BASE_PERTURB_RANGES: dict[int, dict] = {}


def set_perturb_scale(base_env, scale: float) -> None:
    """Scale the training ``reset_base`` ranges (remembered on first use) by ``scale``."""
    term = base_env.event_manager.get_term_cfg(PERTURB_EVENT)
    base = _BASE_PERTURB_RANGES.setdefault(
        id(base_env),
        {k: copy.deepcopy(term.params[k]) for k in PERTURB_RANGE_KEYS},
    )
    for key in PERTURB_RANGE_KEYS:
        term.params[key] = scale_ranges(base[key], scale)


def base_perturb_ranges(base_env) -> dict:
    term = base_env.event_manager.get_term_cfg(PERTURB_EVENT)
    return _BASE_PERTURB_RANGES.get(
        id(base_env), {k: copy.deepcopy(term.params[k]) for k in PERTURB_RANGE_KEYS}
    )


def _set_forward_command(base_env, vx: float) -> None:
    if not has_velocity_command(base_env):
        return
    term = base_env.command_manager.get_term(COMMAND_NAME)
    term.cfg.ranges.lin_vel_x = (float(vx), float(vx))


@torch.inference_mode()
def rollout_level(policy, vx: float, perturb_scale: float | None = None) -> dict:
    """Run one episode per env at forward command ``vx`` and aggregate metrics.

    With ``perturb_scale`` the reset disturbance is scaled and the torch RNG is
    re-seeded first, so every checkpoint / run starts from the same states.
    """
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat

    base_env = policy.env.unwrapped
    _set_forward_command(base_env, vx)
    if perturb_scale is not None:
        set_perturb_scale(base_env, perturb_scale)
        torch.manual_seed(perturb_seed(perturb_scale))
    policy.reset()

    robot = base_env.scene["robot"]
    n = base_env.num_envs
    dev = base_env.device
    step_dt = float(base_env.step_dt)
    max_steps = int(base_env.max_episode_length)
    max_episode_s = float(base_env.max_episode_length_s)

    sensors = []
    for name in FOOT_SENSORS:
        try:
            sensors.append(base_env.scene[name])
        except KeyError:
            sensors = []
            break

    # Command-free tasks are scored against a zero (stand still) command.
    has_command = has_velocity_command(base_env)
    zero_cmd = torch.zeros(n, 3, device=dev)

    rm = base_env.reward_manager
    term_names = list(rm.active_terms)
    step_reward = getattr(rm, "_step_reward", None)
    tm = base_env.termination_manager
    done_names = list(tm.active_terms)
    done_counts = torch.zeros(len(done_names), device=dev)

    def zeros() -> torch.Tensor:
        return torch.zeros(n, device=dev)

    alive = torch.ones(n, dtype=torch.bool, device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    ep_len = torch.zeros(n, device=dev)
    valid_steps = zeros()
    sums = {
        k: zeros()
        for k in (
            "vel_err_xy",
            "vx_err",
            "yaw_rate_err",
            "vx",
            "power",
            "action_rate",
            "air_left",
            "air_right",
            "double_support",
            "flight",
        )
    }
    action_rate_steps = zeros()
    rew_sums = torch.zeros(n, len(term_names), device=dev)
    start_xy = robot.data.root_pos_w[:, :2].clone()
    last_xy = start_xy.clone()
    prev_actions = None

    for _ in range(max_steps):
        actions = policy.act()
        if prev_actions is not None:
            diff = ((actions - prev_actions) ** 2).sum(dim=1)
            sums["action_rate"] += diff * alive
            action_rate_steps += alive.float()
        prev_actions = actions.clone()

        policy.step(actions)
        terminated = base_env.reset_terminated.bool()
        time_out = base_env.reset_time_outs.bool()
        done = terminated | time_out

        # Rewards (and terminations) of this step are computed before the auto-reset.
        if step_reward is not None:
            rew_sums += step_reward * step_dt * alive.unsqueeze(1)
        ep_len += alive.float()
        fell |= alive & terminated
        ended = alive & done
        if ended.any():
            for i, name in enumerate(done_names):
                done_counts[i] += (tm.get_term(name).bool() & ended).sum()

        # Post-step robot state of done envs already belongs to the next episode.
        valid = alive & ~done
        vf = valid.float()
        cmd = (
            base_env.command_manager.get_command(COMMAND_NAME)
            if has_command
            else zero_cmd
        )
        vel_yaw = quat_apply_inverse(
            yaw_quat(robot.data.root_quat_w), robot.data.root_lin_vel_w
        )
        sums["vel_err_xy"] += torch.norm(cmd[:, :2] - vel_yaw[:, :2], dim=1) * vf
        sums["vx_err"] += torch.abs(cmd[:, 0] - vel_yaw[:, 0]) * vf
        sums["yaw_rate_err"] += (
            torch.abs(cmd[:, 2] - robot.data.root_ang_vel_w[:, 2]) * vf
        )
        sums["vx"] += vel_yaw[:, 0] * vf
        sums["power"] += (
            torch.abs(robot.data.applied_torque * robot.data.joint_vel).sum(dim=1) * vf
        )
        if sensors:
            air = [s.data.current_air_time[:, 0] > 0.0 for s in sensors]
            sums["air_left"] += air[0].float() * vf
            sums["air_right"] += air[1].float() * vf
            sums["double_support"] += (~air[0] & ~air[1]).float() * vf
            sums["flight"] += (air[0] & air[1]).float() * vf
        valid_steps += vf
        last_xy[valid] = robot.data.root_pos_w[valid, :2]

        alive &= ~done
        if not alive.any():
            break

    total_valid = float(valid_steps.sum().clamp(min=1.0))

    def pooled(key: str, denom: float = total_valid) -> float:
        return float(sums[key].sum()) / denom

    delta = last_xy - start_xy
    direction = math.copysign(1.0, vx) if vx != 0.0 else 0.0
    progress = delta[:, 0] * direction
    energy = sums["power"] * step_dt
    mass = float(robot.data.default_mass[0].sum())
    if direction != 0.0:
        cot = torch.where(
            progress.abs() > MIN_COT_DISTANCE_M,
            energy / (mass * GRAVITY * progress.abs().clamp(min=1e-6)),
            torch.full_like(progress, float("nan")),
        )
    else:
        cot = torch.full_like(progress, float("nan"))

    episode_reward = {
        name: float((rew_sums[:, i] / max_episode_s).mean())
        for i, name in enumerate(term_names)
    }
    gait_metric = None
    if GAIT_SWING_TERM in episode_reward and GAIT_AIR_TERM in episode_reward:
        gait_metric = (
            episode_reward[GAIT_SWING_TERM]
            + GAIT_AIR_WEIGHT * episode_reward[GAIT_AIR_TERM]
        )

    survived = ~fell
    return {
        "survival_rate": float(survived.float().mean()),
        "fall_rate": float(fell.float().mean()),
        "episode_length_s": float((ep_len * step_dt).mean()),
        "return": float(rew_sums.sum(dim=1).mean())
        if step_reward is not None
        else None,
        "vel_error_xy": pooled("vel_err_xy"),
        "vx_error": pooled("vx_err"),
        "yaw_rate_error": pooled("yaw_rate_err"),
        "mean_vx": pooled("vx"),
        "progress_m": float(progress.mean()),
        "lateral_drift_m": float(delta[:, 1].abs().mean()),
        "mean_power_w": pooled("power"),
        "cost_of_transport": _nanmean(cot),
        "action_rate": float(sums["action_rate"].sum())
        / float(action_rate_steps.sum().clamp(min=1.0)),
        "air_fraction_left": pooled("air_left") if sensors else None,
        "air_fraction_right": pooled("air_right") if sensors else None,
        "double_support_fraction": pooled("double_support") if sensors else None,
        "flight_fraction": pooled("flight") if sensors else None,
        "gait_metric": gait_metric,
        "episode_reward": episode_reward if step_reward is not None else {},
        # Fraction of episodes ended by each termination term (time_out = survived).
        "terminations": {
            name: float(done_counts[i]) / n for i, name in enumerate(done_names)
        },
        "robot_mass_kg": mass,
    }


# ---------------------------------------------------------------------------
# Entry points (called from scripts/agent.py)
# ---------------------------------------------------------------------------


def _run_context(run_dir, agent_entry_point: str):
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    algo = algo_from_entry_point(agent_entry_point)
    info = read_run_info(str(run_dir)) or {}
    if info.get("algo") and info["algo"] != algo:
        raise ValueError(
            f"run {run_dir.name} was trained with '{info['algo']}' but --agent selects '{algo}'"
        )
    return run_dir, algo, info


def eval_agent(
    simulation_app,
    env,
    task_name: str,
    agent_cfg,
    *,
    agent_entry_point: str,
    run_dir: str,
    checkpoints: str = "all",
    levels: tuple[float, ...] = DEFAULT_EVAL_LEVELS,
    perturb_scales: tuple[float, ...] | None = None,
) -> list[dict]:
    """Evaluate the selected checkpoints of ``run_dir`` at every level.

    Velocity tasks: one level per forward command in ``levels``. Command-free balance
    tasks: one level per reset-perturbation scale (``perturb_scales``, default
    :data:`DEFAULT_PERTURB_SCALES`).
    """
    run_dir, algo, info = _run_context(run_dir, agent_entry_point)
    ckpts = select_checkpoints(list_checkpoints(run_dir, algo), checkpoints)
    if not ckpts:
        raise FileNotFoundError(f"no {algo} checkpoints in {run_dir}")

    policy = _make_policy(env, algo, _load_run_agent_cfg(run_dir, algo, agent_cfg))
    base_env = policy.env.unwrapped
    scales: tuple[float | None, ...] = (None,)
    if not has_velocity_command(base_env):
        levels = (0.0,)
        scales = tuple(perturb_scales or DEFAULT_PERTURB_SCALES)
        print(f"[eval] balance task: reset-perturbation scales {list(scales)}")
    elif perturb_scales:
        print("[eval] velocity task: ignoring --eval_perturb_scales")
    steps_per = info.get("env_steps_per_log_step")
    meta = {
        "run_name": run_dir.name,
        "algo": algo,
        "seed": info.get("seed"),
        "task": task_name,
        "train_commit": (info.get("git") or {}).get("commit"),
        "eval_commit": git_state().get("commit"),
        "eval_started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "eval_seed": base_env.cfg.seed,
        "num_envs": base_env.num_envs,
        "episode_length_s": float(base_env.max_episode_length_s),
        "levels": list(levels),
        "perturb_scales": None if scales == (None,) else list(scales),
        "perturb_base_ranges": None
        if scales == (None,)
        else {
            k: {n: list(r) for n, r in v.items()}
            for k, v in base_perturb_ranges(base_env).items()
        },
        "deterministic_actions": True,
        "observation_noise": bool(
            getattr(base_env.cfg.observations.policy, "enable_corruption", False)
        ),
        "curriculum": "disabled",
    }
    out_dir = run_dir / EVAL_DIR
    records: list[dict] = []
    for index, path in ckpts:
        if not simulation_app.is_running():
            break
        policy.load(path)
        env_steps = (
            log_step_to_env_steps(algo, index, int(steps_per)) if steps_per else None
        )
        for vx in levels:
            for scale in scales:
                t0 = time.time()
                metrics = rollout_level(policy, vx, scale)
                level = {"command_vx": vx}
                if scale is not None:
                    level["perturb_scale"] = scale
                records.append(
                    {
                        "algo": algo,
                        "seed": info.get("seed"),
                        "run_name": run_dir.name,
                        "checkpoint": path.name,
                        "log_step": index,
                        "env_steps": env_steps,
                        **level,
                        **metrics,
                    }
                )
                tag = f"scale={scale:.2f}" if scale is not None else f"vx={vx:+.2f}"
                print(
                    f"[eval] {path.name} {tag} survival={metrics['survival_rate']:.3f} "
                    f"vel_err={metrics['vel_error_xy']:.3f} ({time.time() - t0:.1f}s)"
                )
        write_eval_outputs(out_dir, meta, records)
    print(f"[eval] wrote {out_dir / 'eval.json'} ({len(records)} records)")
    return records


def record_video(
    simulation_app,
    env,
    task_name: str,
    agent_cfg,
    *,
    agent_entry_point: str,
    run_dir: str,
    vx: float = DEFAULT_VIDEO_LEVEL,
    length_s: float = DEFAULT_VIDEO_LENGTH_S,
    checkpoint: str = "final",
) -> Path:
    """Render env 0 following the robot with the final (or chosen) checkpoint to mp4."""
    import imageio.v2 as imageio

    run_dir, algo, _info = _run_context(run_dir, agent_entry_point)
    ckpts = select_checkpoints(list_checkpoints(run_dir, algo), checkpoint)
    if not ckpts:
        raise FileNotFoundError(f"no {algo} checkpoints in {run_dir}")
    _index, path = ckpts[-1]

    policy = _make_policy(env, algo, _load_run_agent_cfg(run_dir, algo, agent_cfg))
    policy.load(path)
    base_env = policy.env.unwrapped
    scale = None
    if not has_velocity_command(base_env):
        vx = 0.0
        scale = DEFAULT_VIDEO_PERTURB_SCALE
        set_perturb_scale(base_env, scale)
        torch.manual_seed(perturb_seed(scale))
    _set_forward_command(base_env, vx)
    policy.reset()

    fps = round(1.0 / float(base_env.step_dt))
    frames = []
    with torch.inference_mode():
        for _ in range(int(length_s * fps)):
            if not simulation_app.is_running():
                break
            policy.step(policy.act())
            frame = base_env.render()
            if frame is not None:
                frames.append(frame)
    if not frames:
        raise RuntimeError(
            "no frames rendered (launch with --enable_cameras / --video)"
        )

    out_dir = run_dir / EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "video.mp4"
    imageio.mimwrite(str(out), frames, fps=fps, macro_block_size=1)
    (out_dir / "video.json").write_text(
        json.dumps(
            {
                "checkpoint": path.name,
                "command_vx": vx,
                "perturb_scale": scale,
                "fps": fps,
                "frames": len(frames),
            },
            indent=2,
        )
    )
    print(f"[video] wrote {out} ({len(frames)} frames, {path.name}, vx={vx:+.2f})")
    return out
