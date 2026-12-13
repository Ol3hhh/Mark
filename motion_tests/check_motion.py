from __future__ import annotations

import os

import torch
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner

DEFAULT_NUM_EPISODES = 5
DEFAULT_MIN_SURVIVAL_RATE = 0.8
DEFAULT_MAX_MEAN_LIN_VEL_ERROR = 0.4

COMMAND_NAME = "base_velocity"


def _run_rsl_rl_eval(
    simulation_app,
    env,
    task_name: str,
    logs_root: str,
    num_episodes: int,
    load_run: str | None,
    checkpoint: str | None,
):
    agent_cfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    run_filter = load_run if load_run is not None else agent_cfg.load_run
    ckpt_filter = checkpoint if checkpoint is not None else agent_cfg.load_checkpoint
    log_root = os.path.abspath(
        os.path.join(logs_root, "rsl_rl", agent_cfg.experiment_name)
    )
    resume_path = get_checkpoint_path(log_root, run_filter, ckpt_filter)

    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
    )
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=wrapped_env.unwrapped.device)

    base_env = wrapped_env.unwrapped
    robot = base_env.scene["robot"]

    fell_count = 0
    timeout_count = 0
    vel_error_sum = 0.0
    vel_error_steps = 0

    obs = wrapped_env.get_observations()
    while simulation_app.is_running() and (fell_count + timeout_count) < num_episodes:
        with torch.inference_mode():
            actions = policy(obs)
            obs, _rew, dones, extras = wrapped_env.step(actions)

            command_xy = base_env.command_manager.get_command(COMMAND_NAME)[:, :2]
            vel_yaw = quat_apply_inverse(
                yaw_quat(robot.data.root_quat_w), robot.data.root_lin_vel_w[:, :3]
            )
            vel_error_sum += torch.norm(command_xy - vel_yaw[:, :2], dim=1).sum().item()
            vel_error_steps += command_xy.shape[0]

        done_mask = dones.bool()
        time_outs = extras.get("time_outs")
        if time_outs is not None:
            time_outs = time_outs.bool()
            fell_mask = done_mask & ~time_outs
            timeout_mask = done_mask & time_outs
        else:
            fell_mask = done_mask
            timeout_mask = torch.zeros_like(done_mask)

        fell_count += int(fell_mask.sum().item())
        timeout_count += int(timeout_mask.sum().item())

    return resume_path, fell_count, timeout_count, vel_error_sum, vel_error_steps


def _run_skrl_eval(
    simulation_app,
    env,
    task_name: str,
    agent_entry_point: str,
    logs_root: str,
    num_episodes: int,
    load_run: str | None,
    checkpoint: str | None,
):
    import copy

    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from train_agent_skrl import MarkRunner

    agent_cfg = copy.deepcopy(load_cfg_from_registry(task_name, agent_entry_point))
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    if "memory" in agent_cfg and agent_cfg["memory"].get("memory_size", -1) > 16:
        agent_cfg["memory"]["memory_size"] = 16

    stem = agent_entry_point.split("_cfg")[0]
    if stem == "skrl":
        algorithm = "ppo"
    elif stem.startswith("skrl_"):
        algorithm = stem[len("skrl_") :].lower() or "ppo"
    else:
        algorithm = "sac"
    log_root = os.path.abspath(
        os.path.join(logs_root, "skrl", agent_cfg["agent"]["experiment"]["directory"])
    )

    if checkpoint is not None and os.path.isfile(checkpoint):
        resume_path = os.path.abspath(checkpoint)
    elif checkpoint is not None:
        run_dir = load_run if load_run is not None else rf".*_{algorithm}_torch.*"
        resume_path = get_checkpoint_path(
            log_root,
            run_dir=run_dir,
            checkpoint=checkpoint,
            other_dirs=["checkpoints"],
        )
    else:
        run_dir = load_run if load_run is not None else rf".*_{algorithm}_torch.*"
        try:
            resume_path = get_checkpoint_path(
                log_root,
                run_dir=run_dir,
                checkpoint=r"^agent_\d+\.pt$",
                other_dirs=["checkpoints"],
            )
        except ValueError:
            resume_path = get_checkpoint_path(
                log_root,
                run_dir=run_dir,
                checkpoint=r".*\.pt$",
                other_dirs=["checkpoints"],
            )

    wrapped_env = SkrlVecEnvWrapper(env, ml_framework="torch")
    runner = MarkRunner(wrapped_env, agent_cfg)
    if getattr(runner.agent, "log_entropy_coefficient", None) is not None and hasattr(
        runner.agent, "checkpoint_modules"
    ):
        from train_agent_skrl import attach_sac_entropy_checkpoint_hook

        attach_sac_entropy_checkpoint_hook(runner.agent)
    runner.agent.load(resume_path)
    runner.agent.enable_training_mode(False, apply_to_models=True)

    base_env = wrapped_env.unwrapped
    robot = base_env.scene["robot"]

    fell_count = 0
    timeout_count = 0
    vel_error_sum = 0.0
    vel_error_steps = 0

    obs, _ = wrapped_env.reset()
    states = wrapped_env.state()
    while simulation_app.is_running() and (fell_count + timeout_count) < num_episodes:
        with torch.inference_mode():
            outputs = runner.agent.act(obs, states, timestep=0, timesteps=0)
            actions = outputs[-1].get("mean_actions", outputs[0])
            obs, _rew, terminated, truncated, _extras = wrapped_env.step(actions)
            states = wrapped_env.state()

            command_xy = base_env.command_manager.get_command(COMMAND_NAME)[:, :2]
            vel_yaw = quat_apply_inverse(
                yaw_quat(robot.data.root_quat_w), robot.data.root_lin_vel_w[:, :3]
            )
            vel_error_sum += torch.norm(command_xy - vel_yaw[:, :2], dim=1).sum().item()
            vel_error_steps += command_xy.shape[0]

        term_mask = terminated.squeeze(-1).bool()
        trunc_mask = truncated.squeeze(-1).bool()
        fell_count += int((term_mask & ~trunc_mask).sum().item())
        timeout_count += int(trunc_mask.sum().item())

    return resume_path, fell_count, timeout_count, vel_error_sum, vel_error_steps


def check_motion(
    simulation_app,
    env,
    task_name,
    num_episodes: int = DEFAULT_NUM_EPISODES,
    min_survival_rate: float = DEFAULT_MIN_SURVIVAL_RATE,
    max_mean_lin_vel_error: float = DEFAULT_MAX_MEAN_LIN_VEL_ERROR,
    *,
    agent_entry_point: str = "rsl_rl_cfg_entry_point",
    load_run: str | None = None,
    checkpoint: str | None = None,
) -> bool:
    num_episodes = int(os.environ.get("CHECK_MOTION_NUM_EPISODES", num_episodes))
    min_survival_rate = float(
        os.environ.get("CHECK_MOTION_MIN_SURVIVAL_RATE", min_survival_rate)
    )
    max_mean_lin_vel_error = float(
        os.environ.get("CHECK_MOTION_MAX_LIN_VEL_ERROR", max_mean_lin_vel_error)
    )

    logs_root = os.environ.get("MARK_LOGS_ROOT", "logs")
    if agent_entry_point.startswith("skrl"):
        resume_path, fell_count, timeout_count, vel_error_sum, vel_error_steps = (
            _run_skrl_eval(
                simulation_app,
                env,
                task_name,
                agent_entry_point,
                logs_root,
                num_episodes,
                load_run,
                checkpoint,
            )
        )
    else:
        resume_path, fell_count, timeout_count, vel_error_sum, vel_error_steps = (
            _run_rsl_rl_eval(
                simulation_app,
                env,
                task_name,
                logs_root,
                num_episodes,
                load_run,
                checkpoint,
            )
        )

    total_episodes = fell_count + timeout_count
    survival_rate = (timeout_count / total_episodes) if total_episodes else 0.0
    mean_lin_vel_error = (
        vel_error_sum / vel_error_steps if vel_error_steps else float("inf")
    )

    passed = (
        total_episodes >= num_episodes
        and survival_rate >= min_survival_rate
        and mean_lin_vel_error <= max_mean_lin_vel_error
    )

    print(f"[check_motion] checkpoint: {resume_path}")
    print(
        f"[check_motion] episodes: {total_episodes}/{num_episodes} "
        f"(fell={fell_count}, timeout={timeout_count})"
    )
    print(
        f"[check_motion] survival_rate: {survival_rate:.3f} "
        f"(min required: {min_survival_rate:.3f})"
    )
    print(
        f"[check_motion] mean_lin_vel_error: {mean_lin_vel_error:.3f} "
        f"(max allowed: {max_mean_lin_vel_error:.3f})"
    )
    print(f"[check_motion] result: {'PASS' if passed else 'FAIL'}")

    return passed
