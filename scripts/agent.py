"""Random-action / Train / Play / Check script for Mark tasks"""

# Import order is intentional: cli inserts motion_tests into sys.path.
# ruff: noqa: I001

import os
import sys

import gymnasium as gym
from cli import args_cli, simulation_app
from check_balance import check_balance
from check_motion import check_motion
from eval_agent import (
    DEFAULT_EVAL_NUM_ENVS,
    DEFAULT_VIDEO_NUM_ENVS,
    eval_agent,
    parse_levels,
    parse_scales,
    prepare_eval_env_cfg,
    record_video,
)
from isaaclab_tasks.utils.hydra import hydra_task_config
from play_agent import play_agent
from play_agent_skrl import play_agent_skrl
from random_agent import random_agent
from train_agent import train_agent
from train_agent_skrl import (
    infer_skrl_algorithm,
    resolve_skrl_checkpoint,
    train_agent_skrl,
)


def _is_skrl_agent(agent_key: str) -> bool:
    return agent_key.startswith("skrl")


_HYDRA_AGENT_KEY = (
    "rsl_rl_cfg_entry_point" if args_cli.task.endswith("-RA") else args_cli.agent
)


_SAC_DEFAULT_MAX_ENVS = 2048


@hydra_task_config(args_cli.task, _HYDRA_AGENT_KEY)
def main(env_cfg, agent_cfg):
    use_skrl = _is_skrl_agent(_HYDRA_AGENT_KEY)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    elif (
        use_skrl
        and args_cli.task.endswith("-Train")
        and env_cfg.scene.num_envs > _SAC_DEFAULT_MAX_ENVS
    ):
        # Cap default SAC num_envs to 2048 on 12 GB VRAM unless explicitly overridden
        env_cfg.scene.num_envs = _SAC_DEFAULT_MAX_ENVS

    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    if use_skrl:
        if args_cli.seed is not None:
            agent_cfg["seed"] = args_cli.seed
        if "seed" in agent_cfg:
            env_cfg.seed = agent_cfg["seed"]
    else:
        if args_cli.seed is not None:
            agent_cfg.seed = args_cli.seed
        if getattr(agent_cfg, "seed", None) is not None:
            env_cfg.seed = agent_cfg.seed
        if args_cli.resume:
            agent_cfg.resume = True
        if args_cli.load_run is not None:
            agent_cfg.load_run = args_cli.load_run
        if args_cli.checkpoint is not None:
            agent_cfg.load_checkpoint = args_cli.checkpoint

    if use_skrl and (args_cli.task.endswith("-Play") or args_cli.resume):
        logs_root = os.environ.get("MARK_LOGS_ROOT", "logs")
        skrl_log_root = os.path.abspath(
            os.path.join(
                logs_root, "skrl", agent_cfg["agent"]["experiment"]["directory"]
            )
        )
        resolve_skrl_checkpoint(
            skrl_log_root,
            algorithm=infer_skrl_algorithm(_HYDRA_AGENT_KEY),
            load_run=args_cli.load_run,
            checkpoint=args_cli.checkpoint,
            task_name=args_cli.task,
        )

    eval_mode = args_cli.eval_run_dir is not None
    if eval_mode:
        default_envs = (
            DEFAULT_VIDEO_NUM_ENVS if args_cli.video else DEFAULT_EVAL_NUM_ENVS
        )
        prepare_eval_env_cfg(
            env_cfg,
            num_envs=args_cli.num_envs or default_envs,
            episode_length_s=args_cli.eval_episode_s,
            seed=args_cli.seed,
            video=args_cli.video,
        )

    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")

    if eval_mode and args_cli.video:
        record_video(
            simulation_app,
            env,
            args_cli.task,
            agent_cfg,
            agent_entry_point=_HYDRA_AGENT_KEY,
            run_dir=args_cli.eval_run_dir,
            vx=args_cli.video_level,
            length_s=args_cli.video_length_s,
        )
    elif eval_mode:
        eval_agent(
            simulation_app,
            env,
            args_cli.task,
            agent_cfg,
            agent_entry_point=_HYDRA_AGENT_KEY,
            run_dir=args_cli.eval_run_dir,
            checkpoints=args_cli.eval_checkpoints,
            levels=parse_levels(args_cli.eval_levels),
            perturb_scales=(
                parse_scales(args_cli.eval_perturb_scales)
                if args_cli.eval_perturb_scales
                else None
            ),
        )
    elif args_cli.task in (
        "Mark-Flat-v1-Train",
        "Mark-Flat-v2-Train",
        "Mark-Flat-v2-SAC-Train",
        "Mark-Flat-v3-Train",
    ):
        if use_skrl:
            train_agent_skrl(
                simulation_app,
                env,
                args_cli.task,
                agent_cfg=agent_cfg,
                env_cfg=env_cfg,
                agent_entry_point=_HYDRA_AGENT_KEY,
                resume=args_cli.resume,
                load_run=args_cli.load_run,
                checkpoint=args_cli.checkpoint,
                headless=bool(getattr(args_cli, "headless", False)),
            )
        else:
            train_agent(
                simulation_app, env, args_cli.task, agent_cfg=agent_cfg, env_cfg=env_cfg
            )
    elif args_cli.task in (
        "Mark-Flat-v1-Play",
        "Mark-Flat-v2-Play",
        "Mark-Flat-v3-Play",
    ):
        if use_skrl:
            play_agent_skrl(
                simulation_app,
                env,
                args_cli.task,
                agent_cfg=agent_cfg,
                agent_entry_point=_HYDRA_AGENT_KEY,
                load_run=args_cli.load_run,
                checkpoint=args_cli.checkpoint,
            )
        else:
            play_agent(simulation_app, env, args_cli.task, agent_cfg=agent_cfg)
    elif args_cli.task == "Mark-Flat-v3-Check":
        passed = check_balance(simulation_app, env, args_cli.task)
        env.close()
        simulation_app.close()
        sys.exit(0 if passed else 1)
    elif args_cli.task in (
        "Mark-Flat-v1-Check",
        "Mark-Flat-v2-Check",
        "Mark-Flat-v3-Check",
    ):
        passed = check_motion(
            simulation_app,
            env,
            args_cli.task,
            agent_entry_point=_HYDRA_AGENT_KEY,
            load_run=args_cli.load_run,
            checkpoint=args_cli.checkpoint,
        )
        env.close()
        simulation_app.close()
        sys.exit(0 if passed else 1)
    else:
        env.reset()
        random_agent(simulation_app, env, args_cli.task)

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        if simulation_app.is_running():
            simulation_app.close()
