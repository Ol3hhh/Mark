"""Mark training agent invoke"""

import os
import time

from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
from run_info import (
    env_steps_per_log_step,
    finalize_run_info,
    make_run_name,
    write_run_info,
)


def train_agent(simulation_app, env, task_name, agent_cfg=None, env_cfg=None):
    if agent_cfg is None:
        agent_cfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")

    logs_root = os.environ.get("MARK_LOGS_ROOT", "logs")
    log_root = os.path.abspath(
        os.path.join(logs_root, "rsl_rl", agent_cfg.experiment_name)
    )
    seed = getattr(agent_cfg, "seed", None)
    log_dir = os.path.join(log_root, make_run_name("ppo", seed))

    resume_path = None
    if getattr(agent_cfg, "resume", False):
        resume_path = get_checkpoint_path(
            log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
        )

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    num_envs = int(env.num_envs)
    steps_per_it = env_steps_per_log_step("ppo", num_envs, agent_cfg.num_steps_per_env)

    if env_cfg is not None:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    write_run_info(
        log_dir,
        algo="ppo",
        library="rsl_rl",
        task=task_name,
        seed=seed,
        num_envs=num_envs,
        num_steps_per_env=int(agent_cfg.num_steps_per_env),
        env_steps_per_log_step=steps_per_it,
        planned_log_steps=int(agent_cfg.max_iterations),
        planned_env_steps=int(agent_cfg.max_iterations) * steps_per_it,
        resumed_from=resume_path,
    )

    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device
    )
    if resume_path is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)

    start_time = time.time()
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True
    )
    finalize_run_info(log_dir, time.time() - start_time)
