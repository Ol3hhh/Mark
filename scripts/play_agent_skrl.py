"""Play / evaluate a trained skrl (SAC) checkpoint on Mark tasks."""

from __future__ import annotations

import copy
import os

import torch
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from train_agent_skrl import (
    MarkRunner,
    attach_sac_entropy_checkpoint_hook,
    infer_skrl_algorithm,
    resolve_skrl_checkpoint,
)


def prepare_skrl_eval_cfg(agent_cfg: dict) -> dict:
    """Return a copy of `agent_cfg` configured for inference-only evaluation."""
    cfg = copy.deepcopy(agent_cfg)
    cfg["trainer"]["close_environment_at_exit"] = False
    cfg["agent"]["experiment"]["write_interval"] = 0
    cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    if "memory" in cfg and cfg["memory"].get("memory_size", -1) > 16:
        cfg["memory"]["memory_size"] = 16
    return cfg


def play_agent_skrl(
    simulation_app,
    env,
    task_name: str,
    agent_cfg: dict | None = None,
    *,
    agent_entry_point: str = "skrl_sac_cfg_entry_point",
    load_run: str | None = None,
    checkpoint: str | None = None,
    ml_framework: str = "torch",
) -> None:
    """Load a skrl checkpoint and step deterministic actions until `simulation_app` closes."""
    if agent_cfg is None:
        agent_cfg = load_cfg_from_registry(task_name, agent_entry_point)

    cfg = prepare_skrl_eval_cfg(agent_cfg)
    algorithm = infer_skrl_algorithm(agent_entry_point)

    logs_root = os.environ.get("MARK_LOGS_ROOT", "logs")
    log_root = os.path.abspath(
        os.path.join(logs_root, "skrl", cfg["agent"]["experiment"]["directory"])
    )
    resume_path = resolve_skrl_checkpoint(
        log_root,
        algorithm=algorithm,
        ml_framework=ml_framework,
        load_run=load_run,
        checkpoint=checkpoint,
        task_name=task_name,
    )

    wrapped_env = SkrlVecEnvWrapper(env, ml_framework=ml_framework)
    runner = MarkRunner(wrapped_env, cfg)
    attach_sac_entropy_checkpoint_hook(runner.agent)
    print(f"[INFO]: Loading skrl model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    runner.agent.enable_training_mode(False, apply_to_models=True)

    obs, _ = wrapped_env.reset()
    states = wrapped_env.state()
    while simulation_app.is_running():
        with torch.inference_mode():
            outputs = runner.agent.act(obs, states, timestep=0, timesteps=0)
            actions = outputs[-1].get("mean_actions", outputs[0])
            obs, _, _, _, _ = wrapped_env.step(actions)
            states = wrapped_env.state()
