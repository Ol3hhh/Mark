import gymnasium as gym

from . import agents

gym.register(
    id="Mark-Flat-v2-Train",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mark_v2_env_cfg:MarkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MarkPPORunnerCfg",
        "skrl_sac_cfg_entry_point": f"{agents.__name__}:skrl_sac_cfg.yaml",
        "skrl_sac_cfg_refine_entry_point": f"{agents.__name__}:skrl_sac_refine_cfg.yaml",
    },
)

gym.register(
    id="Mark-Flat-v2-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mark_v2_env_cfg:MarkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MarkPPORunnerCfg",
        "skrl_sac_cfg_entry_point": f"{agents.__name__}:skrl_sac_cfg.yaml",
        "skrl_sac_cfg_refine_entry_point": f"{agents.__name__}:skrl_sac_refine_cfg.yaml",
    },
)

# SAC-only training MDP (see MarkEnvCfg_SAC). Evaluate SAC runs on Mark-Flat-v2-Train
# like PPO so eval metrics share one MDP.
gym.register(
    id="Mark-Flat-v2-SAC-Train",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mark_v2_env_cfg:MarkEnvCfg_SAC",
        "skrl_sac_cfg_entry_point": f"{agents.__name__}:skrl_sac_cfg.yaml",
        "skrl_sac_cfg_refine_entry_point": f"{agents.__name__}:skrl_sac_refine_cfg.yaml",
    },
)

# For enviroment tests RA- random agent
gym.register(
    id="Mark-Flat-v2-RA",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mark_v2_env_cfg:MarkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MarkPPORunnerCfg",
    },
)

gym.register(
    id="Mark-Flat-v2-Check",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mark_v2_env_cfg:MarkEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MarkPPORunnerCfg",
        "skrl_sac_cfg_entry_point": f"{agents.__name__}:skrl_sac_cfg.yaml",
    },
)
