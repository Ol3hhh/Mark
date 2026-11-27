from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from ..mdp.symmetry import compute_symmetric_states as mark_symmetry


@configclass
class MarkPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    # Thesis PPO-vs-SAC budget: 2000 it * 24 steps * 2048 envs = 98.3M env steps,
    # equal to SAC's 96000 timesteps * 1024 envs (skrl_sac_cfg.yaml).
    max_iterations = 2000
    # 100 it * 24 * 2048 = 4.9M env steps = SAC checkpoint_interval 4800 * 1024 envs,
    # so both algorithms are checkpointed (and evaluated) at the same env-step grid.
    save_interval = 100
    experiment_name = "mark_v1_flat"

    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0,
            std_type="scalar",
        ),
    )

    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 512, 256],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            data_augmentation_func=mark_symmetry,
        ),
    )

    def __post_init__(self):
        super().__post_init__()
        for model in (self.actor, self.critic):
            for attr in (
                "stochastic",
                "init_noise_std",
                "noise_std_type",
                "state_dependent_std",
            ):
                if hasattr(model, attr):
                    delattr(model, attr)
