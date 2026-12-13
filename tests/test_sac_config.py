"""Unit and contract tests for Mark SAC (skrl) configurations and CLI wiring.

Runs purely on CPU without Isaac Sim / Omniverse so GitHub Actions CI executes it.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import yaml
from helpers import REPO_ROOT

LOCOMOTION_DIR = REPO_ROOT / "source" / "mark_tasks" / "tasks" / "locomotion"

# num_envs used by training.sh for the thesis PPO-vs-SAC comparison.
THESIS_PPO_NUM_ENVS = 2048
THESIS_SAC_NUM_ENVS = 1024

SAC_STAGES = [
    ("mark_v1", "v1", "mark_v1_flat_sac", 7),
    ("mark_v2", "v2", "mark_v2_flat_sac", 15),
    ("mark_v3", "v3", "mark_v3_balance_sac", 13),
]


def _stage_paths(stage: str) -> tuple[Path, Path, Path]:
    base = LOCOMOTION_DIR / stage
    return (
        base / "agents" / "skrl_sac_cfg.yaml",
        base / "agents" / "rsl_rl_ppo_cfg.py",
        base / "__init__.py",
    )


def _load_sac_cfg(stage: str = "mark_v1") -> dict:
    sac_yaml, _, _ = _stage_paths(stage)
    assert sac_yaml.is_file(), f"Missing SAC config at {sac_yaml}"
    cfg = yaml.safe_load(sac_yaml.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    return cfg


def _parse_ppo_constants(stage: str = "mark_v1") -> dict:
    _, ppo_cfg, _ = _stage_paths(stage)
    tree = ast.parse(ppo_cfg.read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MarkPPORunnerCfg"
    )
    values: dict[str, object] = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(stmt.value)
                except ValueError:
                    if isinstance(stmt.value, ast.Call):
                        for kw in stmt.value.keywords:
                            if kw.arg in (
                                "hidden_dims",
                                "activation",
                                "gamma",
                                "max_grad_norm",
                            ):
                                values[f"{target.id}.{kw.arg}"] = ast.literal_eval(
                                    kw.value
                                )
    return values


@pytest.mark.parametrize("stage,_ver,_exp_dir,_act_dim", SAC_STAGES)
def test_sac_yaml_models_match_ppo_actor_and_twin_q_structure(
    stage: str, _ver: str, _exp_dir: str, _act_dim: int
):
    cfg = _load_sac_cfg(stage)
    ppo = _parse_ppo_constants(stage)

    models = cfg["models"]
    assert models["separate"] is True

    policy = models["policy"]
    assert policy["class"] == "GaussianMixin"
    assert policy["network"][0]["layers"] == ppo["actor.hidden_dims"]
    assert policy["network"][0]["activations"] == ppo["actor.activation"]
    assert policy["min_log_std"] >= -10.0  # avoids float32 NaN in Normal.log_prob
    squashed = (cfg.get("extras") or {}).get("squash_action_limit") is not None
    if squashed:
        assert (
            policy["output"] == "ACTIONS"
        )  # bound applied by MarkRunner's tanh squashing
    else:
        assert "tanh" in policy["output"] and "ACTIONS" in policy["output"]

    for critic_key in ("critic_1", "critic_2", "target_critic_1", "target_critic_2"):
        critic = models[critic_key]
        assert critic["class"] == "DeterministicMixin"
        assert critic["network"][0]["input"] == "concatenate([OBSERVATIONS, ACTIONS])"
        assert critic["output"] == "ONE"


@pytest.mark.parametrize("stage,_ver,exp_dir,act_dim", SAC_STAGES)
def test_sac_yaml_skrl2_schema_and_vram_budget(
    stage: str, _ver: str, exp_dir: str, act_dim: int
):
    cfg = _load_sac_cfg(stage)
    ppo = _parse_ppo_constants(stage)

    # skrl >= 2.0 SAC_CFG dataclass rejects unknown keys such as 'rollouts'
    agent = cfg["agent"]
    assert agent["class"] == "SAC"
    assert "rollouts" not in agent
    assert "observation_preprocessor" in agent
    assert agent["discount_factor"] == ppo["algorithm.gamma"]
    assert agent["grad_norm_clip"] == ppo["algorithm.max_grad_norm"]
    assert agent["random_timesteps"] == 0  # unbounded Box(-inf, inf) action space
    assert agent["learn_entropy"] is True
    assert agent["target_entropy"] < 0.0
    assert agent["experiment"]["directory"] == exp_dir
    assert agent["rewards_shaper_scale"] >= 1.0

    # skrl RandomMemory allocates (memory_size, num_envs, dim):
    # keep per-env memory_size VRAM-safe (< 2 GB at num_envs=2048) while >= 500k total transitions
    mem = cfg["memory"]
    assert mem["class"] == "RandomMemory"
    assert 256 <= mem["memory_size"] <= (8192 if stage == "mark_v1" else 4096)

    # Thesis protocol (training.sh) for every stage: PPO 2048 envs vs SAC 1024 envs
    # at an equal env-step budget, checkpointed on the same env-step grid.
    trainer = cfg["trainer"]
    assert trainer["class"] == "SequentialTrainer"
    ppo_steps = int(ppo["max_iterations"]) * int(ppo["num_steps_per_env"])
    assert trainer["timesteps"] * THESIS_SAC_NUM_ENVS == ppo_steps * THESIS_PPO_NUM_ENVS
    assert (
        agent["experiment"]["checkpoint_interval"] * THESIS_SAC_NUM_ENVS
        == int(ppo["save_interval"])
        * int(ppo["num_steps_per_env"])
        * THESIS_PPO_NUM_ENVS
    )
    if stage == "mark_v3":
        assert agent["target_entropy"] == pytest.approx(-0.5 * act_dim)
    if stage in ("mark_v1", "mark_v2"):
        assert cfg["extras"]["squash_action_limit"] == pytest.approx(2.5)
        assert cfg["extras"]["critic_layer_norm"] is True
        assert cfg["extras"]["actor_layer_norm"] is True
        assert cfg["extras"]["state_dependent_std"] is True
        assert cfg["extras"]["init_at_random_ep_len"] is True
        assert cfg["extras"]["symmetry_func"].endswith(":compute_symmetric_states")
        assert agent["rewards_shaper_scale"] == pytest.approx(2.5)
        assert agent["gradient_steps"] == 6
        assert agent["learning_starts"] >= 500
        assert agent["observation_preprocessor"] is None
    assert agent["learning_starts"] < trainer["timesteps"] // 10


def test_mark_v1_sac_policy_action_bound_and_entropy_targets():
    cfg = _load_sac_cfg("mark_v1")
    policy = cfg["models"]["policy"]
    # +-1.25 rad target offset covers >97% of PPO's walking action range without
    # saturating tanh; state-dependent log_std(s) + bound_loss_coef prevent lockup.
    assert policy["output"] == "ACTIONS"
    assert cfg["extras"]["squash_action_limit"] == pytest.approx(2.5)
    assert cfg["extras"]["critic_layer_norm"] is True
    assert cfg["extras"]["actor_layer_norm"] is True
    assert cfg["extras"]["state_dependent_std"] is True
    assert cfg["extras"]["init_at_random_ep_len"] is True
    assert policy["initial_log_std"] == pytest.approx(-1.3)
    assert policy["max_log_std"] == pytest.approx(-0.5)
    assert cfg["agent"]["target_entropy"] == pytest.approx(-1.0)
    assert cfg["agent"]["initial_entropy_value"] == pytest.approx(0.02)
    assert cfg["agent"]["learning_rate"] == pytest.approx([2.0e-4, 3.0e-4, 3.0e-4])


def _assert_mark_v2_sac_common(cfg: dict) -> None:
    policy = cfg["models"]["policy"]
    extras = cfg["extras"]
    assert policy["output"] == "ACTIONS"
    assert extras["squash_action_limit"] == pytest.approx(2.5)
    assert extras["critic_layer_norm"] is True
    assert extras["actor_layer_norm"] is True
    assert extras["state_dependent_std"] is True
    assert extras["init_at_random_ep_len"] is True
    assert extras["symmetry_func"].endswith(
        "mark_v2.mdp.symmetry:compute_symmetric_states"
    )
    assert extras["actor_update_interval"] == 2
    assert extras["bound_loss_coef"] == pytest.approx(0.3)
    assert policy["initial_log_std"] == pytest.approx(-1.3)
    assert cfg["agent"]["rewards_shaper_scale"] == pytest.approx(2.5)
    assert cfg["memory"]["memory_size"] == 4000
    assert cfg["trainer"]["timesteps"] == 96000  # thesis budget (= v1)


def _squashed_entropy_per_dim(sigma: float, limit: float = 2.5) -> float:
    """Small-sigma entropy of ``limit * tanh(u)``, ``u ~ N(0, sigma)`` (one action dim)."""
    import math

    return 0.5 * math.log(2 * math.pi * math.e) + math.log(sigma) + math.log(limit) - sigma**2


def test_mark_v2_sac_from_scratch_entropy_and_exploration():
    """Thesis (from-scratch) config: entropy auto-tuning must be able to operate."""
    cfg = _load_sac_cfg("mark_v2")
    _assert_mark_v2_sac_common(cfg)
    extras = cfg["extras"]
    agent = cfg["agent"]
    policy = cfg["models"]["policy"]
    assert extras["n_step"] == 5
    assert extras["explorer_fraction"] == pytest.approx(0.3)
    assert extras["explorer_scale"] == pytest.approx(1.8)
    assert "gait_replay_fraction" not in extras
    assert extras["min_alpha"] == pytest.approx(1.0e-4)
    assert extras["initial_target_entropy"] == pytest.approx(10.0)
    assert extras["target_entropy_anneal_steps"] == 60000
    assert extras["target_entropy_anneal_steps"] < cfg["trainer"]["timesteps"]
    assert policy["max_log_std"] == pytest.approx(-0.5)
    assert agent["target_entropy"] == pytest.approx(-1.0)
    assert agent["initial_entropy_value"] == pytest.approx(0.005)
    assert agent["learning_rate"] == pytest.approx([2.0e-4, 3.0e-4, 3.0e-4])
    # Final target must be reachable at a walking-scale sigma (v1 converges to ~0.13);
    # -7.5 (Haarnoja -0.5*15 without the log(2.5) squash term) needed sigma~0.06.
    act_dim = 15
    assert agent["target_entropy"] < act_dim * _squashed_entropy_per_dim(0.13)
    assert agent["target_entropy"] > act_dim * _squashed_entropy_per_dim(0.06)


def test_mark_v2_sac_refine_config_is_separate_entry_point():
    refine = LOCOMOTION_DIR / "mark_v2" / "agents" / "skrl_sac_refine_cfg.yaml"
    cfg = yaml.safe_load(refine.read_text(encoding="utf-8"))
    _assert_mark_v2_sac_common(cfg)
    extras = cfg["extras"]
    assert extras["n_step"] == 3
    assert extras["min_alpha"] == pytest.approx(0.001)
    assert extras["explorer_fraction"] == pytest.approx(0.1)
    assert extras["explorer_scale"] == pytest.approx(1.2)
    assert extras["gait_replay_fraction"] == pytest.approx(0.15)
    assert cfg["models"]["policy"]["max_log_std"] == pytest.approx(-1.0)
    assert cfg["agent"]["target_entropy"] == pytest.approx(-7.5)
    assert cfg["agent"]["learning_rate"] == pytest.approx([1.0e-4, 1.5e-4, 1.5e-4])
    init_src = (LOCOMOTION_DIR / "mark_v2" / "__init__.py").read_text(encoding="utf-8")
    # Key must keep the "skrl_sac_cfg" prefix so infer_skrl_algorithm() returns "sac".
    assert '"skrl_sac_cfg_refine_entry_point": f"{agents.__name__}:skrl_sac_refine_cfg.yaml"' in init_src


def test_mark_v3_sac_balance_infra_and_no_biped_extras():
    """mark_v3 is upright balance: Haarnoja entropy, PPO MLP, no gait/symmetry hacks."""
    cfg = _load_sac_cfg("mark_v3")
    ppo = _parse_ppo_constants("mark_v3")
    policy = cfg["models"]["policy"]
    extras = cfg["extras"]
    agent = cfg["agent"]

    assert policy["network"][0]["layers"] == ppo["actor.hidden_dims"] == [256, 256, 128]
    assert policy["network"][0]["activations"] == ppo["actor.activation"] == "elu"
    assert policy["output"] == "ACTIONS"
    assert extras["squash_action_limit"] == pytest.approx(2.5)
    assert extras["critic_layer_norm"] is True
    assert extras["actor_layer_norm"] is True
    assert extras["state_dependent_std"] is True
    assert extras["init_at_random_ep_len"] is True
    assert extras["n_step"] == 3
    assert extras["actor_update_interval"] == 2
    assert extras["min_alpha"] == pytest.approx(0.001)
    assert extras["bound_loss_coef"] == pytest.approx(0.3)
    assert extras["explorer_fraction"] == pytest.approx(0.1)
    assert extras["explorer_scale"] == pytest.approx(1.2)
    # Balance MDP: never wire biped gait replay or v1/v2 symmetry helpers.
    assert "gait_replay_fraction" not in extras
    assert "gait_replay_temperature" not in extras
    assert "gait_air_weight" not in extras
    assert "symmetry_func" not in extras
    assert "symmetry_loss_coef" not in extras

    assert policy["initial_log_std"] == pytest.approx(-1.3)
    assert policy["max_log_std"] == pytest.approx(-1.0)
    # Haarnoja -0.5 * 13 DoF policy joints
    assert agent["target_entropy"] == pytest.approx(-6.5)
    assert agent["initial_entropy_value"] == pytest.approx(0.02)
    assert agent["learning_rate"] == pytest.approx([1.0e-4, 1.5e-4, 1.5e-4])
    assert agent["rewards_shaper_scale"] == pytest.approx(2.5)
    assert agent["observation_preprocessor"] is None
    assert agent["experiment"]["directory"] == "mark_v3_balance_sac"
    assert cfg["memory"]["memory_size"] == 4000
    assert cfg["trainer"]["timesteps"] == 96000  # thesis budget (= v1, v2)


def test_sac_experiment_directories_are_unique_across_stages():
    dirs = [
        _load_sac_cfg(stage)["agent"]["experiment"]["directory"]
        for stage, *_ in SAC_STAGES
    ]
    assert len(dirs) == len(set(dirs))


@pytest.mark.parametrize("stage,ver,_exp_dir,_act_dim", SAC_STAGES)
def test_stage_init_registers_skrl_sac_entry_point_on_same_env(
    stage: str, ver: str, _exp_dir: str, _act_dim: int
):
    _, _, init_path = _stage_paths(stage)
    text = init_path.read_text(encoding="utf-8")
    for suffix in ("Train", "Play", "Check"):
        task_id = f"Mark-Flat-{ver}-{suffix}"
        block = text.split(f'id="{task_id}"')[1].split("gym.register(")[0]
        assert '"skrl_sac_cfg_entry_point"' in block
        assert "skrl_sac_cfg.yaml" in block
        assert '"rsl_rl_cfg_entry_point"' in block


def test_cli_and_agent_dispatch_skrl_sac():
    cli_text = (REPO_ROOT / "scripts" / "cli.py").read_text(encoding="utf-8")
    agent_text = (REPO_ROOT / "scripts" / "agent.py").read_text(encoding="utf-8")

    assert "--algorithm" in cli_text
    assert "skrl_sac_cfg_entry_point" in cli_text
    assert "train_agent_skrl" in agent_text
    assert "from play_agent_skrl import play_agent_skrl" in agent_text
    assert (
        '@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")' not in agent_text
    )
    assert "@hydra_task_config(args_cli.task, _HYDRA_AGENT_KEY)" in agent_text


def _load_skrl_script_helpers():
    """Import pure-Python helpers from scripts/{train,play}_agent_skrl.py with stubs."""
    saved: dict[str, types.ModuleType | None] = {}
    stub_names = [
        "isaaclab",
        "isaaclab.utils",
        "isaaclab.utils.io",
        "isaaclab_rl",
        "isaaclab_rl.skrl",
        "isaaclab_tasks",
        "isaaclab_tasks.utils",
        "isaaclab_tasks.utils.parse_cfg",
        "skrl",
        "skrl.utils",
        "skrl.utils.runner",
        "skrl.utils.runner.torch",
    ]
    for name in stub_names:
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        sys.modules[name] = mod

    sys.modules["isaaclab.utils.io"].dump_yaml = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    sys.modules["isaaclab_rl.skrl"].SkrlVecEnvWrapper = object  # type: ignore[attr-defined]
    sys.modules["isaaclab_tasks.utils"].get_checkpoint_path = lambda *_a, **_kw: ""  # type: ignore[attr-defined]
    sys.modules["isaaclab_tasks.utils.parse_cfg"].load_cfg_from_registry = (  # type: ignore[attr-defined]
        lambda *_a, **_kw: {}
    )
    sys.modules["skrl.utils.runner.torch"].Runner = object  # type: ignore[attr-defined]

    scripts_dir = str(REPO_ROOT / "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        spec_train = importlib.util.spec_from_file_location(
            "train_agent_skrl", Path(scripts_dir) / "train_agent_skrl.py"
        )
        assert spec_train and spec_train.loader
        train_mod = importlib.util.module_from_spec(spec_train)
        sys.modules["train_agent_skrl"] = train_mod
        spec_train.loader.exec_module(train_mod)

        spec_play = importlib.util.spec_from_file_location(
            "play_agent_skrl", Path(scripts_dir) / "play_agent_skrl.py"
        )
        assert spec_play and spec_play.loader
        play_mod = importlib.util.module_from_spec(spec_play)
        spec_play.loader.exec_module(play_mod)
        return train_mod, play_mod
    finally:
        sys.path.remove(scripts_dir)
        sys.modules.pop("train_agent_skrl", None)
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def test_skrl_helper_functions_pure_logic():
    train_mod, play_mod = _load_skrl_script_helpers()

    assert train_mod.infer_skrl_algorithm("skrl_sac_cfg_entry_point") == "sac"
    assert train_mod.infer_skrl_algorithm("skrl_cfg_entry_point") == "ppo"

    raw_cfg = _load_sac_cfg("mark_v2")
    eval_cfg = play_mod.prepare_skrl_eval_cfg(raw_cfg)
    assert eval_cfg["agent"]["experiment"]["write_interval"] == 0
    assert eval_cfg["agent"]["experiment"]["checkpoint_interval"] == 0
    assert eval_cfg["trainer"]["close_environment_at_exit"] is False
    assert eval_cfg["memory"]["memory_size"] == 16
    # Ensure input dict was not mutated
    assert raw_cfg["memory"]["memory_size"] == 4000

    # Verify SAC entropy checkpoint hook saves & restores log_entropy_coefficient
    import math
    from types import SimpleNamespace

    import torch

    fake_agent = SimpleNamespace(
        log_entropy_coefficient=torch.tensor([math.log(0.05)]),
        _entropy_coefficient=torch.tensor([0.05]),
        checkpoint_modules={},
    )
    train_mod.attach_sac_entropy_checkpoint_hook(fake_agent)
    hook = fake_agent.checkpoint_modules["log_entropy_coefficient"]
    fake_agent.log_entropy_coefficient.data.fill_(math.log(0.008))
    saved_sd = hook.state_dict()
    fake_agent.log_entropy_coefficient.data.fill_(math.log(0.05))
    hook.load_state_dict(saved_sd)
    assert torch.allclose(
        fake_agent._entropy_coefficient, torch.tensor([0.008]), atol=1e-6
    )

    with pytest.raises(FileNotFoundError, match="Train a SAC policy first"):
        train_mod.resolve_skrl_checkpoint("/nonexistent/path/mark_v2_flat_sac")


def test_skrl_env_info_scalars_are_tensorized_for_tensorboard():
    import torch

    train_mod, _ = _load_skrl_script_helpers()

    info = {
        "log": {
            "Curriculum/lin_vel_x/level": 1.0,
            "Episode_Termination/time_out": 0.5,
            "Episode_Reward/alive": torch.tensor(0.3),
            "flag": True,
        }
    }
    calls = []

    class FakeEnv:
        def step(self, actions):
            calls.append(actions)
            return "obs", "rew", "term", "trunc", info

    env = FakeEnv()
    train_mod.log_scalar_env_info(env)
    *_, out = env.step("a")
    assert calls == ["a"]
    log = out["log"]
    for key in ("Curriculum/lin_vel_x/level", "Episode_Termination/time_out"):
        assert isinstance(log[key], torch.Tensor) and log[key].numel() == 1
    assert log["Curriculum/lin_vel_x/level"].item() == 1.0
    assert log["flag"] is True
    assert train_mod.tensorize_log_info({}) == {}


def test_add_layer_norm_after_hidden_linears_only():
    import torch

    train_mod, _ = _load_skrl_script_helpers()

    class FakeCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net_container = torch.nn.Sequential(
                torch.nn.Linear(4, 8),
                torch.nn.ELU(),
                torch.nn.Linear(8, 6),
                torch.nn.ELU(),
            )
            self.output_layer = torch.nn.Linear(6, 1)

    critic = FakeCritic()
    first = critic.net_container[0]
    train_mod.add_layer_norm(critic)
    kinds = [type(m).__name__ for m in critic.net_container]
    assert kinds == ["Linear", "LayerNorm", "ELU", "Linear", "LayerNorm", "ELU"]
    assert critic.net_container[0] is first  # trained/initialized weights are kept
    assert critic.net_container[1].normalized_shape == (8,)
    assert isinstance(critic.output_layer, torch.nn.Linear)
    assert critic.output_layer(critic.net_container(torch.zeros(2, 4))).shape == (2, 1)

    # skrl >= 2.0 embeds the scalar output Linear(..., 1) at the end of net_container:
    # must NOT normalize the final scalar output head (which would collapse Q(s,a) to a constant).
    class EmbeddedOutputCritic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net_container = torch.nn.Sequential(
                torch.nn.Linear(4, 8),
                torch.nn.ELU(),
                torch.nn.Linear(8, 6),
                torch.nn.ELU(),
                torch.nn.Linear(6, 1),
            )

    emb = EmbeddedOutputCritic()
    train_mod.add_layer_norm(emb)
    emb_kinds = [type(m).__name__ for m in emb.net_container]
    assert emb_kinds == [
        "Linear",
        "LayerNorm",
        "ELU",
        "Linear",
        "LayerNorm",
        "ELU",
        "Linear",
    ]
    q_out = emb.net_container(torch.randn(16, 4))
    assert q_out.shape == (16, 1) and q_out.std().item() > 0.0


def test_squashed_gaussian_log_prob_matches_tanh_transformed_normal():
    import torch
    from torch.distributions import Normal, TransformedDistribution
    from torch.distributions.transforms import AffineTransform, TanhTransform

    train_mod, _ = _load_skrl_script_helpers()
    torch.manual_seed(0)
    limit = 2.0
    dist = Normal(torch.randn(64, 7), torch.rand(64, 7) + 0.1)
    pre_tanh = (dist.sample() * 0.5).clamp(-2.5, 2.5)
    ref = TransformedDistribution(dist, [TanhTransform(), AffineTransform(0.0, limit)])
    expected = ref.log_prob(limit * torch.tanh(pre_tanh.double()).float())
    got = train_mod.squashed_gaussian_log_prob(dist, pre_tanh, limit)
    assert got.shape == (64, 1)
    assert torch.allclose(got[:, 0], expected.sum(-1), atol=1e-2)
    assert torch.isfinite(
        train_mod.squashed_gaussian_log_prob(dist, pre_tanh * 100, limit)
    ).all()


def test_squashed_act_bounds_actions_and_mean():
    import torch

    train_mod, _ = _load_skrl_script_helpers()

    class FakePolicy:
        _g_min_log_std, _g_max_log_std = -5.0, 1.0

        def compute(self, inputs, role):
            n = inputs["observations"].shape[0]
            return torch.full((n, 7), 50.0), {"log_std": torch.full((7,), 3.0)}

    policy = FakePolicy()
    train_mod.make_squashed_act(policy, 2.0)
    actions, out = policy.act({"observations": torch.zeros(5, 3)})
    assert actions.abs().max() <= 2.0
    assert torch.allclose(out["mean_actions"], torch.full((5, 7), 2.0))
    assert torch.allclose(out["log_std"], torch.ones(7))
    assert out["log_prob"].shape == (5, 1)


def test_randomize_initial_episode_length_once_and_recomputes_obs():
    from types import SimpleNamespace

    import torch

    train_mod, _ = _load_skrl_script_helpers()
    torch.manual_seed(7)

    ep_buf = torch.zeros(32, dtype=torch.long)
    compute_calls = []

    def compute(update_history: bool = False):
        compute_calls.append(update_history)
        return {"policy": ep_buf.float().unsqueeze(1).repeat(1, 4)}

    unwrapped = SimpleNamespace(
        episode_length_buf=ep_buf,
        max_episode_length=1000,
        observation_manager=SimpleNamespace(compute=compute),
    )

    class FakeWrappedEnv:
        def __init__(self):
            self.unwrapped = unwrapped
            self._observations = torch.zeros(32, 4)

        def reset(self):
            return self._observations, {"ok": True}

    env = FakeWrappedEnv()
    train_mod.randomize_initial_episode_length(env)

    obs1, info1 = env.reset()
    assert info1 == {"ok": True}
    assert compute_calls == [True]
    assert (ep_buf >= 0).all() and (ep_buf < 1000).all()
    assert ep_buf.unique().numel() > 10
    assert torch.equal(obs1[:, 0], ep_buf.float())
    assert torch.equal(env._observations, obs1)

    # Subsequent reset() calls do not re-randomize episode_length_buf
    snapshot = ep_buf.clone()
    ep_buf.zero_()
    obs2, _ = env.reset()
    assert compute_calls == [True]
    assert torch.equal(ep_buf, torch.zeros_like(snapshot))
    assert obs2.shape == (32, 4)


def test_on_policy_obs_preprocessor_and_symmetry_replay_hooks():
    from types import SimpleNamespace

    import torch
    from tensordict import TensorDict

    train_mod, _ = _load_skrl_script_helpers()

    train_flags = []

    class FakePreproc:
        def forward(self, x, *, train: bool = False, no_grad: bool = True):
            del no_grad
            train_flags.append(train)
            return x * 2.0

    records = []
    agent = SimpleNamespace(
        training=True,
        _observation_preprocessor=FakePreproc(),
        _empty_preprocessor=object(),
        record_transition=lambda **kw: records.append(kw),
    )
    train_mod.make_on_policy_obs_preprocessor(agent)

    # Gradient-loop call with train=True must NOT update running stats
    out = agent._observation_preprocessor.forward(torch.ones(4, 3), train=True)
    assert train_flags == [False]
    assert torch.allclose(out, torch.full((4, 3), 2.0))

    # Live rollout record_transition updates stats once
    agent.record_transition(observations=torch.ones(4, 3))
    assert train_flags == [False, True]
    assert len(records) == 1

    # Symmetry hook mirrors ~50% of sampled transitions without mutating buffer tensors
    torch.manual_seed(0)
    raw_obs = torch.ones(64, 3)
    raw_next = torch.full((64, 3), 2.0)
    raw_act = torch.full((64, 2), 3.0)
    raw_rew = torch.ones(64, 1)
    raw_term = torch.zeros(64, 1, dtype=torch.bool)

    class FakeMem:
        def sample(self, **_kw):
            return [(raw_obs, None, raw_act, raw_rew, raw_next, None, raw_term)]

    def fake_sym(_env, obs=None, actions=None):
        obs_aug = TensorDict(
            {"policy": torch.cat([obs["policy"], -obs["policy"]], dim=0)},
            batch_size=[obs.batch_size[0] * 2],
        )
        act_aug = torch.cat([actions, -actions], dim=0)
        return obs_aug, act_aug

    mem = FakeMem()
    train_mod.attach_symmetry_replay_augmentation(mem, object(), fake_sym)
    obs_s, _, act_s, rew_s, next_s, _, _ = mem.sample(batch_size=64)[0]
    flipped = obs_s[:, 0] < 0
    assert 15 < int(flipped.sum().item()) < 49
    assert torch.equal(next_s[:, 0] < 0, flipped)
    assert torch.equal(act_s[:, 0] < 0, flipped)
    assert (rew_s == 1.0).all()
    assert (raw_obs == 1.0).all()  # underlying replay storage untouched


def test_state_dependent_policy_and_delayed_update():
    import torch

    train_mod, _ = _load_skrl_script_helpers()

    class FakeGaussianPolicy(torch.nn.Module):
        _g_min_log_std, _g_max_log_std = -3.5, -0.5

        def __init__(self):
            super().__init__()
            self.net_container = torch.nn.Sequential(
                torch.nn.Linear(6, 12),
                torch.nn.ELU(),
                torch.nn.Linear(12, 4),
            )
            self.log_std_parameter = torch.nn.Parameter(torch.full((4,), -2.0))

    pol = FakeGaussianPolicy()
    train_mod.add_layer_norm(pol)
    train_mod.make_state_dependent_policy(pol)
    train_mod.make_squashed_act(pol, 2.5)
    assert not pol.log_std_parameter.requires_grad
    actions, out = pol.act({"observations": torch.randn(8, 6)})
    assert actions.shape == (8, 4) and actions.abs().max() <= 2.5
    assert out["log_std"].shape == (8, 4)
    assert (out["log_std"] >= -3.5).all() and (out["log_std"] <= -0.5).all()
    assert out["pre_tanh_mean"].shape == (8, 4)


def test_mixed_explorer_rollout_and_ema_obs_norm():
    from types import SimpleNamespace

    import torch

    train_mod, _ = _load_skrl_script_helpers()
    torch.manual_seed(0)

    class ZeroPolicy:
        _g_min_log_std, _g_max_log_std = -3.5, -0.5

        def compute(self, inputs, role="policy"):
            del role
            obs = inputs["observations"]
            zeros = torch.zeros(obs.shape[0], 4)
            return zeros, {"log_std": torch.zeros_like(zeros)}

    records = []
    agent = SimpleNamespace(
        training=True,
        cfg=SimpleNamespace(random_timesteps=0, mixed_precision=False),
        _device_type="cpu",
        _observation_preprocessor=lambda x: x,
        _state_preprocessor=lambda s: s,
        policy=ZeroPolicy(),
        act=lambda *_a, **_kw: None,
        record_transition=lambda **kw: records.append(kw),
    )
    train_mod.attach_correlated_rollout_exploration(
        agent, rho=0.8, limit=2.5, explorer_fraction=0.25, explorer_scale=2.0
    )
    steps = [
        torch.atanh(
            (
                agent.act(torch.zeros(8, 3), None, timestep=t, timesteps=100)[0] / 2.5
            ).clamp(-0.999, 0.999)
        )
        for t in range(40)
    ]
    seq = torch.stack(steps, dim=0)  # (40, 8, 4)
    # First 6 envs are clean i.i.d. N(0, std); last 2 envs have lag-1 corr ~0.8 and ~2x std
    clean_std = seq[:, :6].std().item()
    clean_corr = ((seq[1:, :6] * seq[:-1, :6]).mean() / seq[:, :6].pow(2).mean()).item()
    exp_std = seq[:, 6:].std().item()
    exp_cov = ((seq[1:, 6:] * seq[:-1, 6:]).mean() / seq[:, 6:].pow(2).mean()).item()
    assert abs(clean_corr) < 0.25
    assert exp_std > 1.5 * clean_std
    assert exp_cov > 0.5
    agent.record_transition(
        terminated=torch.zeros(8, 1, dtype=torch.bool),
        truncated=torch.tensor([[False]] * 7 + [[True]]),
    )
    assert len(records) == 1


def test_n_step_replay_sampling_handles_falls_and_auto_reset_truncation():
    from types import SimpleNamespace

    import pytest
    import torch
    from skrl.memories.torch import RandomMemory

    train_mod, _ = _load_skrl_script_helpers()
    mem = RandomMemory(memory_size=16, num_envs=2, device="cpu", replacement=True)
    mem.create_tensor(name="observations", size=2, dtype=torch.float32)
    mem.create_tensor(name="actions", size=1, dtype=torch.float32)
    mem.create_tensor(name="rewards", size=1, dtype=torch.float32)
    mem.create_tensor(name="next_observations", size=2, dtype=torch.float32)
    mem.create_tensor(name="terminated", size=1, dtype=torch.bool)

    agent = SimpleNamespace(
        training=True,
        record_transition=lambda **kw: mem.add_samples(
            observations=kw["observations"],
            actions=kw["actions"],
            rewards=kw["rewards"],
            next_observations=kw["next_observations"],
            terminated=kw["terminated"],
        ),
    )
    train_mod.attach_n_step_replay_sampling(agent, mem, n_step=3, discount_factor=0.5)

    # Record 8 steps for 2 envs:
    # - env 0: never terminates/truncates, reward=1.0, obs=[t, 0], next_obs=[t+1, 0]
    # - env 1: step 2 pure truncation (next_obs=[999, 999] auto-reset!), step 5 termination (reward=-10)
    for t in range(8):
        obs = torch.tensor([[float(t), 0.0], [float(t), 1.0]])
        act = torch.tensor([[float(t)], [float(t)]])
        rew = torch.tensor([[1.0], [-10.0 if t == 5 else 2.0]])
        nxt = torch.tensor(
            [
                [float(t + 1), 0.0],
                [999.0, 999.0] if t == 2 else [float(t + 1), 1.0],
            ]
        )
        term = torch.tensor([[False], [t == 5]])
        trunc = torch.tensor([[False], [t == 2]])
        agent.record_transition(
            observations=obs,
            actions=act,
            rewards=rew,
            next_observations=nxt,
            terminated=term,
            truncated=trunc,
        )

    names = [
        "observations",
        "states",
        "actions",
        "rewards",
        "next_observations",
        "next_states",
        "terminated",
    ]
    obs_b, _, _, rew_b, nxt_b, _, term_b = mem.sample(names=names, batch_size=256)[0]
    disc_b = mem._last_boot_discount

    # Never leaks corrupted [999, 999] auto-reset observation into next_obs!
    assert (nxt_b[:, 0] < 100.0).all()

    # Env 0 always has full 3-step return: 1 + 0.5*1 + 0.25*1 = 1.75, disc = 0.125, next_obs = t0 + 3
    e0 = obs_b[:, 1] == 0.0
    assert torch.allclose(rew_b[e0], torch.full_like(rew_b[e0], 1.75))
    assert torch.allclose(disc_b[e0], torch.full_like(disc_b[e0], 0.125))
    assert torch.allclose(nxt_b[e0, 0], obs_b[e0, 0] + 3.0)
    assert (~term_b[e0]).all()

    # Env 1 starting at t0=1 stops cleanly before t=2 truncation: rew=2.0, disc=0.5, next_obs=2.0
    e1_t1 = (obs_b[:, 1] == 1.0) & (obs_b[:, 0] == 1.0)
    assert e1_t1.any()
    assert rew_b[e1_t1][0].item() == pytest.approx(2.0)
    assert disc_b[e1_t1][0].item() == pytest.approx(0.5)
    assert nxt_b[e1_t1, 0][0].item() == pytest.approx(2.0)

    # Env 1 starting at t0=4 hits t=5 fall: rew = 2.0 + 0.5*(-10.0) = -3.0, disc = 0.0, term = True
    e1_t4 = (obs_b[:, 1] == 1.0) & (obs_b[:, 0] == 4.0)
    assert e1_t4.any()
    assert rew_b[e1_t4][0].item() == pytest.approx(-3.0)
    assert disc_b[e1_t4][0].item() == pytest.approx(0.0)
    assert term_b[e1_t4].all()


_KNOWN_SAC_EXTRAS = {
    "critic_layer_norm",
    "actor_layer_norm",
    "state_dependent_std",
    "squash_action_limit",
    "weight_decay",
    "init_at_random_ep_len",
    "on_policy_obs_norm",
    "obs_norm_max_count",
    "rollout_noise_corr",
    "explorer_fraction",
    "explorer_scale",
    "gait_replay_fraction",
    "gait_replay_temperature",
    "gait_air_weight",
    "symmetry_func",
    "symmetry_loss_coef",
    "n_step",
    "initial_target_entropy",
    "target_entropy_anneal_steps",
    "actor_update_interval",
    "bound_loss_coef",
    "min_alpha",
}


@pytest.mark.parametrize("stage,_ver,_exp_dir,_act_dim", SAC_STAGES)
def test_sac_yaml_extras_block_is_known(
    stage: str, _ver: str, _exp_dir: str, _act_dim: int
):
    cfg = _load_sac_cfg(stage)
    assert set(cfg.get("extras", {})) <= _KNOWN_SAC_EXTRAS
    if stage == "mark_v1":
        assert cfg["extras"]["gait_replay_fraction"] == pytest.approx(0.3)
        assert cfg["extras"]["gait_replay_temperature"] == pytest.approx(2.0)
        assert cfg["extras"]["explorer_fraction"] == pytest.approx(0.3)
    elif stage == "mark_v3":
        # Balance stage must not inherit biped gait / symmetry extras.
        assert "gait_replay_fraction" not in cfg["extras"]
        assert "symmetry_func" not in cfg["extras"]


def test_gait_emphasized_n_step_replay_prefers_high_gait_slots():
    from types import SimpleNamespace

    import torch
    from skrl.memories.torch import RandomMemory

    train_mod, _ = _load_skrl_script_helpers()
    mem = RandomMemory(memory_size=16, num_envs=2, device="cpu", replacement=True)
    mem.create_tensor(name="observations", size=2, dtype=torch.float32)
    mem.create_tensor(name="actions", size=1, dtype=torch.float32)
    mem.create_tensor(name="rewards", size=1, dtype=torch.float32)
    mem.create_tensor(name="next_observations", size=2, dtype=torch.float32)
    mem.create_tensor(name="terminated", size=1, dtype=torch.bool)

    # Fake env: step gait score is high only for env 1.
    step_reward = torch.zeros(2, 3)
    step_reward[1, 0] = 1.0  # swing_foot_height
    reward_manager = SimpleNamespace(
        _step_reward=step_reward,
        active_terms=["swing_foot_height", "feet_air_time", "gait_contact"],
    )
    wrapped_env = SimpleNamespace(
        unwrapped=SimpleNamespace(reward_manager=reward_manager)
    )

    agent = SimpleNamespace(
        training=True,
        record_transition=lambda **kw: mem.add_samples(
            observations=kw["observations"],
            actions=kw["actions"],
            rewards=kw["rewards"],
            next_observations=kw["next_observations"],
            terminated=kw["terminated"],
        ),
    )
    train_mod.attach_n_step_replay_sampling(
        agent,
        mem,
        n_step=3,
        discount_factor=0.5,
        wrapped_env=wrapped_env,
        gait_replay_fraction=1.0,
        gait_replay_temperature=5.0,
    )

    for t in range(10):
        obs = torch.tensor([[float(t), 0.0], [float(t), 1.0]])
        act = torch.tensor([[0.0], [0.0]])
        rew = torch.tensor([[1.0], [1.0]])
        nxt = torch.tensor([[float(t + 1), 0.0], [float(t + 1), 1.0]])
        term = torch.zeros(2, 1, dtype=torch.bool)
        trunc = torch.zeros(2, 1, dtype=torch.bool)
        agent.record_transition(
            observations=obs,
            actions=act,
            rewards=rew,
            next_observations=nxt,
            terminated=term,
            truncated=trunc,
        )

    names = [
        "observations",
        "states",
        "actions",
        "rewards",
        "next_observations",
        "next_states",
        "terminated",
    ]
    obs_b, *_ = mem.sample(names=names, batch_size=256)[0]
    # obs[:, 1] encodes env id; with fraction=1 and high temp, almost all from env 1
    assert (obs_b[:, 1] == 1.0).float().mean().item() > 0.85
