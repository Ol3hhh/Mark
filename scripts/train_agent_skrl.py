"""skrl (SAC / off-policy) training helper for Mark tasks."""

from __future__ import annotations

import copy
import math
import os
import time
import weakref
from datetime import UTC, datetime

import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from run_info import env_steps_per_log_step, finalize_run_info, write_run_info
from skrl.utils.runner.torch import Runner

CRITIC_ROLES = ("critic_1", "critic_2", "target_critic_1", "target_critic_2")


def add_layer_norm(model: torch.nn.Module) -> None:
    """Insert ``LayerNorm`` after every *hidden* ``Linear`` of ``Sequential`` containers.

    In skrl >= 2.0, ``deterministic_model(..., embed_output=True)`` places the terminal
    ``Linear(..., 1)`` output head as the last element of ``net_container`` (with no
    trailing activation and no separate ``output_layer``). Normalizing a 1-D scalar
    output collapses ``Q(s, a)`` to a constant bias (the root cause of ``expA_ln`` /
    ``expD_squash_ln`` collapse). Only ``Linear`` layers followed by another module in
    the container (i.e. hidden layers before activations) receive ``LayerNorm``.
    Lazy modules must already be initialized (``Model.init_state_dict``).
    """
    for name, child in list(model.named_children()):
        if not isinstance(child, torch.nn.Sequential):
            continue
        mods = list(child)
        layers = []
        for idx, layer in enumerate(mods):
            layers.append(layer)
            if isinstance(layer, torch.nn.Linear) and idx + 1 < len(mods):
                layers.append(
                    torch.nn.LayerNorm(layer.out_features, device=layer.weight.device)
                )
        setattr(model, name, torch.nn.Sequential(*layers))


def squashed_gaussian_log_prob(
    dist: torch.distributions.Normal, pre_tanh: torch.Tensor, limit: float
) -> torch.Tensor:
    """Log-density of ``limit * tanh(u)``, ``u ~ dist`` (SAC appendix C), summed over actions."""
    # log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u)), numerically stable
    log_det = 2.0 * (
        math.log(2.0) - pre_tanh - torch.nn.functional.softplus(-2.0 * pre_tanh)
    )
    log_prob = dist.log_prob(pre_tanh) - log_det - math.log(limit)
    return log_prob.sum(dim=-1, keepdim=True)


def make_state_dependent_policy(policy: torch.nn.Module) -> None:
    """Upgrade a skrl ``GaussianModel`` from global ``log_std_parameter`` to state-dependent ``log_std(s)``.

    Splits the terminal ``nn.Linear(hidden, act_dim)`` off ``policy.net_container`` into
    ``policy.mean_layer`` and adds a parallel ``policy.log_std_layer`` mapped smoothly
    into ``[min_log_std, max_log_std]`` via ``tanh`` (CleanRL / Dreamer / SpinUp style).
    Small orthogonal output initialization keeps initial ``mean(s) ~ 0`` around the
    robot's standing pose instead of saturating ``tanh`` at step 0.
    """
    container = getattr(policy, "net_container", None)
    if not isinstance(container, torch.nn.Sequential) or len(container) < 2:
        return
    mods = list(container)
    mean_head = mods[-1]
    if not isinstance(mean_head, torch.nn.Linear):
        return

    in_features, out_features = mean_head.in_features, mean_head.out_features
    device = mean_head.weight.device
    dtype = mean_head.weight.dtype

    min_ls = float(getattr(policy, "_g_min_log_std", -5.0))
    max_ls = float(getattr(policy, "_g_max_log_std", 2.0))
    log_std_param = getattr(policy, "log_std_parameter", None)
    if isinstance(log_std_param, torch.nn.Parameter):
        init_ls = float(log_std_param.detach().mean().item())
        log_std_param.requires_grad_(False)
    else:
        init_ls = 0.5 * (min_ls + max_ls)

    span = max(max_ls - min_ls, 1e-6)
    frac = max(-0.99, min(0.99, 2.0 * (init_ls - min_ls) / span - 1.0))
    init_raw_bias = math.atanh(frac)

    torch.nn.init.orthogonal_(mean_head.weight, gain=0.01)
    if mean_head.bias is not None:
        torch.nn.init.zeros_(mean_head.bias)

    log_std_layer = torch.nn.Linear(
        in_features, out_features, device=device, dtype=dtype
    )
    torch.nn.init.orthogonal_(log_std_layer.weight, gain=0.01)
    torch.nn.init.constant_(log_std_layer.bias, init_raw_bias)

    policy.net_container = torch.nn.Sequential(*mods[:-1])
    policy.mean_layer = mean_head
    policy.log_std_layer = log_std_layer

    def compute(inputs, role: str = ""):
        del role
        obs = inputs["observations"]
        features = policy.net_container(obs)
        mean = policy.mean_layer(features)
        raw_log_std = policy.log_std_layer(features)
        log_std = min_ls + 0.5 * (max_ls - min_ls) * (torch.tanh(raw_log_std) + 1.0)
        return mean, {"log_std": log_std}

    policy.compute = compute


def make_squashed_act(policy, limit: float):
    """Replace a skrl ``GaussianMixin.act`` by a tanh-squashed Gaussian bounded to ``±limit``.

    skrl's Gaussian samples ``mean + std * eps`` without squashing, so the sampled actions
    are unbounded and ``log_prob`` ignores the bound; SAC's critic then gets queried (and
    exploited) outside the action range. ``taken_actions`` is not supported (SAC never
    passes it).
    """

    def act(inputs, *, role: str = ""):
        mean, outputs = policy.compute(inputs, role)
        log_std = torch.clamp(
            outputs["log_std"], policy._g_min_log_std, policy._g_max_log_std
        )
        dist = torch.distributions.Normal(mean, log_std.exp())
        policy._g_distribution = dist
        pre_tanh = dist.rsample()
        outputs["log_std"] = log_std
        outputs["log_prob"] = squashed_gaussian_log_prob(dist, pre_tanh, limit)
        outputs["mean_actions"] = limit * torch.tanh(mean)
        outputs["pre_tanh_mean"] = mean
        return limit * torch.tanh(pre_tanh), outputs

    policy.act = act


def apply_adamw_weight_decay(agent, weight_decay: float) -> None:
    """Replace SAC's ``Adam`` optimizers with decoupled ``AdamW`` on hidden trunk weights.

    With ``LayerNorm`` after hidden ``Linear`` layers, gradients are orthogonal to the
    weight rows so ``||W||`` grows monotonically across hundreds of thousands of updates,
    shrinking effective step size ``lr / ||W||`` (plasticity loss across curriculum
    levels). Applying decoupled weight decay only to 2D hidden ``Linear`` weights keeps
    ``||W||`` bounded while leaving biases, ``LayerNorm`` affine params, and output
    heads unpenalized. Run inside :class:`MarkRunner` so train/play/check share
    identical optimizer param-group layouts for ``Agent.load``.
    """
    wd = float(weight_decay)
    if wd <= 0.0:
        return

    def _split_params(modules):
        decay, no_decay = [], []
        for mod in modules:
            if mod is None:
                continue
            container = getattr(mod, "net_container", None)
            last_prefix = None
            if (
                isinstance(container, torch.nn.Sequential)
                and len(container) > 0
                and isinstance(container[-1], torch.nn.Linear)
                and not hasattr(mod, "mean_layer")
            ):
                last_prefix = f"net_container.{len(container) - 1}."
            for name, param in mod.named_parameters():
                if not param.requires_grad:
                    continue
                if (
                    param.ndim >= 2
                    and name.startswith("net_container.")
                    and (last_prefix is None or not name.startswith(last_prefix))
                ):
                    decay.append(param)
                else:
                    no_decay.append(param)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": wd})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    if (
        getattr(agent, "policy_optimizer", None) is not None
        and getattr(agent, "policy", None) is not None
    ):
        lr_pi = agent.policy_optimizer.param_groups[0]["lr"]
        agent.policy_optimizer = torch.optim.AdamW(
            _split_params([agent.policy]), lr=lr_pi
        )
        if "policy_optimizer" in getattr(agent, "checkpoint_modules", {}):
            agent.checkpoint_modules["policy_optimizer"] = agent.policy_optimizer

    if (
        getattr(agent, "critic_optimizer", None) is not None
        and getattr(agent, "critic_1", None) is not None
    ):
        lr_q = agent.critic_optimizer.param_groups[0]["lr"]
        agent.critic_optimizer = torch.optim.AdamW(
            _split_params([agent.critic_1, getattr(agent, "critic_2", None)]), lr=lr_q
        )
        if "critic_optimizer" in getattr(agent, "checkpoint_modules", {}):
            agent.checkpoint_modules["critic_optimizer"] = agent.critic_optimizer


class MarkRunner(Runner):
    """skrl ``Runner`` with Mark-specific model options from the cfg's ``extras`` block.

    ``extras.critic_layer_norm: true`` adds ``LayerNorm`` to the hidden layers of the
    twin Q critics and their targets (not the scalar Q output).
    ``extras.actor_layer_norm: true`` adds ``LayerNorm`` to the hidden layers of the
    policy trunk (not the output heads).
    ``extras.state_dependent_std: true`` gives the SAC policy a state-dependent
    ``log_std(s)`` head alongside ``mean(s)``.
    ``extras.squash_action_limit: L`` makes the policy a tanh-squashed Gaussian with
    actions in ``[-L, L]`` (the policy's ``output`` must then be the raw ``ACTIONS``).
    ``extras.weight_decay: wd`` uses ``AdamW`` on hidden pre-LayerNorm trunk weights
    to preserve plasticity across multi-stage curriculum promotions.
    ``extras.init_at_random_ep_len: true`` randomizes initial ``episode_length_buf`` on
    training startup (applied in :func:`train_agent_skrl`; ignored in play/check).
    ``extras.on_policy_obs_norm: true`` updates ``RunningStandardScaler`` once per env
    step on live rollout observations rather than inside the replay gradient loop.
    ``extras.obs_norm_max_count: N`` caps Welford's ``current_count`` so normalizer
    statistics adapt smoothly as an EMA when curriculum speed ranges expand.
    ``extras.symmetry_func: "pkg.mod:fn"`` mirrors 50% of sampled replay transitions on
    the fly using the stage's ``compute_symmetric_states`` function (zero extra VRAM).
    ``extras.actor_update_interval: k`` updates the SAC actor + entropy every ``k``
    critic steps (REDQ / TD3 delayed policy updates).
    ``extras.bound_loss_coef: c`` regularizes pre-tanh policy means past ``±1.5`` so
    ``tanh`` gradients never vanish in saturation.
    ``extras.min_alpha: a`` sets a floor on SAC's entropy temperature ``alpha`` so
    swing-foot exploration does not collapse prematurely.
    Train, play and check must all build models through this class so checkpoints
    load with matching structures and identical action mapping.
    """

    def __init__(self, env, cfg: dict, **kwargs) -> None:
        cfg = copy.deepcopy(cfg)
        extras = cfg.pop("extras", None) or {}
        self._critic_layer_norm = bool(extras.get("critic_layer_norm", False))
        self._actor_layer_norm = bool(extras.get("actor_layer_norm", False))
        self._state_dependent_std = bool(extras.get("state_dependent_std", False))
        limit = extras.get("squash_action_limit")
        self._squash_action_limit = None if limit is None else float(limit)
        self._weight_decay = float(extras.get("weight_decay", 0.0) or 0.0)
        super().__init__(env, cfg, **kwargs)

    def _generate_models(self, env, cfg):
        models = super()._generate_models(env, cfg)
        for agent_models in models.values():
            if self._critic_layer_norm:
                for role in CRITIC_ROLES:
                    if role in agent_models:
                        add_layer_norm(agent_models[role])
            if "policy" in agent_models:
                if self._actor_layer_norm:
                    add_layer_norm(agent_models["policy"])
                if self._state_dependent_std:
                    make_state_dependent_policy(agent_models["policy"])
                if self._squash_action_limit is not None:
                    make_squashed_act(agent_models["policy"], self._squash_action_limit)
        return models

    def _generate_agent(self, env, cfg, models):
        agent = super()._generate_agent(env, cfg, models)
        if self._weight_decay > 0.0:
            apply_adamw_weight_decay(agent, self._weight_decay)
        return agent


class _SacEntropyCheckpointHook(torch.nn.Module):
    """Persists skrl SAC's `log_entropy_coefficient` tensor across save/load."""

    def __init__(self, sac_agent) -> None:
        super().__init__()
        try:
            self._agent_ref = weakref.ref(sac_agent)
        except TypeError:
            self._agent_ref = lambda: sac_agent

    def state_dict(self, *args, **kwargs):
        agent = self._agent_ref()
        if agent is None or getattr(agent, "log_entropy_coefficient", None) is None:
            return {}
        return {"log_alpha": agent.log_entropy_coefficient.detach().clone()}

    def load_state_dict(self, state_dict, strict: bool = True):
        agent = self._agent_ref()
        if (
            agent is not None
            and "log_alpha" in state_dict
            and getattr(agent, "log_entropy_coefficient", None) is not None
        ):
            with torch.no_grad():
                agent.log_entropy_coefficient.copy_(
                    state_dict["log_alpha"].to(agent.log_entropy_coefficient.device)
                )
                agent._entropy_coefficient = torch.exp(
                    agent.log_entropy_coefficient.detach()
                )


def attach_sac_entropy_checkpoint_hook(agent) -> None:
    """Register `log_entropy_coefficient` in `agent.checkpoint_modules` if present."""
    if getattr(agent, "log_entropy_coefficient", None) is not None and hasattr(
        agent, "checkpoint_modules"
    ):
        agent.checkpoint_modules["log_entropy_coefficient"] = _SacEntropyCheckpointHook(
            agent
        )


def tensorize_log_info(info: dict) -> dict:
    """Convert scalar ``info["log"]`` entries to tensors in place.

    skrl only tracks ``torch.Tensor`` values with one element, while Isaac Lab's
    curriculum/termination managers log ``Curriculum/*`` and ``Episode_Termination/*``
    as Python floats, which would otherwise never reach TensorBoard.
    """
    log = info.get("log") if isinstance(info, dict) else None
    if isinstance(log, dict):
        for key, value in log.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                log[key] = torch.tensor(float(value))
    return info


def log_scalar_env_info(wrapped_env) -> None:
    """Patch ``wrapped_env.step`` so every step's ``info`` goes through :func:`tensorize_log_info`."""
    step = wrapped_env.step

    def step_with_tensor_log(actions):
        *outputs, info = step(actions)
        return (*outputs, tensorize_log_info(info))

    wrapped_env.step = step_with_tensor_log


def randomize_initial_episode_length(wrapped_env) -> None:
    """Randomize ``episode_length_buf`` on the first ``reset()`` (matches RSL-RL ``init_at_random_ep_len``).

    Spreads parallel environments uniformly across ``[0, max_episode_length)`` and
    recomputes observations so periodic signals (e.g. ``gait_phase``) and early
    truncations are desynchronized from step 0 instead of phase-locking resets.
    """
    orig_reset = wrapped_env.reset
    randomized = False

    def reset_with_random_ep_len(*args, **kwargs):
        nonlocal randomized
        obs, info = orig_reset(*args, **kwargs)
        if not randomized:
            randomized = True
            unwrapped = getattr(wrapped_env, "unwrapped", None)
            ep_buf = getattr(unwrapped, "episode_length_buf", None)
            max_ep = int(getattr(unwrapped, "max_episode_length", 0) or 0)
            if isinstance(ep_buf, torch.Tensor) and max_ep > 1:
                ep_buf.copy_(torch.randint_like(ep_buf, high=max_ep))
                obs_mgr = getattr(unwrapped, "observation_manager", None)
                if obs_mgr is not None:
                    obs_dict = obs_mgr.compute(update_history=True)
                    if isinstance(obs_dict, dict):
                        if "policy" in obs_dict and isinstance(obs, torch.Tensor):
                            obs = obs_dict["policy"].reshape_as(obs)
                            if hasattr(wrapped_env, "_observations"):
                                wrapped_env._observations = obs
                        if (
                            "critic" in obs_dict
                            and getattr(wrapped_env, "_states", None) is not None
                        ):
                            wrapped_env._states = obs_dict["critic"].reshape_as(
                                wrapped_env._states
                            )
        return obs, info

    wrapped_env.reset = reset_with_random_ep_len


def make_on_policy_obs_preprocessor(agent, *, max_count: float | None = None) -> None:
    """Update ``agent._observation_preprocessor`` once per env step on live rollouts, not replay batches.

    skrl's SAC calls ``_observation_preprocessor(..., train=True)`` twice per gradient
    step on sampled replay batches (inflating Welford's ``current_count`` into the
    hundreds of millions on early falls) while ``act()`` calls ``train=False``.
    Moving ``train=True`` to ``record_transition`` keeps observation statistics aligned
    with the live rollout distribution while preserving checkpoint compatibility.
    When ``max_count`` is set, ``current_count`` is capped so Welford's update acts as
    an EMA after warmup and tracks curriculum velocity-range promotions smoothly.
    """
    preproc = getattr(agent, "_observation_preprocessor", None)
    if preproc is None or preproc == getattr(agent, "_empty_preprocessor", None):
        return
    orig_forward = preproc.forward
    orig_record = agent.record_transition
    cap = None if max_count is None or max_count <= 0 else float(max_count)

    def forward_eval_only(x, *, train: bool = False, **kwargs):
        del train
        return orig_forward(x, train=False, **kwargs)

    def record_with_live_stats(**kwargs):
        if getattr(agent, "training", False) and kwargs.get("observations") is not None:
            orig_forward(kwargs["observations"], train=True, no_grad=True)
            if cap is not None and isinstance(
                getattr(preproc, "current_count", None), torch.Tensor
            ):
                preproc.current_count.clamp_(max=cap)
        return orig_record(**kwargs)

    preproc.forward = forward_eval_only
    agent.record_transition = record_with_live_stats


def resolve_symmetry_callable(spec: str):
    """Import ``module:function`` string for left/right symmetry augmentation."""
    import importlib

    mod_name, fn_name = spec.split(":", 1)
    return getattr(importlib.import_module(mod_name), fn_name)


def read_step_gait_score(
    wrapped_env,
    *,
    num_envs: int,
    device,
    air_weight: float = 5.0,
) -> torch.Tensor:
    """Per-env step gait score from Isaac Lab ``RewardManager._step_reward`` (weight * term)."""
    score = torch.zeros(num_envs, 1, dtype=torch.float32, device=device)
    unwrapped = getattr(wrapped_env, "unwrapped", wrapped_env)
    reward_manager = getattr(unwrapped, "reward_manager", None)
    if reward_manager is None:
        return score
    step_reward = getattr(reward_manager, "_step_reward", None)
    term_names = getattr(reward_manager, "active_terms", None)
    if step_reward is None or term_names is None:
        return score
    name_to_idx = {name: i for i, name in enumerate(term_names)}
    swing_i = name_to_idx.get("swing_foot_height")
    air_i = name_to_idx.get("feet_air_time")
    gait_i = name_to_idx.get("gait_contact")
    if swing_i is not None:
        score = score + step_reward[:, swing_i].unsqueeze(-1)
    if air_i is not None:
        score = score + float(air_weight) * step_reward[:, air_i].unsqueeze(-1)
    if gait_i is not None:
        # Weak contribution: skating can still score ~0.7 here; swing/air dominate.
        score = score + 0.05 * step_reward[:, gait_i].unsqueeze(-1)
    return score


def attach_n_step_replay_sampling(
    agent,
    memory,
    *,
    n_step: int = 1,
    discount_factor: float = 0.99,
    wrapped_env=None,
    gait_replay_fraction: float = 0.0,
    gait_replay_temperature: float = 2.0,
    gait_air_weight: float = 5.0,
) -> None:
    """Sample exact ``n_step`` discounted returns directly on GPU from ``RandomMemory``'s ring.

    skrl's ``RandomMemory`` stores transitions in time-ordered ``(memory_size, num_envs, dim)``
    tensors. Computing ``n_step`` returns on the fly during GPU sampling propagates multi-step
    gait rewards (``feet_air_time``, ``swing_foot_height``, ``track_lin_vel_xy_exp``) across the
    swing phase with contraction ``gamma**n_step`` while keeping ``discount_factor`` unchanged,
    and avoids bootstrapping across Isaac Lab's in-place auto-reset on episode ``truncated``
    timeouts. Stores per-sample bootstrap discount on ``memory._last_boot_discount``.

    When ``gait_replay_fraction > 0`` and ``wrapped_env`` is set, a fraction of each batch
    is sampled proportional to ``exp(temperature * gait_score)`` so rare swing transitions
    are not drowned by skating timeouts in the off-policy buffer.
    """
    n = max(1, int(n_step))
    gamma = float(discount_factor)
    gait_frac = float(gait_replay_fraction)
    gait_temp = float(gait_replay_temperature)
    use_gait = gait_frac > 0.0 and wrapped_env is not None
    if n <= 1 and not use_gait:
        enable_fast_gpu_replay_sampling(memory)
        return

    mem_size = int(memory.memory_size)
    num_envs = int(memory.num_envs)
    trunc_ring = torch.zeros(
        (mem_size, num_envs, 1), dtype=torch.bool, device=memory.device
    )
    gait_ring = torch.zeros(
        (mem_size, num_envs, 1), dtype=torch.float32, device=memory.device
    )
    orig_record = agent.record_transition
    orig_sample = memory.sample

    def record_with_trunc(**kwargs):
        if getattr(agent, "training", False):
            idx = int(memory.memory_index)
            truncated = kwargs.get("truncated")
            observations = kwargs.get("observations")
            if (
                isinstance(truncated, torch.Tensor)
                and isinstance(observations, torch.Tensor)
                and observations.ndim == 2
                and observations.shape[0] == num_envs
            ):
                trunc_ring[idx].copy_(truncated.reshape(num_envs, 1).bool())
            if use_gait:
                gait_ring[idx].copy_(
                    read_step_gait_score(
                        wrapped_env,
                        num_envs=num_envs,
                        device=memory.device,
                        air_weight=gait_air_weight,
                    )
                )
        return orig_record(**kwargs)

    def _sample_time_env_ids(
        batch_size: int, avail: int, min_off: int, head: int, filled: bool
    ):
        dev = memory.device
        n_gait = round(batch_size * gait_frac) if use_gait else 0
        n_gait = min(batch_size, max(0, n_gait))
        n_uniform = batch_size - n_gait
        parts_t0 = []
        parts_env = []
        if n_uniform > 0:
            offsets_u = torch.randint(min_off, avail, (n_uniform,), device=dev)
            t0_u = ((head + offsets_u) % mem_size) if filled else offsets_u
            env_u = torch.randint(0, num_envs, (n_uniform,), device=dev)
            parts_t0.append(t0_u)
            parts_env.append(env_u)
        if n_gait > 0:
            # Valid start slots: same range as uniform offsets, scored by gait at t0.
            if filled:
                # offsets in [min_off, avail) map to absolute indices (head + off) % mem
                off = torch.arange(min_off, avail, device=dev)
                abs_t = (head + off) % mem_size
            else:
                abs_t = torch.arange(min_off, avail, device=dev)
            # (num_valid, num_envs) gait scores
            scores = gait_ring[abs_t, :, 0]
            logits = gait_temp * scores.reshape(-1)
            # Avoid all-zero collapse: add tiny uniform mass.
            logits = logits - logits.max()
            probs = torch.softmax(logits, dim=0)
            flat_idx = torch.multinomial(probs, n_gait, replacement=True)
            t_idx = flat_idx // num_envs
            env_g = flat_idx % num_envs
            t0_g = abs_t[t_idx]
            parts_t0.append(t0_g)
            parts_env.append(env_g)
        t0 = torch.cat(parts_t0, dim=0)
        env_ids = torch.cat(parts_env, dim=0)
        return t0, env_ids

    if n <= 1:
        # Gait-biased 1-step sampling without multi-step returns.
        enable_fast_gpu_replay_sampling(memory)
        fast_sample = memory.sample

        def record_gait_only(**kwargs):
            if getattr(agent, "training", False) and use_gait:
                gait_ring[int(memory.memory_index)].copy_(
                    read_step_gait_score(
                        wrapped_env,
                        num_envs=num_envs,
                        device=memory.device,
                        air_weight=gait_air_weight,
                    )
                )
            return orig_record(**kwargs)

        @torch.no_grad()
        def gait_biased_one_step(
            names: list[str],
            *,
            batch_size: int,
            mini_batches: int = 1,
            sequence_length: int = 1,
        ):
            if (
                sequence_length != 1
                or mini_batches != 1
                or not use_gait
                or gait_frac <= 0.0
            ):
                return fast_sample(
                    names=names,
                    batch_size=batch_size,
                    mini_batches=mini_batches,
                    sequence_length=sequence_length,
                )
            head = int(memory.memory_index)
            filled = bool(memory.filled)
            avail = mem_size if filled else max(head, 1)
            min_off = 0
            t0, env_ids = _sample_time_env_ids(batch_size, avail, min_off, head, filled)
            # Convert (t0, env) to flat skrl index: skrl stores env-major in sample_by_index
            # via RandomMemory layout (memory_size, num_envs, dim); use direct gather.
            expected = (
                "observations",
                "states",
                "actions",
                "rewards",
                "next_observations",
                "next_states",
                "terminated",
            )
            if tuple(names) != expected or memory.tensors.get("states") is not None:
                return fast_sample(
                    names=names,
                    batch_size=batch_size,
                    mini_batches=mini_batches,
                    sequence_length=sequence_length,
                )
            obs = memory.tensors["observations"][t0, env_ids]
            act = memory.tensors["actions"][t0, env_ids]
            rew = memory.tensors["rewards"][t0, env_ids]
            nxt = memory.tensors["next_observations"][t0, env_ids]
            term = memory.tensors["terminated"][t0, env_ids]
            memory._last_boot_discount = None
            return [(obs, None, act, rew, nxt, None, term)]

        agent.record_transition = record_gait_only
        memory.sample = gait_biased_one_step
        return

    agent.record_transition = record_with_trunc

    @torch.no_grad()
    def n_step_sample(
        names: list[str],
        *,
        batch_size: int,
        mini_batches: int = 1,
        sequence_length: int = 1,
    ):
        expected_names = (
            "observations",
            "states",
            "actions",
            "rewards",
            "next_observations",
            "next_states",
            "terminated",
        )
        head = int(memory.memory_index)
        filled = bool(memory.filled)
        if (
            sequence_length != 1
            or mini_batches != 1
            or tuple(names) != expected_names
            or memory.tensors.get("states") is not None
            or (not filled and head <= n)
            or mem_size <= n
        ):
            memory._last_boot_discount = None
            return orig_sample(
                names=names,
                batch_size=batch_size,
                mini_batches=mini_batches,
                sequence_length=sequence_length,
            )

        obs_t = memory.tensors["observations"]
        act_t = memory.tensors["actions"]
        rew_t = memory.tensors["rewards"]
        next_obs_t = memory.tensors["next_observations"]
        term_t = memory.tensors["terminated"].bool()

        avail = (mem_size - n + 1) if filled else (head - n + 1)
        min_off = 1 if avail > 1 else 0
        t0, env_ids = _sample_time_env_ids(batch_size, avail, min_off, head, filled)

        term0 = term_t[t0, env_ids]
        trunc0 = trunc_ring[t0, env_ids]
        pure_trunc0 = trunc0 & (~term0)
        if min_off >= 1 and pure_trunc0.any():
            t0 = torch.where(pure_trunc0.squeeze(-1), (t0 - 1) % mem_size, t0)
            term0 = term_t[t0, env_ids]
            trunc0 = trunc_ring[t0, env_ids]
            pure_trunc0 = trunc0 & (~term0)

        obs = obs_t[t0, env_ids]
        actions = act_t[t0, env_ids]
        acc_rew = rew_t[t0, env_ids].clone()
        next_obs = next_obs_t[t0, env_ids].clone()
        final_term = term0.clone()
        zero_disc = torch.zeros_like(acc_rew)
        boot_disc = torch.where(
            term0 | pure_trunc0, zero_disc, torch.full_like(acc_rew, gamma)
        )
        alive = (~term0) & (~trunc0)

        for k in range(1, n):
            tk = (t0 + k) % mem_size
            rk = rew_t[tk, env_ids]
            termk = term_t[tk, env_ids]
            trunck = trunc_ring[tk, env_ids]
            step_ok = alive & (~(trunck & (~termk)))
            acc_rew = torch.where(step_ok, acc_rew + boot_disc * rk, acc_rew)
            advance_obs = step_ok & (~termk)
            if advance_obs.any():
                next_obs = torch.where(advance_obs, next_obs_t[tk, env_ids], next_obs)
            final_term = final_term | (step_ok & termk)
            boot_disc = torch.where(
                step_ok,
                torch.where(termk, zero_disc, boot_disc * gamma),
                boot_disc,
            )
            alive = step_ok & (~termk) & (~trunck)

        memory._last_boot_discount = boot_disc
        return [(obs, None, actions, acc_rew, next_obs, None, final_term)]

    memory.sample = n_step_sample


def enable_fast_gpu_replay_sampling(memory) -> None:
    """Sample replay indices directly on ``memory.device`` with ``torch.randint``.

    skrl's ``RandomMemory.sample`` defaults to CPU ``torch.randperm(len(memory))`` (or CPU
    ``torch.randint`` when ``replacement=True``), which takes 250-500 ms per step once the
    buffer holds millions of transitions and triggers host-to-device copies on every slice.
    """
    orig_sample = memory.sample

    def fast_sample(
        names: list[str],
        *,
        batch_size: int,
        mini_batches: int = 1,
        sequence_length: int = 1,
    ):
        if sequence_length != 1 or mini_batches != 1 or not hasattr(memory, "device"):
            return orig_sample(
                names=names,
                batch_size=batch_size,
                mini_batches=mini_batches,
                sequence_length=sequence_length,
            )
        size = len(memory)
        indexes = torch.randint(0, size, (batch_size,), device=memory.device)
        memory.sampling_indexes = indexes
        return memory.sample_by_index(
            names=names, indexes=indexes, mini_batches=mini_batches
        )

    memory.sample = fast_sample


def attach_symmetry_replay_augmentation(memory, wrapped_env, symmetry_fn) -> None:
    """Mirror a random 50% subset of each sampled SAC replay batch on the fly (0 extra VRAM).

    Expects ``memory.sample`` for SAC's 7-tuple
    ``(observations, states, actions, rewards, next_observations, next_states, terminated)``
    with symmetric rewards/terminations and ``states is None``.
    """
    from tensordict import TensorDict

    orig_sample = memory.sample

    @torch.no_grad()
    def sample_with_symmetry(*args, **kwargs):
        batches = orig_sample(*args, **kwargs)
        out = []
        for batch in batches:
            if len(batch) != 7 or batch[1] is not None:
                out.append(batch)
                continue
            obs, states, actions, rewards, next_obs, next_states, terminated = batch
            n = obs.shape[0]
            mask = torch.rand(n, device=obs.device) < 0.5
            k = int(mask.sum().item())
            if k > 0:
                obs = obs.clone()
                next_obs = next_obs.clone()
                actions = actions.clone()
                both_obs = torch.cat([obs[mask], next_obs[mask]], dim=0)
                td = TensorDict({"policy": both_obs}, batch_size=[2 * k])
                obs_aug, act_aug = symmetry_fn(
                    wrapped_env, obs=td, actions=actions[mask]
                )
                mirrored_both = obs_aug["policy"][2 * k :]
                obs[mask] = mirrored_both[:k]
                next_obs[mask] = mirrored_both[k:]
                actions[mask] = act_aug[k:]
            out.append(
                (obs, states, actions, rewards, next_obs, next_states, terminated)
            )
        return out

    memory.sample = sample_with_symmetry


def attach_correlated_rollout_exploration(
    agent,
    *,
    rho: float = 0.0,
    limit: float | None = None,
    explorer_fraction: float = 1.0,
    explorer_scale: float = 1.0,
) -> None:
    """Use stationary AR(1) rollout exploration on an ``explorer_fraction`` subset of envs.

    At 50 Hz (``dt = 0.02 s``), i.i.d. white Gaussian noise changes sign every 20 ms and
    is low-pass filtered out by leg inertia before breaking foot contact, whereas applying
    high sustained noise to 100% of environments knocks rollouts over before 1000 steps
    and blocks survival-gated curriculum promotion (``window_success_rate >= 0.50``).
    Applying correlated ``eps_t = rho * eps_{t-1} + sqrt(1 - rho^2) * xi_t`` (scaled by
    ``explorer_scale``) only to the trailing ``explorer_fraction`` subset of parallel envs
    lets the main ``1 - explorer_fraction`` fleet execute clean SAC rollouts (reaching
    timeout and promoting the curriculum) while the explorer fleet continuously injects
    high-clearance swing trajectories and boundary-recovery transitions into the shared
    off-policy replay buffer.
    """
    corr = float(rho)
    frac = float(explorer_fraction)
    scale = float(explorer_scale)
    if corr <= 0.0 or corr >= 1.0 or limit is None or frac <= 0.0:
        return
    innov_scale = math.sqrt(1.0 - corr * corr)
    act_limit = float(limit)
    orig_act = agent.act
    orig_record = agent.record_transition
    eps_state: torch.Tensor | None = None

    def _split_counts(n_total: int) -> tuple[int, int]:
        if frac >= 1.0:
            return 0, n_total
        n_exp = min(n_total, max(1, round(n_total * frac))) if n_total > 1 else 0
        return n_total - n_exp, n_exp

    def act_correlated(
        observations: torch.Tensor,
        states: torch.Tensor | None,
        *,
        timestep: int,
        timesteps: int,
    ):
        nonlocal eps_state
        if not getattr(agent, "training", False) or timestep < int(
            agent.cfg.random_timesteps
        ):
            return orig_act(
                observations, states, timestep=timestep, timesteps=timesteps
            )
        inputs = {
            "observations": agent._observation_preprocessor(observations),
            "states": agent._state_preprocessor(states),
        }
        with torch.autocast(
            device_type=agent._device_type, enabled=agent.cfg.mixed_precision
        ):
            mean, outputs = agent.policy.compute(inputs, role="policy")
            log_std = torch.clamp(
                outputs["log_std"],
                agent.policy._g_min_log_std,
                agent.policy._g_max_log_std,
            )
            xi = torch.randn_like(mean)
            n_clean, n_exp = _split_counts(mean.shape[0])
            if n_exp <= 0:
                noise = xi
            else:
                xi_exp = xi[n_clean:]
                if eps_state is None or eps_state.shape != xi_exp.shape:
                    eps_state = xi_exp
                else:
                    eps_state = corr * eps_state + innov_scale * xi_exp
                if n_clean == 0:
                    noise = scale * eps_state
                else:
                    noise = torch.cat([xi[:n_clean], scale * eps_state], dim=0)
            pre_tanh = mean + log_std.exp() * noise
            dist = torch.distributions.Normal(mean, log_std.exp())
            outputs["log_std"] = log_std
            outputs["log_prob"] = squashed_gaussian_log_prob(dist, pre_tanh, act_limit)
            outputs["mean_actions"] = act_limit * torch.tanh(mean)
            outputs["pre_tanh_mean"] = mean
            actions = act_limit * torch.tanh(pre_tanh)
        return actions, outputs

    def record_and_reset_noise(**kwargs):
        nonlocal eps_state
        if eps_state is not None:
            terminated = kwargs.get("terminated")
            truncated = kwargs.get("truncated")
            if isinstance(terminated, torch.Tensor) and isinstance(
                truncated, torch.Tensor
            ):
                done = (terminated | truncated).reshape(-1)
                n_clean, n_exp = _split_counts(done.shape[0])
                if n_exp > 0:
                    exp_done = done[n_clean:]
                    if exp_done.any():
                        eps_state = eps_state.clone()
                        eps_state[exp_done] = torch.randn_like(eps_state[exp_done])
        return orig_record(**kwargs)

    agent.act = act_correlated
    agent.record_transition = record_and_reset_noise


def configure_sac_update(
    agent,
    *,
    actor_update_interval: int = 1,
    bound_loss_coef: float = 0.0,
    bound_threshold: float = 1.5,
    min_alpha: float = 0.0,
    initial_target_entropy: float | None = None,
    target_entropy_anneal_steps: int = 0,
    symmetry_loss_coef: float = 0.0,
    symmetry_fn=None,
    wrapped_env=None,
    squash_limit: float | None = None,
    n_step: int = 1,
) -> None:
    """Install REDQ/TD3 delayed policy updates, bound/symmetry losses, and entropy schedule.

    Critic + Polyak target updates run on every ``gradient_step`` so ``(Q1, Q2)`` stay
    fitted to the replay distribution, while the actor and entropy coefficient update
    every ``actor_update_interval`` critic steps. ``bound_loss_coef > 0`` adds a soft
    hinge penalty outside ``|pre_tanh_mean| > bound_threshold`` (plus mild ``1e-3`` L2)
    directly on pre-tanh means so ``tanh`` gradients never vanish in saturation.
    ``initial_target_entropy`` linearly anneals to ``agent._target_entropy`` over
    ``target_entropy_anneal_steps`` env steps so early rollouts explore both ``-X`` and
    ``+X`` velocity basins before tightening. ``symmetry_loss_coef > 0`` enforces
    left/right half-cycle mirror consistency ``pi(M_s(s)) == M_a(pi(s))`` on the actor.
    """
    import itertools

    import torch.nn.functional as F
    from tensordict import TensorDict

    interval = max(1, int(actor_update_interval))
    b_coef = float(bound_loss_coef)
    alpha_floor = float(min_alpha)
    log_alpha_min = math.log(alpha_floor) if alpha_floor > 0.0 else None
    final_te = float(getattr(agent, "_target_entropy", 0.0))
    init_te = None if initial_target_entropy is None else float(initial_target_entropy)
    anneal_steps = max(0, int(target_entropy_anneal_steps))
    sym_coef = float(symmetry_loss_coef)
    act_limit = None if squash_limit is None else float(squash_limit)
    use_sym_loss = (
        sym_coef > 0.0
        and symmetry_fn is not None
        and wrapped_env is not None
        and act_limit is not None
    )
    if (
        interval == 1
        and b_coef <= 0.0
        and log_alpha_min is None
        and (init_te is None or anneal_steps <= 0)
        and not use_sym_loss
        and int(n_step) <= 1
    ):
        return

    def update(*, timestep: int, timesteps: int) -> None:
        del timesteps
        n_steps = int(agent.cfg.gradient_steps)
        policy_loss = None
        entropy_loss = None
        pre_tanh_max = None
        std_mean = None
        sym_loss_val = None
        if init_te is not None and anneal_steps > 0:
            prog = min(1.0, max(0.0, float(timestep) / float(anneal_steps)))
            cur_target_entropy = init_te + prog * (final_te - init_te)
        else:
            cur_target_entropy = final_te

        for gradient_step in range(n_steps):
            (
                sampled_observations,
                sampled_states,
                sampled_actions,
                sampled_rewards,
                sampled_next_observations,
                sampled_next_states,
                sampled_terminated,
            ) = agent.memory.sample(
                names=agent._tensors_names, batch_size=agent.cfg.batch_size
            )[0]

            with torch.autocast(
                device_type=agent._device_type, enabled=agent.cfg.mixed_precision
            ):
                inputs = {
                    "observations": agent._observation_preprocessor(
                        sampled_observations, train=True
                    ),
                    "states": agent._state_preprocessor(sampled_states, train=True),
                }
                next_inputs = {
                    "observations": agent._observation_preprocessor(
                        sampled_next_observations, train=True
                    ),
                    "states": agent._state_preprocessor(
                        sampled_next_states, train=True
                    ),
                }

                with torch.no_grad():
                    next_actions, next_outputs = agent.policy.act(
                        next_inputs, role="policy"
                    )
                    next_log_prob = next_outputs["log_prob"]
                    target_q1_values, _ = agent.target_critic_1.act(
                        {**next_inputs, "taken_actions": next_actions},
                        role="target_critic_1",
                    )
                    target_q2_values, _ = agent.target_critic_2.act(
                        {**next_inputs, "taken_actions": next_actions},
                        role="target_critic_2",
                    )
                    target_q_values = (
                        torch.min(target_q1_values, target_q2_values)
                        - agent._entropy_coefficient * next_log_prob
                    )
                    boot_discount = getattr(agent.memory, "_last_boot_discount", None)
                    if boot_discount is not None:
                        target_values = (
                            sampled_rewards + boot_discount * target_q_values
                        )
                    else:
                        target_values = (
                            sampled_rewards
                            + agent.cfg.discount_factor
                            * sampled_terminated.logical_not()
                            * target_q_values
                        )

                critic_1_values, _ = agent.critic_1.act(
                    {**inputs, "taken_actions": sampled_actions}, role="critic_1"
                )
                critic_2_values, _ = agent.critic_2.act(
                    {**inputs, "taken_actions": sampled_actions}, role="critic_2"
                )
                critic_loss = (
                    F.mse_loss(critic_1_values, target_values)
                    + F.mse_loss(critic_2_values, target_values)
                ) / 2.0

            agent.critic_optimizer.zero_grad()
            agent.scaler.scale(critic_loss).backward()
            if agent.cfg.grad_norm_clip > 0:
                agent.scaler.unscale_(agent.critic_optimizer)
                torch.nn.utils.clip_grad_norm_(
                    itertools.chain(
                        agent.critic_1.parameters(), agent.critic_2.parameters()
                    ),
                    agent.cfg.grad_norm_clip,
                )
            agent.scaler.step(agent.critic_optimizer)

            do_actor = ((gradient_step + 1) % interval == 0) or (
                gradient_step == n_steps - 1
            )
            if do_actor:
                with torch.autocast(
                    device_type=agent._device_type, enabled=agent.cfg.mixed_precision
                ):
                    actions, outputs = agent.policy.act(inputs, role="policy")
                    log_prob = outputs["log_prob"]
                    pi_q1, _ = agent.critic_1.act(
                        {**inputs, "taken_actions": actions}, role="critic_1"
                    )
                    pi_q2, _ = agent.critic_2.act(
                        {**inputs, "taken_actions": actions}, role="critic_2"
                    )
                    policy_loss = (
                        agent._entropy_coefficient * log_prob - torch.min(pi_q1, pi_q2)
                    ).mean()
                    pre_tanh_mean = outputs.get("pre_tanh_mean")
                    if b_coef > 0.0 and pre_tanh_mean is not None:
                        excess = (pre_tanh_mean.abs() - bound_threshold).clamp(min=0.0)
                        bound_pen = (
                            b_coef * excess.square().mean()
                            + 1.0e-3 * pre_tanh_mean.square().mean()
                        )
                        policy_loss = policy_loss + bound_pen
                    if use_sym_loss and "mean_actions" in outputs:
                        n_b = sampled_observations.shape[0]
                        td_sym = TensorDict(
                            {"policy": sampled_observations}, batch_size=[n_b]
                        )
                        obs_aug, act_aug = symmetry_fn(
                            wrapped_env,
                            obs=td_sym,
                            actions=outputs["mean_actions"].detach(),
                        )
                        obs_mirrored = agent._observation_preprocessor(
                            obs_aug["policy"][n_b:], train=False
                        )
                        mean_mirrored_raw, _ = agent.policy.compute(
                            {"observations": obs_mirrored, "states": inputs["states"]},
                            role="policy",
                        )
                        mean_mirrored_pred = act_limit * torch.tanh(mean_mirrored_raw)
                        sym_loss = F.mse_loss(mean_mirrored_pred, act_aug[n_b:])
                        sym_loss_val = float(sym_loss.detach().item())
                        policy_loss = policy_loss + sym_coef * sym_loss
                    if pre_tanh_mean is not None:
                        pre_tanh_max = float(pre_tanh_mean.detach().abs().max().item())
                    if "log_std" in outputs:
                        std_mean = float(
                            outputs["log_std"].detach().exp().mean().item()
                        )

                agent.policy_optimizer.zero_grad()
                agent.scaler.scale(policy_loss).backward()
                if agent.cfg.grad_norm_clip > 0:
                    agent.scaler.unscale_(agent.policy_optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        agent.policy.parameters(), agent.cfg.grad_norm_clip
                    )
                agent.scaler.step(agent.policy_optimizer)

                if agent.cfg.learn_entropy:
                    with torch.autocast(
                        device_type=agent._device_type,
                        enabled=agent.cfg.mixed_precision,
                    ):
                        entropy_loss = -(
                            agent.log_entropy_coefficient
                            * (log_prob + cur_target_entropy).detach()
                        ).mean()
                    agent.entropy_optimizer.zero_grad()
                    agent.scaler.scale(entropy_loss).backward()
                    agent.scaler.step(agent.entropy_optimizer)
                    if log_alpha_min is not None:
                        agent.log_entropy_coefficient.data.clamp_(min=log_alpha_min)
                    agent._entropy_coefficient = torch.exp(
                        agent.log_entropy_coefficient.detach()
                    )

            agent.scaler.update()

            agent.target_critic_1.update_parameters(
                agent.critic_1, polyak=agent.cfg.polyak
            )
            agent.target_critic_2.update_parameters(
                agent.critic_2, polyak=agent.cfg.polyak
            )

            if agent.policy_scheduler and do_actor:
                agent.policy_scheduler.step()
            if agent.critic_scheduler:
                agent.critic_scheduler.step()

            if agent.write_interval > 0:
                if policy_loss is not None:
                    agent.track_data("Loss / Policy loss", policy_loss.item())
                agent.track_data("Loss / Critic loss", critic_loss.item())
                agent.track_data(
                    "Q-network / Q1 (max)", torch.max(critic_1_values).item()
                )
                agent.track_data(
                    "Q-network / Q1 (min)", torch.min(critic_1_values).item()
                )
                agent.track_data(
                    "Q-network / Q1 (mean)", torch.mean(critic_1_values).item()
                )
                agent.track_data(
                    "Q-network / Q2 (max)", torch.max(critic_2_values).item()
                )
                agent.track_data(
                    "Q-network / Q2 (min)", torch.min(critic_2_values).item()
                )
                agent.track_data(
                    "Q-network / Q2 (mean)", torch.mean(critic_2_values).item()
                )
                agent.track_data(
                    "Target / Target (max)", torch.max(target_values).item()
                )
                agent.track_data(
                    "Target / Target (min)", torch.min(target_values).item()
                )
                agent.track_data(
                    "Target / Target (mean)", torch.mean(target_values).item()
                )
                if pre_tanh_max is not None:
                    agent.track_data("Policy / Pre-tanh abs max", pre_tanh_max)
                if std_mean is not None:
                    agent.track_data("Policy / Std (mean)", std_mean)
                if sym_loss_val is not None:
                    agent.track_data("Loss / Symmetry loss", sym_loss_val)
                if agent.cfg.learn_entropy and entropy_loss is not None:
                    agent.track_data("Loss / Entropy loss", entropy_loss.item())
                    agent.track_data(
                        "Coefficient / Entropy coefficient",
                        agent._entropy_coefficient.item(),
                    )
                    if init_te is not None and anneal_steps > 0:
                        agent.track_data(
                            "Coefficient / Target entropy", cur_target_entropy
                        )
                if agent.policy_scheduler:
                    agent.track_data(
                        "Learning / Policy learning rate",
                        agent.policy_scheduler.get_last_lr()[0],
                    )
                if agent.critic_scheduler:
                    agent.track_data(
                        "Learning / Critic learning rate",
                        agent.critic_scheduler.get_last_lr()[0],
                    )

    agent.update = update


def infer_skrl_algorithm(agent_entry_point: str) -> str:
    """Extract short algorithm tag (e.g. 'sac', 'ppo') from gym registry key."""
    stem = agent_entry_point.split("_cfg")[0]
    if stem == "skrl":
        return "ppo"
    if stem.startswith("skrl_"):
        algo = stem[len("skrl_") :]
        return algo.lower() if algo else "ppo"
    return "sac"


def resolve_skrl_checkpoint(
    log_root: str,
    *,
    algorithm: str = "sac",
    ml_framework: str = "torch",
    load_run: str | None = None,
    checkpoint: str | None = None,
    task_name: str | None = None,
) -> str:
    """Resolve a skrl checkpoint path from explicit file or `<log_root>/<run>/checkpoints/`."""
    if checkpoint is not None and os.path.isfile(checkpoint):
        return os.path.abspath(checkpoint)

    if not os.path.isdir(log_root):
        train_task = (
            task_name.replace("-Play", "-Train").replace("-Check", "-Train")
            if task_name
            else "Mark-Flat-v1-Train"
        )
        raise FileNotFoundError(
            f"No skrl SAC runs found — directory does not exist: '{log_root}'. "
            f"Train a SAC policy first (e.g. `python scripts/agent.py "
            f"--task {train_task} --algorithm SAC --headless --num_envs 1024`)."
        )

    run_dir = load_run if load_run is not None else rf".*_{algorithm}_{ml_framework}.*"
    if checkpoint is not None:
        return get_checkpoint_path(
            log_root,
            run_dir=run_dir,
            checkpoint=checkpoint,
            other_dirs=["checkpoints"],
        )

    try:
        return get_checkpoint_path(
            log_root,
            run_dir=run_dir,
            checkpoint=r"^agent_\d+\.pt$",
            other_dirs=["checkpoints"],
        )
    except ValueError:
        return get_checkpoint_path(
            log_root,
            run_dir=run_dir,
            checkpoint=r".*\.pt$",
            other_dirs=["checkpoints"],
        )


def train_agent_skrl(
    simulation_app,
    env,
    task_name: str,
    agent_cfg: dict | None = None,
    *,
    env_cfg=None,
    agent_entry_point: str = "skrl_sac_cfg_entry_point",
    resume: bool = False,
    load_run: str | None = None,
    checkpoint: str | None = None,
    headless: bool = False,
    ml_framework: str = "torch",
) -> None:
    """Train a skrl agent (e.g. SAC) on an already-constructed Isaac Lab environment."""
    del simulation_app  # lifecycle owned by scripts/cli.py & scripts/agent.py

    if agent_cfg is None:
        agent_cfg = load_cfg_from_registry(task_name, agent_entry_point)

    cfg = copy.deepcopy(agent_cfg)
    algorithm = infer_skrl_algorithm(agent_entry_point)

    experiment_cfg = cfg["agent"]["experiment"]
    logs_root = os.environ.get("MARK_LOGS_ROOT", "logs")
    log_root = os.path.abspath(
        os.path.join(logs_root, "skrl", experiment_cfg["directory"])
    )

    resume_path = None
    if resume:
        resume_path = resolve_skrl_checkpoint(
            log_root,
            algorithm=algorithm,
            ml_framework=ml_framework,
            load_run=load_run,
            checkpoint=checkpoint,
            task_name=task_name,
        )

    seed = cfg.get("seed")
    run_name = (
        datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S")
        + f"_{algorithm}_{ml_framework}_seed{seed}"
    )
    if experiment_cfg.get("experiment_name"):
        run_name = f"{run_name}_{experiment_cfg['experiment_name']}"

    experiment_cfg["directory"] = log_root
    experiment_cfg["experiment_name"] = run_name
    log_dir = os.path.join(log_root, run_name)

    cfg["trainer"]["close_environment_at_exit"] = False
    cfg["trainer"]["headless"] = bool(headless)
    if (
        experiment_cfg.get("checkpoint_interval") == "auto"
        and 0 < int(cfg["trainer"]["timesteps"]) < 10
    ):
        experiment_cfg["checkpoint_interval"] = int(cfg["trainer"]["timesteps"])

    wrapped_env = SkrlVecEnvWrapper(env, ml_framework=ml_framework)
    log_scalar_env_info(wrapped_env)
    if (cfg.get("extras") or {}).get("init_at_random_ep_len", False):
        randomize_initial_episode_length(wrapped_env)

    # Guard batch_size for small smoke-test num_envs so replay sampling has enough transitions
    if "batch_size" in cfg["agent"]:
        warmup_steps = max(1, int(cfg["agent"].get("learning_starts", 0)) + 1)
        mem_cap = int(cfg.get("memory", {}).get("memory_size", warmup_steps))
        available_at_start = min(warmup_steps, mem_cap) * int(wrapped_env.num_envs)
        if cfg["agent"]["batch_size"] > available_at_start:
            print(
                f"[INFO]: Clamping SAC batch_size from {cfg['agent']['batch_size']} "
                f"to {available_at_start} for num_envs={wrapped_env.num_envs}."
            )
            cfg["agent"]["batch_size"] = available_at_start

    print(f"[INFO]: Logging skrl experiment in directory: {log_dir}")
    if env_cfg is not None:
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), cfg)
    num_envs = int(wrapped_env.num_envs)
    steps_per_ts = env_steps_per_log_step(algorithm, num_envs)
    planned_timesteps = int(cfg["trainer"]["timesteps"])
    write_run_info(
        log_dir,
        algo=algorithm,
        library="skrl",
        task=task_name,
        seed=seed,
        num_envs=num_envs,
        env_steps_per_log_step=steps_per_ts,
        planned_log_steps=planned_timesteps,
        planned_env_steps=planned_timesteps * steps_per_ts,
        resumed_from=resume_path,
        sac_extras=sorted((cfg.get("extras") or {}).keys()),
    )

    start_time = time.time()
    extras_cfg = cfg.get("extras") or {}
    on_policy_obs_norm = bool(extras_cfg.get("on_policy_obs_norm", False))
    obs_norm_max_count = extras_cfg.get("obs_norm_max_count")
    symmetry_spec = extras_cfg.get("symmetry_func")
    symmetry_loss_coef = float(extras_cfg.get("symmetry_loss_coef", 0.0))
    actor_update_interval = int(extras_cfg.get("actor_update_interval", 1))
    bound_loss_coef = float(extras_cfg.get("bound_loss_coef", 0.0))
    min_alpha = float(extras_cfg.get("min_alpha", 0.0))
    initial_target_entropy = extras_cfg.get("initial_target_entropy")
    target_entropy_anneal_steps = int(extras_cfg.get("target_entropy_anneal_steps", 0))
    rollout_noise_corr = float(extras_cfg.get("rollout_noise_corr", 0.0) or 0.0)
    explorer_fraction = float(extras_cfg.get("explorer_fraction", 1.0))
    explorer_scale = float(extras_cfg.get("explorer_scale", 1.0))
    squash_limit = extras_cfg.get("squash_action_limit")
    n_step = int(extras_cfg.get("n_step", 1))
    gait_replay_fraction = float(extras_cfg.get("gait_replay_fraction", 0.0) or 0.0)
    gait_replay_temperature = float(
        extras_cfg.get("gait_replay_temperature", 2.0) or 2.0
    )
    gait_air_weight = float(extras_cfg.get("gait_air_weight", 5.0) or 5.0)

    runner = MarkRunner(wrapped_env, cfg)
    attach_sac_entropy_checkpoint_hook(runner.agent)
    if on_policy_obs_norm:
        make_on_policy_obs_preprocessor(
            runner.agent,
            max_count=None if obs_norm_max_count is None else float(obs_norm_max_count),
        )
    if rollout_noise_corr > 0.0 and squash_limit is not None:
        attach_correlated_rollout_exploration(
            runner.agent,
            rho=rollout_noise_corr,
            limit=float(squash_limit),
            explorer_fraction=explorer_fraction,
            explorer_scale=explorer_scale,
        )
    if getattr(runner.agent, "memory", None) is not None:
        attach_n_step_replay_sampling(
            runner.agent,
            runner.agent.memory,
            n_step=n_step,
            discount_factor=float(cfg["agent"].get("discount_factor", 0.99)),
            wrapped_env=wrapped_env,
            gait_replay_fraction=gait_replay_fraction,
            gait_replay_temperature=gait_replay_temperature,
            gait_air_weight=gait_air_weight,
        )
    symmetry_fn = None
    if symmetry_spec:
        symmetry_fn = resolve_symmetry_callable(str(symmetry_spec))
        attach_symmetry_replay_augmentation(
            runner.agent.memory, wrapped_env, symmetry_fn
        )
    configure_sac_update(
        runner.agent,
        actor_update_interval=actor_update_interval,
        bound_loss_coef=bound_loss_coef,
        min_alpha=min_alpha,
        initial_target_entropy=(
            None if initial_target_entropy is None else float(initial_target_entropy)
        ),
        target_entropy_anneal_steps=target_entropy_anneal_steps,
        symmetry_loss_coef=symmetry_loss_coef,
        symmetry_fn=symmetry_fn,
        wrapped_env=wrapped_env,
        squash_limit=None if squash_limit is None else float(squash_limit),
        n_step=n_step,
    )

    if resume_path is not None:
        print(f"[INFO]: Loading skrl model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)

    runner.run()
    wall_clock_s = time.time() - start_time
    finalize_run_info(log_dir, wall_clock_s)
    print(f"[INFO]: Training time: {wall_clock_s:.2f} s")
