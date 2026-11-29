"""CPU tests for the thesis PPO-vs-SAC pipeline (run_info, eval helpers, compare_runs).

No Isaac Sim: only the pure helpers are exercised, plus an end-to-end run of
``compare_runs.main`` on synthetic TensorBoard logs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import compare_runs
import run_info

PPO_ENVS, PPO_STEPS_PER_ENV, PPO_ITERS = 2048, 24, 2000
SAC_ENVS, SAC_TIMESTEPS = 1024, 96000


# ---------------------------------------------------------------- run_info


def test_run_name_keeps_timestamp_first_and_seed():
    name = run_info.make_run_name("PPO", 42, timestamp="2026-11-28_01-02-03")
    assert name == "2026-11-28_01-02-03_ppo_seed42"
    assert max([name, "2026-11-28_01-02-04_ppo_seed3"]).endswith("seed3")


def test_env_step_conversion_matches_protocol_budget():
    ppo_per = run_info.env_steps_per_log_step("ppo", PPO_ENVS, PPO_STEPS_PER_ENV)
    sac_per = run_info.env_steps_per_log_step("sac", SAC_ENVS)
    assert ppo_per == 49_152 and sac_per == 1024
    # Final PPO checkpoint is model_1999.pt (after 2000 rollouts), SAC agent_96000.pt.
    ppo_final = run_info.log_step_to_env_steps("ppo", PPO_ITERS - 1, ppo_per)
    sac_final = run_info.log_step_to_env_steps("sac", SAC_TIMESTEPS, sac_per)
    assert ppo_final == sac_final == 98_304_000
    with pytest.raises(ValueError):
        run_info.env_steps_per_log_step("ppo", PPO_ENVS)


def test_write_and_finalize_run_info(tmp_path, monkeypatch):
    dir_file = tmp_path / "where.txt"
    monkeypatch.setenv(run_info.RUN_DIR_FILE_ENV, str(dir_file))
    run_dir = tmp_path / "run"
    info = run_info.write_run_info(str(run_dir), algo="ppo", seed=3)
    assert info["finished"] is False and info["seed"] == 3
    assert dir_file.read_text().strip() == str(run_dir.resolve())
    run_info.finalize_run_info(str(run_dir), 12.34)
    stored = json.loads((run_dir / run_info.RUN_INFO_FILE).read_text())
    assert stored["finished"] is True and stored["wall_clock_s"] == 12.3
    assert '"finished": true' in (run_dir / run_info.RUN_INFO_FILE).read_text()


# ---------------------------------------------------------------- eval helpers


@pytest.fixture(scope="module")
def eval_mod():
    pytest.importorskip("torch")
    import eval_agent

    return eval_agent


def test_parse_levels(eval_mod):
    assert eval_mod.parse_levels(None) == eval_mod.DEFAULT_EVAL_LEVELS
    assert eval_mod.parse_levels("0, -0.3,-1") == (0.0, -0.3, -1.0)


def test_parse_and_apply_perturbation_scales(eval_mod):
    assert eval_mod.parse_scales(None) == eval_mod.DEFAULT_PERTURB_SCALES == (1, 2, 3)
    assert eval_mod.parse_scales("1, 2.5") == (1.0, 2.5)
    with pytest.raises(ValueError):
        eval_mod.parse_scales("-1")
    ranges = {"pitch": (-0.15, 0.15), "x": (-0.3, 0.3), "y": (0.0, 0.0)}
    assert eval_mod.scale_ranges(ranges, 2.0) == {
        "pitch": (-0.3, 0.3),
        "x": (-0.6, 0.6),
        "y": (0.0, 0.0),
    }
    assert eval_mod.perturb_seed(1.0) != eval_mod.perturb_seed(2.0)
    assert eval_mod.perturb_seed(2.0) == eval_mod.perturb_seed(2.0)


def test_set_perturb_scale_scales_from_the_training_ranges(eval_mod):
    from types import SimpleNamespace

    term = SimpleNamespace(
        params={
            "pose_range": {"pitch": (-0.15, 0.15)},
            "velocity_range": {"x": (-0.3, 0.3)},
        }
    )
    env = SimpleNamespace(
        event_manager=SimpleNamespace(get_term_cfg=lambda name: term)
    )
    eval_mod.set_perturb_scale(env, 3.0)
    eval_mod.set_perturb_scale(env, 2.0)  # relative to training, not cumulative
    assert term.params["pose_range"]["pitch"] == pytest.approx((-0.3, 0.3))
    assert term.params["velocity_range"]["x"] == pytest.approx((-0.6, 0.6))
    assert eval_mod.base_perturb_ranges(env)["pose_range"]["pitch"] == (-0.15, 0.15)


def test_list_and_select_checkpoints(tmp_path, eval_mod):
    for it in (0, 100, 200, 1999):
        (tmp_path / f"model_{it}.pt").touch()
    (tmp_path / "events.out.tfevents.x").touch()
    sac_dir = tmp_path / "checkpoints"
    sac_dir.mkdir()
    for t in (4800, 9600):
        (sac_dir / f"agent_{t}.pt").touch()
    (sac_dir / "best_agent.pt").touch()

    ppo = eval_mod.list_checkpoints(tmp_path, "ppo")
    assert [i for i, _ in ppo] == [0, 100, 200, 1999]
    sac = eval_mod.list_checkpoints(tmp_path, "sac")
    assert [p.name for _, p in sac] == ["agent_4800.pt", "agent_9600.pt"]

    assert eval_mod.select_checkpoints(ppo, "final") == [ppo[-1]]
    assert [i for i, _ in eval_mod.select_checkpoints(ppo, "3")] == [0, 1999]
    assert eval_mod.select_checkpoints(ppo, "all") == ppo
    assert eval_mod.select_checkpoints([], "final") == []


def test_flatten_record_and_outputs(tmp_path, eval_mod):
    rec = {
        "algo": "sac",
        "survival_rate": 1.0,
        "episode_reward": {"alive": 0.5},
        "terminations": {"time_out": 1.0},
    }
    assert eval_mod.flatten_record(rec) == {
        "algo": "sac",
        "survival_rate": 1.0,
        "rew/alive": 0.5,
        "term/time_out": 1.0,
    }
    eval_mod.write_eval_outputs(tmp_path / "eval", {"algo": "sac"}, [rec])
    data = json.loads((tmp_path / "eval" / "eval.json").read_text())
    assert data["records"][0]["episode_reward"]["alive"] == 0.5
    assert "rew/alive" in (tmp_path / "eval" / "eval.csv").read_text()


# ---------------------------------------------------------------- compare helpers


def test_to_env_steps_and_resample():
    x = compare_runs.to_env_steps("ppo", [0, 1, 2], 10)
    assert list(x) == [10, 20, 30]
    assert list(compare_runs.to_env_steps("sac", [240, 480], 4)) == [960, 1920]
    out = compare_runs.resample([10, 30], [1.0, 3.0], [5, 10, 20, 30, 40])
    assert np.isnan(out[0]) and np.isnan(out[-1])
    assert out[1:4].tolist() == [1.0, 2.0, 3.0]


def test_smooth_tail_mean_first_crossing():
    y = np.array([1.0, 3.0, np.nan, 5.0])
    assert compare_runs.smooth(y, 1).tolist()[:2] == [1.0, 3.0]
    s = compare_runs.smooth(y, 2)
    assert s[1] == 2.0 and np.isnan(s[2]) and s[3] == 5.0
    x = np.arange(1, 11, dtype=float) * 10
    vals = np.arange(10, dtype=float)
    assert compare_runs.tail_mean(x, vals, budget=100, frac=0.2) == pytest.approx(8.0)
    assert compare_runs.first_crossing(x, vals, 4.5) == 60
    assert math.isnan(compare_runs.first_crossing(x, vals, 99))


def test_walk_criterion_ignores_standing_and_needs_sustained():
    import pandas as pd

    # Checkpoint 1: survives but stands still (must NOT count); 2: walks; 3: falls; 4-5: walks.
    evals = pd.DataFrame(
        {
            "run_name": ["r"] * 5,
            "command_vx": [-1.0] * 5,
            "env_steps": [10, 20, 30, 40, 50],
            "survival_rate": [1.0, 0.95, 0.1, 0.99, 1.0],
            "mean_vx": [-0.05, -0.9, -0.9, -0.95, -0.97],
        }
    )
    first, sustained = compare_runs.eval_steps_to_walk(evals, -1.0)
    assert first == {"r": 20.0} and sustained == {"r": 40.0}
    assert math.isnan(compare_runs.first_sustained([1, 2], [True, False]))
    assert compare_runs.first_sustained([1, 2], [True, True]) == 1.0


def test_describe_format_and_disjoint():
    a = compare_runs.describe([1.0, 2.0, 3.0])
    b = compare_runs.describe([4.0, None, 5.0])
    assert a["mean"] == 2.0 and a["std"] == pytest.approx(1.0) and b["n"] == 2
    assert compare_runs.format_stat(a, 1) == "2.0 ± 1.0 (1.0–3.0)"
    assert compare_runs.ranges_disjoint(a, b) is True
    assert compare_runs.ranges_disjoint(a, compare_runs.describe([2.5])) is False
    assert compare_runs.ranges_disjoint(a, compare_runs.describe([])) is None


# Isaac Lab's dump_yaml writes python tuples; compare_runs must still read the levels.
_ENV_YAML_WITH_TUPLES = """\
viewer:
  eye: !!python/tuple
  - 7.5
  - 7.5
joint_ids: !!python/object/apply:builtins.slice
- null
- null
- null
curriculum:
  terrain_levels: null
  lin_vel_x:
    params:
      levels:
      - - -0.3
        - 0.0
      - - -0.6
        - 0.0
      - - -1.0
        - 0.0
"""


def test_curriculum_target_level_and_steps_to_level(tmp_path):
    assert compare_runs.curriculum_target_level(str(tmp_path)) is None
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "env.yaml").write_text(_ENV_YAML_WITH_TUPLES)
    assert compare_runs.curriculum_target_level(str(tmp_path)) == 2

    x = np.array([10.0, 20.0, 30.0, 40.0])
    assert compare_runs.steps_to_level(x, np.array([0, 1, 2, 2.0]), 2) == (30.0, 1.0)
    # A run stuck below the top level must not report "reached at step 0".
    steps, reached = compare_runs.steps_to_level(x, np.zeros(4), 2)
    assert math.isnan(steps) and reached == 0.0
    steps, reached = compare_runs.steps_to_level(x, np.zeros(4), None)
    assert math.isnan(steps) and math.isnan(reached)


def _write_fake_run(root: Path, algo: str, seed: int, offset: float) -> Path:
    from torch.utils.tensorboard import SummaryWriter

    run = root / algo / f"2026-11-28_00-00-0{seed % 10}_{algo}_seed{seed}"
    run.mkdir(parents=True)
    per = 100 if algo == "ppo" else 10
    log_steps = range(100) if algo == "ppo" else range(10, 1001, 10)
    writer = SummaryWriter(log_dir=str(run))
    for k, step in enumerate(log_steps):
        frac = k / 99
        tag_ret = (
            "Train/mean_reward" if algo == "ppo" else "Reward / Total reward (mean)"
        )
        writer.add_scalar(tag_ret, 50 + 50 * frac + offset, step)
        writer.add_scalar("Episode_Termination/time_out", min(1.0, frac * 1.2), step)
        writer.add_scalar(
            "Curriculum/lin_vel_x/level", float(min(2, int(frac * 3))), step
        )
    writer.close()
    (run / "params").mkdir()
    (run / "params" / "env.yaml").write_text(_ENV_YAML_WITH_TUPLES)
    (run / "run_info.json").write_text(
        json.dumps(
            {
                "algo": algo,
                "seed": seed,
                "run_name": run.name,
                "finished": True,
                "wall_clock_s": 600.0,
                "env_steps_per_log_step": per,
                "planned_env_steps": 10_000,
            }
        )
    )
    records = []
    for ckpt_step in (49, 99) if algo == "ppo" else (500, 1000):
        env_steps = (ckpt_step + 1) * per if algo == "ppo" else ckpt_step * per
        for vx in (0.0, -1.0):
            records.append(
                {
                    "algo": algo,
                    "seed": seed,
                    "run_name": run.name,
                    "env_steps": env_steps,
                    "command_vx": vx,
                    "survival_rate": 0.95 if env_steps == 10_000 else 0.5,
                    "mean_vx": vx,
                    "vel_error_xy": 0.2 + 0.01 * seed,
                    "episode_reward": {"alive": 0.5},
                }
            )
    (run / "eval").mkdir()
    (run / "eval" / "eval.json").write_text(json.dumps({"records": records}))
    return run


def test_compare_runs_end_to_end(tmp_path):
    pytest.importorskip("tensorboard")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    for algo, offset in (("ppo", 0.0), ("sac", 30.0)):
        for seed in (42, 100, 3):
            _write_fake_run(tmp_path, algo, seed, offset + seed / 100)

    assert compare_runs.main(["--root", str(tmp_path), "--grid", "1000"]) == 0
    out = tmp_path / "summary"
    for name in (
        "curves.csv",
        "train_summary.csv",
        "eval_summary.csv",
        "table.md",
        "learning_curves.png",
        "learning_curves.pdf",
        "eval_curves.png",
    ):
        assert (out / name).is_file(), name

    import pandas as pd

    train = pd.read_csv(out / "train_summary.csv")
    assert len(train) == 6 and set(train["algo"]) == {"ppo", "sac"}
    assert (train["env_steps_to_top_level"] > 0).all()
    assert (train["reached_top_level_pct"] == 100.0).all()
    final = pd.read_csv(out / "eval_summary.csv")
    assert set(final["env_steps"]) == {10_000}
    table = (out / "table.md").read_text()
    assert "Zwrot epizodu (trening)" in table and "| tak |" in table
    assert "v_x = -1.0 m/s" in table.split("## ")[1]
    assert "„chodzi” we wszystkich kolejnych" in table


def _write_fake_balance_run(root: Path, algo: str, seed: int, power: float) -> Path:
    """mark_v3-like run: no velocity / curriculum tags, eval levels = perturb scales."""
    from torch.utils.tensorboard import SummaryWriter

    run = root / algo / f"2026-11-29_00-00-0{seed % 10}_{algo}_seed{seed}"
    run.mkdir(parents=True)
    per = 100 if algo == "ppo" else 10
    log_steps = range(100) if algo == "ppo" else range(10, 1001, 10)
    writer = SummaryWriter(log_dir=str(run))
    for k, step in enumerate(log_steps):
        tag_ret = (
            "Train/mean_reward" if algo == "ppo" else "Reward / Total reward (mean)"
        )
        writer.add_scalar(tag_ret, 20.0 * k / 99, step)
        writer.add_scalar("Episode_Termination/time_out", k / 99, step)
    writer.close()
    (run / "run_info.json").write_text(
        json.dumps(
            {
                "algo": algo,
                "seed": seed,
                "run_name": run.name,
                "finished": True,
                "wall_clock_s": 600.0,
                "env_steps_per_log_step": per,
                "planned_env_steps": 10_000,
            }
        )
    )
    records = []
    ckpts = (24, 49, 74, 99) if algo == "ppo" else (250, 500, 750, 1000)
    for j, ckpt_step in enumerate(ckpts):
        env_steps = (ckpt_step + 1) * per if algo == "ppo" else ckpt_step * per
        for scale in (1.0, 2.0, 3.0):
            survival = min(1.0, 0.6 + 0.12 * j) / scale
            records.append(
                {
                    "algo": algo,
                    "seed": seed,
                    "run_name": run.name,
                    "env_steps": env_steps,
                    "command_vx": 0.0,
                    "perturb_scale": scale,
                    "survival_rate": survival,
                    "mean_vx": 0.0,
                    "vel_error_xy": 0.05,
                    "mean_power_w": power * scale,
                    "episode_reward": {"alive": 0.5},
                    "terminations": {
                        "time_out": survival,
                        "excessive_tilt": 1.0 - survival,
                    },
                }
            )
    (run / "eval").mkdir()
    (run / "eval" / "eval.json").write_text(json.dumps({"records": records}))
    return run


def test_balance_criterion_first_and_sustained():
    import pandas as pd

    evals = pd.DataFrame(
        {
            "run_name": ["r"] * 4,
            "env_steps": [1.0, 2.0, 3.0, 4.0],
            "perturb_scale": [1.0] * 4,
            "survival_rate": [0.5, 0.95, 0.85, 0.92],
        }
    )
    assert compare_runs.is_balance_profile(evals)
    first, sustained = compare_runs.eval_steps_to_balance(evals, 1.0)
    assert first == {"r": 2.0} and sustained == {"r": 4.0}
    assert not compare_runs.is_balance_profile(evals.drop(columns="perturb_scale"))


def test_compare_runs_balance_profile_end_to_end(tmp_path):
    pytest.importorskip("tensorboard")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    for algo, power in (("ppo", 30.0), ("sac", 55.0)):
        for seed in (42, 100, 3):
            _write_fake_balance_run(tmp_path, algo, seed, power + seed / 100)

    assert compare_runs.main(["--root", str(tmp_path), "--grid", "1000"]) == 0
    out = tmp_path / "summary"
    for name in ("table.md", "eval_curves.png", "robustness.png", "robustness.pdf"):
        assert (out / name).is_file(), name
    table = (out / "table.md").read_text()
    sections = table.split("## ")
    assert sections[1].startswith("Odporność")
    assert "Zaburzenie 3× ↑" in sections[1]
    assert "1× treningowego (jak w treningu)" in sections[2]
    assert "Upadki: excessive_tilt" in sections[2]
    # velocity / gait rows are dropped for a balance task
    assert "Koszt transportu" not in table and "Poziom curriculum" not in table
    assert "„balansuje” we wszystkich kolejnych" in table
