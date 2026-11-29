"""Aggregate PPO-vs-SAC thesis runs into CSV files, a Markdown table and figures.

No Isaac Sim needed; run with the Isaac Lab python (tensorboard, pandas, matplotlib)::

    python scripts/compare_runs.py --root logs_thesis/v1

Input: every run directory below ``--root`` that holds a ``run_info.json``
(written by the training scripts) plus its TensorBoard events and, if present,
``eval/eval.json`` (``scripts/eval_agent.py``).

Common x-axis: cumulative **environment steps**
(PPO: ``(iteration + 1) * num_steps_per_env * num_envs``; SAC: ``timestep * num_envs``).

Output (``<root>/summary/``):

* ``curves.csv``        training curves resampled on a common env-step grid (long format)
* ``train_summary.csv`` per run: mean of the last ``--last_frac`` of the budget,
  env steps to reach the top curriculum level, wall-clock
* ``eval_curves.csv``   deterministic eval of every checkpoint (long format)
* ``eval_summary.csv``  per run x level: final checkpoint within the budget
* ``table.md``          mean ± std (min–max) over seeds, SAC−PPO difference and
  whether the seed ranges are disjoint
* ``learning_curves.{png,pdf}``, ``eval_curves.{png,pdf}``
* balance tasks only (eval levels = reset-perturbation scales, mark_v3):
  ``robustness.{png,pdf}`` (final checkpoint vs disturbance scale)

Two eval profiles are detected from the records: **velocity** (levels = forward
command ``command_vx``, criterion "walks the command") and **balance** (levels =
``perturb_scale``, criterion "balances" = survival only).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALGO_ORDER = ("ppo", "sac")
ALGO_LABELS = {"ppo": "PPO", "sac": "SAC (z rozszerzeniami)"}
# Validated categorical slots 1-2 (dataviz reference palette, light surface).
ALGO_COLORS = {"ppo": "#257de0", "sac": "#f47230"}
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    tags: dict  # algo -> TensorBoard tag
    scale: float = 1.0
    digits: int = 2
    better: str = ""  # "↑" / "↓" / "" (shown in the table label only)


TRAIN_METRICS: tuple[Metric, ...] = (
    Metric(
        "return",
        "Zwrot epizodu (trening)",
        {"ppo": "Train/mean_reward", "sac": "Reward / Total reward (mean)"},
        digits=1,
        better="↑",
    ),
    Metric(
        "episode_length",
        "Długość epizodu (trening) [kroki]",
        {"ppo": "Train/mean_episode_length", "sac": "Episode / Total timesteps (mean)"},
        digits=0,
        better="↑",
    ),
    Metric(
        "time_out",
        "Epizody bez upadku (trening) [%]",
        {a: "Episode_Termination/time_out" for a in ALGO_ORDER},
        scale=100.0,
        digits=1,
        better="↑",
    ),
    Metric(
        "vel_error_xy",
        "Błąd prędkości xy (trening) [m/s]",
        {a: "Metrics/base_velocity/error_vel_xy" for a in ALGO_ORDER},
        digits=3,
        better="↓",
    ),
    Metric(
        "yaw_error",
        "Błąd prędkości obrotu (trening) [rad/s]",
        {a: "Metrics/base_velocity/error_vel_yaw" for a in ALGO_ORDER},
        digits=3,
        better="↓",
    ),
    Metric(
        "curriculum_level",
        "Poziom curriculum (trening)",
        {a: "Curriculum/lin_vel_x/level" for a in ALGO_ORDER},
        digits=2,
        better="↑",
    ),
    Metric(
        "gait_metric",
        "Wskaźnik chodu (trening)",
        {a: "Curriculum/lin_vel_x/last_gait_metric" for a in ALGO_ORDER},
        digits=3,
        better="↑",
    ),
    Metric(
        "action_rate",
        "Kara za zmienność akcji (trening)",
        {a: "Episode_Reward/action_rate_l2" for a in ALGO_ORDER},
        digits=3,
        better="↑",
    ),
)

# (key in eval records, label, scale, digits, better)
EVAL_METRICS: tuple[tuple[str, str, float, int, str], ...] = (
    ("survival_rate", "Próby bez upadku [%]", 100.0, 1, "↑"),
    ("vel_error_xy", "Błąd prędkości xy [m/s]", 1.0, 3, "↓"),
    ("mean_vx", "Średnia prędkość v_x [m/s]", 1.0, 3, ""),
    ("progress_m", "Przebyty dystans [m]", 1.0, 2, "↑"),
    ("lateral_drift_m", "Zejście boczne [m]", 1.0, 2, "↓"),
    ("cost_of_transport", "Koszt transportu [–]", 1.0, 3, "↓"),
    ("mean_power_w", "Średnia moc mechaniczna [W]", 1.0, 1, "↓"),
    ("action_rate", "Zmienność akcji ‖Δa‖²", 1.0, 4, "↓"),
    ("gait_metric", "Wskaźnik chodu", 1.0, 3, "↑"),
    ("double_support_fraction", "Podwójne podparcie [%]", 100.0, 1, ""),
    ("return", "Zwrot epizodu (eval)", 1.0, 1, "↑"),
)

# Balance profile (mark_v3): the level is the reset-perturbation scale; velocity,
# gait and transport metrics are meaningless for a stationary unicycle.
BALANCE_EVAL_METRICS: tuple[tuple[str, str, float, int, str], ...] = (
    ("survival_rate", "Próby bez upadku [%]", 100.0, 1, "↑"),
    ("episode_length_s", "Średni czas do upadku lub końca epizodu [s]", 1.0, 2, "↑"),
    ("vel_error_xy", "Średnia prędkość dryfu w poziomie [m/s]", 1.0, 3, "↓"),
    ("lateral_drift_m", "Przesunięcie boczne po epizodzie [m]", 1.0, 3, "↓"),
    ("mean_power_w", "Średnia moc mechaniczna [W]", 1.0, 1, "↓"),
    ("action_rate", "Zmienność akcji ‖Δa‖²", 1.0, 4, "↓"),
    ("return", "Zwrot epizodu (eval)", 1.0, 1, "↑"),
)
TERM_PREFIX = "term/"
TIME_OUT_TERM = "time_out"

CURVE_PANELS = ("return", "time_out", "vel_error_xy", "curriculum_level")
# Discrete step signals: plotted without moving-average smoothing.
UNSMOOTHED_METRICS = frozenset({"curriculum_level"})


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def to_env_steps(algo: str, steps, env_steps_per_step: int) -> np.ndarray:
    """Vectorized :func:`run_info.log_step_to_env_steps`."""
    steps = np.asarray(steps, dtype=np.float64)
    if algo == "ppo":
        return (steps + 1.0) * float(env_steps_per_step)
    return steps * float(env_steps_per_step)


def resample(x, y, grid) -> np.ndarray:
    """Linear interpolation on ``grid``; NaN outside the observed x-range."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    out = np.full(grid.shape, np.nan)
    if x.size == 0:
        return out
    order = np.argsort(x)
    x, y = x[order], y[order]
    inside = (grid >= x[0]) & (grid <= x[-1])
    out[inside] = np.interp(grid[inside], x, y)
    return out


def smooth(y, window: int) -> np.ndarray:
    """Trailing moving average that ignores NaN (window <= 1: unchanged)."""
    y = np.asarray(y, dtype=np.float64)
    if window <= 1:
        return y.copy()
    out = np.full(y.shape, np.nan)
    for i in range(y.size):
        chunk = y[max(0, i - window + 1) : i + 1]
        chunk = chunk[~np.isnan(chunk)]
        if chunk.size and not np.isnan(y[i]):
            out[i] = chunk.mean()
    return out


def tail_mean(x, y, budget: float, frac: float) -> float:
    """Mean of ``y`` over ``x`` in ``[(1 - frac) * budget, budget]``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = (x >= (1.0 - frac) * budget) & (x <= budget) & ~np.isnan(y)
    return float(y[mask].mean()) if mask.any() else float("nan")


def first_crossing(x, y, threshold: float) -> float:
    """First ``x`` with ``y >= threshold`` (NaN if never)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x)
    x, y = x[order], y[order]
    hit = np.nonzero(y >= threshold)[0]
    return float(x[hit[0]]) if hit.size else float("nan")


def describe(values) -> dict:
    vals = np.asarray([v for v in values if v is not None], dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return {
            "n": 0,
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
        }
    return {
        "n": int(vals.size),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def format_stat(stat: dict, digits: int) -> str:
    if not stat["n"]:
        return "–"
    f = f"{{:.{digits}f}}"
    return (
        f"{f.format(stat['mean'])} ± {f.format(stat['std'])} "
        f"({f.format(stat['min'])}–{f.format(stat['max'])})"
    )


def ranges_disjoint(a: dict, b: dict) -> bool | None:
    """True when the min–max ranges over seeds do not overlap."""
    if not a["n"] or not b["n"]:
        return None
    return a["max"] < b["min"] or b["max"] < a["min"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def discover_runs(root: Path, include_unfinished: bool = False) -> list[dict]:
    runs = []
    for info_path in sorted(root.rglob("run_info.json")):
        if "summary" in info_path.parts:
            continue
        info = json.loads(info_path.read_text())
        info["run_dir"] = str(info_path.parent)
        if not info.get("finished") and not include_unfinished:
            print(f"[compare] skipping unfinished run {info_path.parent.name}")
            continue
        runs.append(info)
    return runs


def load_scalars(run_dir: str) -> dict:
    """``tag -> (steps, values, wall_times)`` from all event files of a run."""
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    data: dict = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents*"))):
        acc = EventAccumulator(path, size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            events = acc.Scalars(tag)
            steps, vals, walls = data.get(tag, ([], [], []))
            steps = list(steps) + [e.step for e in events]
            vals = list(vals) + [e.value for e in events]
            walls = list(walls) + [e.wall_time for e in events]
            data[tag] = (steps, vals, walls)
    return {k: tuple(np.asarray(v) for v in triple) for k, triple in data.items()}


def curriculum_target_level(run_dir: str, term: str = "lin_vel_x") -> int | None:
    """Index of the last curriculum level from the run's ``params/env.yaml`` (None if absent)."""
    path = Path(run_dir, "params", "env.yaml")
    if not path.is_file():
        return None
    import yaml

    try:
        with open(path) as fh:
            cfg = yaml.load(fh, Loader=_lenient_yaml_loader())
        levels = cfg["curriculum"][term]["params"]["levels"]
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"[compare] no curriculum levels in {path}: {exc!r}")
        return None
    return len(levels) - 1 if levels else None


def _lenient_yaml_loader():
    """SafeLoader that reads Isaac Lab's ``!!python/...`` tags as plain YAML nodes.

    ``dump_yaml`` writes tuples, slices and other python objects; only the plain
    structure (dicts / lists / scalars) is needed here, and nothing is executed.
    """
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    def _plain(loader, _suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    _Loader.add_multi_constructor("tag:yaml.org,2002:python/", _plain)
    return _Loader


def steps_to_level(x, levels, target: float | None) -> tuple[float, float]:
    """``(env steps to first reach target, 1.0/0.0 reached)``; NaN steps if never reached."""
    if target is None or len(levels) == 0:
        return math.nan, math.nan
    reached = first_crossing(x, levels, float(target))
    return reached, float(not math.isnan(reached))


def load_eval(run_dir: str) -> list[dict]:
    path = Path(run_dir, "eval", "eval.json")
    if not path.is_file():
        return []
    return json.loads(path.read_text()).get("records", [])


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def build_tables(
    runs: list[dict], *, budget: float, grid_step: float, last_frac: float
):
    import pandas as pd

    grid = np.arange(grid_step, budget + 0.5 * grid_step, grid_step)
    curve_rows, train_rows, eval_rows = [], [], []
    for run in runs:
        algo, seed, name = run["algo"], run.get("seed"), run["run_name"]
        per_step = int(run["env_steps_per_log_step"])
        scalars = load_scalars(run["run_dir"])
        row = {"algo": algo, "seed": seed, "run_name": name}

        walls = [w for (_s, _v, w) in scalars.values() if len(w)]
        row["wall_clock_min"] = (
            run["wall_clock_s"] / 60.0
            if run.get("wall_clock_s")
            else (
                (max(w.max() for w in walls) - min(w.min() for w in walls)) / 60.0
                if walls
                else math.nan
            )
        )
        for metric in TRAIN_METRICS:
            tag = metric.tags.get(algo)
            if tag not in scalars:
                continue
            steps, vals, _ = scalars[tag]
            x = to_env_steps(algo, steps, per_step)
            y = vals.astype(np.float64) * metric.scale
            row[metric.key] = tail_mean(x, y, budget, last_frac)
            for gx, gy in zip(grid, resample(x, y, grid)):
                curve_rows.append(
                    {
                        "algo": algo,
                        "seed": seed,
                        "run_name": name,
                        "metric": metric.key,
                        "env_steps": gx,
                        "value": gy,
                    }
                )
            if metric.key == "curriculum_level":
                inside = x <= budget * 1.001
                target = curriculum_target_level(run["run_dir"])
                row["curriculum_target_level"] = target
                steps, reached = steps_to_level(x[inside], vals[inside], target)
                row["env_steps_to_top_level"] = steps
                row["reached_top_level_pct"] = reached * 100.0
        train_rows.append(row)

        for rec in load_eval(run["run_dir"]):
            flat = {
                k: v
                for k, v in rec.items()
                if k not in ("episode_reward", "terminations")
            }
            for term, value in (rec.get("terminations") or {}).items():
                flat[f"{TERM_PREFIX}{term}"] = value
            eval_rows.append(flat)

    curves = pd.DataFrame(curve_rows)
    train = pd.DataFrame(train_rows)
    evals = pd.DataFrame(eval_rows)
    eval_final = pd.DataFrame()
    if not evals.empty:
        within = evals[evals["env_steps"].fillna(np.inf) <= budget * 1.001]
        if not within.empty:
            last = within.groupby("run_name")["env_steps"].transform("max")
            eval_final = within[within["env_steps"] == last].reset_index(drop=True)
    return grid, curves, train, evals, eval_final


# "Walks the command": survives AND actually moves at the commanded speed. Survival
# alone is met by a policy that just stands still (seen at early SAC checkpoints).
WALK_MIN_SURVIVAL = 0.9
WALK_MAX_VX_ERROR = 0.2  # m/s, |mean_vx - command_vx|


def walks_command(survival, mean_vx, command_vx: float) -> np.ndarray:
    survival = np.asarray(survival, dtype=np.float64)
    mean_vx = np.asarray(mean_vx, dtype=np.float64)
    return (survival >= WALK_MIN_SURVIVAL) & (
        np.abs(mean_vx - command_vx) <= WALK_MAX_VX_ERROR
    )


def first_sustained(x, ok) -> float:
    """First ``x`` from which ``ok`` holds at every later point (NaN if never)."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    order = np.argsort(x)
    x, ok = x[order], ok[order]
    if not ok.size or not ok[-1]:
        return float("nan")
    bad = np.nonzero(~ok)[0]
    return float(x[bad[-1] + 1]) if bad.size else float(x[0])


def eval_steps_to_walk(evals, level: float) -> tuple[dict, dict]:
    """run_name -> env steps to the first / the sustained "walks the command" checkpoint."""
    first, sustained = {}, {}
    if evals.empty:
        return first, sustained
    sub = evals[np.isclose(evals["command_vx"], level)]
    for name, grp in sub.groupby("run_name"):
        ok = walks_command(grp["survival_rate"], grp["mean_vx"], level)
        first[name] = first_crossing(grp["env_steps"], ok.astype(float), 1.0)
        sustained[name] = first_sustained(grp["env_steps"], ok)
    return first, sustained


# "Balances": survives the (scaled) reset disturbance in enough deterministic trials.
BALANCE_MIN_SURVIVAL = 0.9


def is_balance_profile(evals) -> bool:
    """Eval records carry reset-perturbation scales (command-free balance task)."""
    return (
        not evals.empty
        and "perturb_scale" in evals.columns
        and evals["perturb_scale"].notna().any()
    )


def level_column(evals) -> str:
    return "perturb_scale" if is_balance_profile(evals) else "command_vx"


def eval_steps_to_balance(evals, scale: float) -> tuple[dict, dict]:
    """run_name -> env steps to the first / the sustained "balances" checkpoint."""
    first, sustained = {}, {}
    if not is_balance_profile(evals) or "survival_rate" not in evals.columns:
        return first, sustained
    sub = evals[np.isclose(evals["perturb_scale"].astype(float), scale)]
    for name, grp in sub.groupby("run_name"):
        ok = grp["survival_rate"].to_numpy(dtype=np.float64) >= BALANCE_MIN_SURVIVAL
        first[name] = first_crossing(grp["env_steps"], ok.astype(float), 1.0)
        sustained[name] = first_sustained(grp["env_steps"], ok)
    return first, sustained


def termination_labels(evals) -> list[tuple[str, str]]:
    """``(column, label)`` for every fall cause seen in the records (not time_out)."""
    cols = sorted(
        c
        for c in evals.columns
        if c.startswith(TERM_PREFIX) and c != f"{TERM_PREFIX}{TIME_OUT_TERM}"
    )
    return [(c, f"Upadki: {c[len(TERM_PREFIX):]} [% prób] ↓") for c in cols]


def scale_label(scale: float) -> str:
    note = "jak w treningu" if math.isclose(scale, 1.0) else (
        "poza zakresem treningu" if scale > 1.0 else "słabsze niż w treningu"
    )
    return f"{scale:g}× treningowego ({note})"


def _algo_values(df, key, algo, scale=1.0):
    if df.empty or key not in df.columns:
        return []
    return list(df.loc[df["algo"] == algo, key].astype(float) * scale)


def _has_values(ppo_vals, sac_vals) -> bool:
    return bool(describe(ppo_vals)["n"] or describe(sac_vals)["n"])


def _table_row(label: str, ppo_vals, sac_vals, digits: int) -> str:
    a, b = describe(ppo_vals), describe(sac_vals)
    if a["n"] and b["n"]:
        delta = f"{b['mean'] - a['mean']:+.{digits}f}"
    else:
        delta = "–"
    disjoint = ranges_disjoint(a, b)
    sep = "–" if disjoint is None else ("tak" if disjoint else "nie")
    return f"| {label} | {format_stat(a, digits)} | {format_stat(b, digits)} | {delta} | {sep} |"


def render_table(
    train, eval_final, evals, *, budget, levels, headline, last_frac
) -> str:
    seeds = {
        algo: sorted(set(train.loc[train["algo"] == algo, "seed"].tolist()))
        if not train.empty
        else []
        for algo in ALGO_ORDER
    }
    header = (
        f"| Kryterium | {ALGO_LABELS['ppo']} | {ALGO_LABELS['sac']} "
        "| Różnica (SAC − PPO) | Rozłączne zakresy seedów |\n|---|---|---|---|---|"
    )
    lines = [
        "# PPO vs SAC — podsumowanie",
        "",
        (
            f"Budżet: {budget / 1e6:.1f} mln kroków środowiska. "
            f"Seedy PPO: {seeds['ppo']}, SAC: {seeds['sac']}."
        ),
        (
            "Wartości: średnia ± odchylenie standardowe (min–max) po seedach. "
            "„Rozłączne zakresy” = przedziały min–max obu algorytmów się nie "
            "nakładają (przy n = 3 to obserwacja, nie test istotności)."
        ),
        "",
    ]
    balance = is_balance_profile(evals)
    level_col = level_column(evals)
    if balance and not eval_final.empty and len(levels) > 1:
        lines += [
            "## Odporność: próby bez upadku [%] vs siła zaburzenia startowego "
            "(ostatni checkpoint w budżecie)",
            "",
            "Skala mnoży zakresy losowego przechyłu i pchnięcia przy starcie epizodu "
            "(1× = jak w treningu; większe skale nie występowały w treningu).",
            "",
            header,
        ]
        for level in levels:
            sub = eval_final[np.isclose(eval_final[level_col].astype(float), level)]
            lines.append(
                _table_row(
                    f"Zaburzenie {level:g}× ↑",
                    _algo_values(sub, "survival_rate", "ppo", 100.0),
                    _algo_values(sub, "survival_rate", "sac", 100.0),
                    1,
                )
            )
        lines.append("")
    metrics = BALANCE_EVAL_METRICS if balance else EVAL_METRICS
    for level in [headline] + [lv for lv in levels if not math.isclose(lv, headline)]:
        if eval_final.empty:
            break
        sub = eval_final[np.isclose(eval_final[level_col].astype(float), level)]
        if sub.empty:
            continue
        title = (
            f"zaburzenie startowe {scale_label(level)}"
            if balance
            else f"v_x = {level:+.1f} m/s"
        )
        lines += [
            f"## Ewaluacja deterministyczna, {title} (ostatni checkpoint w budżecie)",
            "",
            header,
        ]
        rows = [(k, f"{lab} {b}".strip(), sc, d) for k, lab, sc, d, b in metrics]
        if balance:
            rows += [(col, lab, 100.0, 1) for col, lab in termination_labels(sub)]
        for key, label, scale, digits in rows:
            ppo_vals = _algo_values(sub, key, "ppo", scale)
            sac_vals = _algo_values(sub, key, "sac", scale)
            if balance and not _has_values(ppo_vals, sac_vals):
                continue
            if key.startswith(TERM_PREFIX) and not any(ppo_vals + sac_vals):
                continue  # fall cause never seen at this level
            lines.append(_table_row(label, ppo_vals, sac_vals, digits))
        lines.append("")

    lines += [
        f"## Trening (średnia z ostatnich {last_frac:.0%} budżetu)",
        "",
        header,
    ]
    for metric in TRAIN_METRICS:
        label = f"{metric.label} {metric.better}".strip()
        ppo_vals = _algo_values(train, metric.key, "ppo")
        sac_vals = _algo_values(train, metric.key, "sac")
        if balance and not _has_values(ppo_vals, sac_vals):
            continue  # velocity / curriculum / gait tags do not exist for balance
        lines.append(_table_row(label, ppo_vals, sac_vals, metric.digits))
    lines += ["", "## Efektywność próbkowania i czas", "", header]
    if "reached_top_level_pct" in train.columns:
        lines.append(
            _table_row(
                "Seedy, które osiągnęły najwyższy poziom curriculum [%] ↑",
                _algo_values(train, "reached_top_level_pct", "ppo"),
                _algo_values(train, "reached_top_level_pct", "sac"),
                0,
            )
        )
        lines.append(
            _table_row(
                "Kroki do najwyższego poziomu curriculum [mln] ↓ "
                "(tylko seedy, które go osiągnęły)",
                _algo_values(train, "env_steps_to_top_level", "ppo", 1e-6),
                _algo_values(train, "env_steps_to_top_level", "sac", 1e-6),
                1,
            )
        )
    if balance:
        first, sustained = eval_steps_to_balance(evals, headline)
        word = "balansuje"
        crit_def = (
            f"≥ {BALANCE_MIN_SURVIVAL:.0%} prób bez upadku przy zaburzeniu "
            f"startowym {headline:g}×"
        )
    else:
        has_walk_cols = {"survival_rate", "mean_vx"} <= set(evals.columns)
        first, sustained = (
            eval_steps_to_walk(evals, headline) if has_walk_cols else ({}, {})
        )
        word = "chodzi"
        crit_def = (
            f"≥ {WALK_MIN_SURVIVAL:.0%} prób bez upadku i odchyłka średniej v_x od "
            f"komendy ≤ {WALK_MAX_VX_ERROR} m/s, eval v_x = {headline:+.1f}"
        )
    name_algo = dict(zip(train["run_name"], train["algo"]))
    for label, reach in (
        (f"Kroki do pierwszego checkpointu „{word}” ({crit_def}) [mln] ↓", first),
        (
            f"Kroki, od których „{word}” we wszystkich kolejnych checkpointach "
            "[mln] ↓",
            sustained,
        ),
    ):
        if not reach:
            continue
        vals = {
            a: [v * 1e-6 for n, v in reach.items() if name_algo.get(n) == a]
            for a in ALGO_ORDER
        }
        lines.append(_table_row(label, vals["ppo"], vals["sac"], 1))
    lines.append(
        _table_row(
            "Czas treningu [min] (informacyjnie)",
            _algo_values(train, "wall_clock_min", "ppo"),
            _algo_values(train, "wall_clock_min", "sac"),
            0,
        )
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style_axes(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=10, color=TEXT_PRIMARY, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT_SECONDARY)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def _plot_algo_lines(ax, frame, x_col, y_col, algo, window, x_div=1e6, marker=None):
    import pandas as pd

    color = ALGO_COLORS[algo]
    sub = frame[frame["algo"] == algo]
    if sub.empty:
        return
    xs = np.sort(sub[x_col].unique())
    per_seed = []
    for _name, grp in sub.groupby("run_name"):
        grp = grp.set_index(x_col).reindex(xs)
        y = smooth(grp[y_col].to_numpy(dtype=np.float64), window)
        per_seed.append(y)
        ax.plot(xs / x_div, y, color=color, linewidth=0.9, alpha=0.35)
    stack = np.vstack(per_seed)
    with np.errstate(all="ignore"):
        mean = pd.DataFrame(stack).mean(axis=0, skipna=False).to_numpy()
    ax.plot(
        xs / x_div,
        mean,
        color=color,
        linewidth=2.0,
        marker=marker,
        markersize=8,
        label=f"{ALGO_LABELS[algo]}: średnia z {len(per_seed)} seedów",
    )


def plot_learning_curves(curves, out: Path, *, window: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {m.key: m.label for m in TRAIN_METRICS}
    panels = [
        k for k in CURVE_PANELS if not curves.empty and k in set(curves["metric"])
    ]
    if not panels:
        return
    cols = 2
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.4 * rows), squeeze=False)
    for ax, key in zip(axes.flat, panels):
        frame = curves[curves["metric"] == key]
        for algo in ALGO_ORDER:
            win = 1 if key in UNSMOOTHED_METRICS else window
            _plot_algo_lines(ax, frame, "env_steps", "value", algo, win)
        _style_axes(ax, labels[key])
        ax.set_xlabel("Kroki środowiska [mln]", fontsize=9, color=TEXT_SECONDARY)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.01,
        0.005,
        f"Cienkie linie: pojedyncze seedy; grube: średnia. Średnia krocząca z {window} pkt "
        "siatki (bez wygładzania poziomu curriculum).",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def plot_eval_curves(evals, out: Path, *, level: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if evals.empty:
        return
    balance = is_balance_profile(evals)
    level_col = level_column(evals)
    sub = evals[np.isclose(evals[level_col].astype(float), level)].copy()
    if sub.empty:
        return
    sub["survival_pct"] = sub["survival_rate"] * 100.0
    if balance:
        panels = (
            ("survival_pct", "Próby bez upadku [%]"),
            ("mean_power_w", "Średnia moc mechaniczna [W]"),
        )
        where = f"zaburzenie {level:g}×"
    else:
        panels = (
            ("survival_pct", "Próby bez upadku [%]"),
            ("vel_error_xy", "Błąd prędkości xy [m/s]"),
        )
        where = f"eval v_x = {level:+.1f} m/s"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), squeeze=False)
    for ax, (col, title) in zip(axes.flat, panels):
        for algo in ALGO_ORDER:
            _plot_algo_lines(ax, sub, "env_steps", col, algo, 1)
        _style_axes(ax, f"{title}, {where}")
        ax.set_xlabel("Kroki środowiska [mln]", fontsize=9, color=TEXT_SECONDARY)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def plot_robustness(eval_final, out: Path) -> None:
    """Balance profile: final checkpoint vs reset-perturbation scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not is_balance_profile(eval_final):
        return
    sub = eval_final.copy()
    sub["perturb_scale"] = sub["perturb_scale"].astype(float)
    if sub["perturb_scale"].nunique() < 2:
        return
    sub["survival_pct"] = sub["survival_rate"] * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), squeeze=False)
    for ax, (col, title) in zip(
        axes.flat,
        (
            ("survival_pct", "Próby bez upadku [%]"),
            ("mean_power_w", "Średnia moc mechaniczna [W]"),
        ),
    ):
        for algo in ALGO_ORDER:
            _plot_algo_lines(
                ax, sub, "perturb_scale", col, algo, 1, x_div=1.0, marker="o"
            )
        _style_axes(ax, f"{title}, ostatni checkpoint")
        ax.set_xlabel(
            "Siła zaburzenia startowego [× treningowe]",
            fontsize=9,
            color=TEXT_SECONDARY,
        )
        ax.set_xticks(sorted(sub["perturb_scale"].unique()))
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.01,
        0.005,
        "1× = zakres losowego przechyłu i pchnięcia z treningu; większe skale nie "
        "występowały w treningu. Cienkie linie: pojedyncze seedy; grube: średnia.",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", required=True, help="Experiment root (e.g. logs_thesis/v1)"
    )
    parser.add_argument(
        "--out", default=None, help="Output dir (default: <root>/summary)"
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Env-step budget (default: smallest planned budget of all runs)",
    )
    parser.add_argument(
        "--grid", type=float, default=1e6, help="Curve grid step [env steps]"
    )
    parser.add_argument(
        "--smooth", type=int, default=5, help="Moving-average window [grid pts]"
    )
    parser.add_argument(
        "--last_frac",
        type=float,
        default=0.1,
        help="Fraction of the budget averaged for final training metrics",
    )
    parser.add_argument(
        "--headline_level",
        type=float,
        default=None,
        help=(
            "Eval level shown first in the table and in eval_curves "
            "(default: v_x = -1.0 m/s; balance tasks: perturbation scale 1)"
        ),
    )
    parser.add_argument("--include_unfinished", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve() if args.out else root / "summary"
    runs = discover_runs(root, include_unfinished=args.include_unfinished)
    if not runs:
        print(f"[compare] no finished runs with run_info.json under {root}")
        return 1
    budget = args.budget or min(
        float(r.get("planned_env_steps") or math.inf) for r in runs
    )
    if not math.isfinite(budget):
        raise SystemExit("cannot infer budget; pass --budget")

    _grid, curves, train, evals, eval_final = build_tables(
        runs, budget=budget, grid_step=args.grid, last_frac=args.last_frac
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out_dir / "curves.csv", index=False)
    train.to_csv(out_dir / "train_summary.csv", index=False)
    evals.to_csv(out_dir / "eval_curves.csv", index=False)
    eval_final.to_csv(out_dir / "eval_summary.csv", index=False)

    balance = is_balance_profile(evals)
    levels = (
        sorted(set(evals[level_column(evals)].astype(float)))
        if not evals.empty
        else []
    )
    headline = args.headline_level
    if headline is None:
        headline = 1.0 if balance else -1.0
    table = render_table(
        train,
        eval_final,
        evals,
        budget=budget,
        levels=levels,
        headline=headline,
        last_frac=args.last_frac,
    )
    (out_dir / "table.md").write_text(table)
    plot_learning_curves(curves, out_dir / "learning_curves", window=args.smooth)
    plot_eval_curves(evals, out_dir / "eval_curves", level=headline)
    plot_robustness(eval_final, out_dir / "robustness")
    print(table)
    print(f"[compare] {len(runs)} runs, outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
