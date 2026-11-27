"""Run bookkeeping shared by PPO (rsl_rl) and SAC (skrl) training.

Pure Python (no Isaac Sim imports) so it is unit-testable on CPU.

Every training run writes ``run_info.json`` into its log directory with everything
needed to reproduce it and to put PPO and SAC on a common x-axis:

* algorithm, seed, task, ``num_envs`` and ``env_steps_per_log_step``
  (PPO: ``num_steps_per_env * num_envs`` per iteration, SAC: ``num_envs`` per timestep);
* git commit, dirty flag, untracked files under ``scripts/`` and ``source/``,
  plus ``git.diff`` next to it when the tree is dirty;
* library versions, GPU name and driver;
* start / end time and wall-clock duration (``finished: true`` only after training
  returned normally — ``training.sh`` uses it as the success flag).

``MARK_RUN_DIR_FILE`` (optional env var): path of a file into which the run directory
is written, so batch scripts know exactly where each run landed.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_INFO_FILE = "run_info.json"
GIT_DIFF_FILE = "git.diff"
RUN_DIR_FILE_ENV = "MARK_RUN_DIR_FILE"

_TRACKED_PACKAGES = (
    "isaaclab",
    "isaaclab_rl",
    "isaaclab_tasks",
    "isaacsim",
    "rsl-rl-lib",
    "skrl",
    "torch",
    "numpy",
    "gymnasium",
)


def utc_timestamp() -> str:
    """Timestamp used as the first part of run directory names (sorts chronologically)."""
    return datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S")


def make_run_name(algo: str, seed: int | None, timestamp: str | None = None) -> str:
    """``<timestamp>_<algo>_seed<seed>``; the timestamp stays first so 'latest run' lookups work."""
    ts = timestamp or utc_timestamp()
    seed_part = f"seed{seed}" if seed is not None else "seedNone"
    return f"{ts}_{algo.lower()}_{seed_part}"


def env_steps_per_log_step(
    algo: str, num_envs: int, num_steps_per_env: int | None = None
) -> int:
    """Environment transitions represented by one TensorBoard x-step / checkpoint index unit.

    rsl_rl PPO logs once per iteration (``num_steps_per_env`` vectorized steps);
    skrl SAC logs against the vectorized timestep (one transition per env).
    """
    algo = algo.lower()
    if algo == "ppo":
        if not num_steps_per_env:
            raise ValueError("PPO needs num_steps_per_env")
        return int(num_steps_per_env) * int(num_envs)
    if algo == "sac":
        return int(num_envs)
    raise ValueError(f"unknown algo '{algo}'")


def log_step_to_env_steps(algo: str, step: int, env_steps_per_step: int) -> int:
    """Map a TensorBoard step / checkpoint index to cumulative environment steps.

    rsl_rl writes iteration ``it`` (0-based) *after* that iteration's rollout and
    saves ``model_{it}.pt`` after ``it + 1`` rollouts. skrl writes / saves at the
    1-based ``timestep`` after that many vectorized steps.
    """
    if algo.lower() == "ppo":
        return (int(step) + 1) * int(env_steps_per_step)
    return int(step) * int(env_steps_per_step)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def git_state() -> dict:
    """Commit, dirty flag (tracked files only) and untracked code files."""
    commit = (_git("rev-parse", "HEAD") or "").strip() or None
    branch = (_git("rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None
    tracked_status = _git("status", "--porcelain", "--untracked-files=no") or ""
    untracked = _git(
        "ls-files", "--others", "--exclude-standard", "--", "scripts", "source"
    )
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(tracked_status.strip()),
        "modified_files": [ln[3:] for ln in tracked_status.splitlines() if ln.strip()],
        "untracked_code_files": [
            ln for ln in (untracked or "").splitlines() if ln.endswith(".py")
        ],
    }


def package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def gpu_info() -> dict:
    info: dict = {}
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return info
    if out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        keys = ("name", "driver", "memory_total")
        info.update(dict(zip(keys, parts)))
    return info


def write_run_info(log_dir: str, **fields) -> dict:
    """Create ``run_info.json`` (and ``git.diff`` if dirty) at the start of a run."""
    os.makedirs(log_dir, exist_ok=True)
    git = git_state()
    info = {
        "run_dir": os.path.abspath(log_dir),
        "run_name": os.path.basename(os.path.normpath(log_dir)),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "finished": False,
        "command": [sys.executable, *sys.argv],
        "git": git,
        "versions": package_versions(),
        "gpu": gpu_info(),
        "host": platform.node(),
        **fields,
    }
    if git["dirty"]:
        diff = _git("diff", "HEAD")
        if diff:
            Path(log_dir, GIT_DIFF_FILE).write_text(diff)
    _dump(log_dir, info)
    _report_run_dir(log_dir)
    return info


def finalize_run_info(log_dir: str, wall_clock_s: float, **fields) -> dict:
    """Mark the run finished; called only after training returned normally."""
    info = read_run_info(log_dir) or {}
    info.update(
        {
            "finished": True,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "wall_clock_s": round(float(wall_clock_s), 1),
            **fields,
        }
    )
    _dump(log_dir, info)
    return info


def read_run_info(log_dir: str) -> dict | None:
    path = Path(log_dir, RUN_INFO_FILE)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _dump(log_dir: str, info: dict) -> None:
    Path(log_dir, RUN_INFO_FILE).write_text(json.dumps(info, indent=2, default=str))


def _report_run_dir(log_dir: str) -> None:
    target = os.environ.get(RUN_DIR_FILE_ENV)
    if target:
        Path(target).write_text(os.path.abspath(log_dir) + "\n")
