# Launch Isaac Sim

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Agent script for Mark")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate"
)
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Key for agent configuration in gym registry "
        "(e.g. 'rsl_rl_cfg_entry_point', 'skrl_sac_cfg_entry_point')."
    ),
)
parser.add_argument(
    "--algorithm",
    type=str,
    default=None,
    choices=["PPO", "SAC", "ppo", "sac"],
    help="RL algorithm shortcut ('PPO' -> rsl_rl_cfg_entry_point, 'SAC' -> skrl_sac_cfg_entry_point).",
)
parser.add_argument(
    "--seed",
    type=int,
    default=None,
    help="Seed override for environment and RL agent.",
)
parser.add_argument(
    "--task",
    type=str,
    default="Mark-Flat-v1-Play",
    choices=[
        "Mark-Flat-v1-Play",
        "Mark-Flat-v1-Train",
        "Mark-Flat-v1-RA",
        "Mark-Flat-v1-Check",
        "Mark-Flat-v2-Play",
        "Mark-Flat-v2-Train",
        "Mark-Flat-v2-SAC-Train",
        "Mark-Flat-v2-RA",
        "Mark-Flat-v2-Check",
        "Mark-Flat-v3-Play",
        "Mark-Flat-v3-Train",
        "Mark-Flat-v3-RA",
        "Mark-Flat-v3-Check",
    ],
    help="Name of the task",
)
parser.add_argument(
    "--resume",
    action="store_true",
    default=False,
    help="Resume training from a checkpoint under logs/{rsl_rl,skrl}/<experiment>/",
)
parser.add_argument(
    "--load_run",
    type=str,
    default=None,
    help="Run folder name to resume from (regex OK; default: latest matching).",
)
parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Checkpoint filename to resume from (regex OK; default: latest model_*.pt).",
)
parser.add_argument(
    "--eval_run_dir",
    type=str,
    default=None,
    help=(
        "Evaluate the checkpoints of this training run directory (use with a *-Train "
        "task and the run's --agent) instead of training. Writes <run>/eval/eval.json."
    ),
)
parser.add_argument(
    "--eval_checkpoints",
    type=str,
    default="all",
    help="'all', 'final' or N (every N-th checkpoint plus the final one).",
)
parser.add_argument(
    "--eval_levels",
    type=str,
    default=None,
    help="Comma-separated forward-velocity commands [m/s] (default: 0,-0.3,-0.6,-1.0).",
)
parser.add_argument(
    "--eval_perturb_scales",
    type=str,
    default=None,
    help=(
        "Balance tasks without a velocity command (mark_v3): comma-separated "
        "multipliers of the training reset disturbance (default: 1,2,3)."
    ),
)
parser.add_argument(
    "--eval_episode_s",
    type=float,
    default=None,
    help="Override evaluation episode length in seconds (default: training length).",
)
parser.add_argument(
    "--video",
    action="store_true",
    default=False,
    help="With --eval_run_dir: record <run>/eval/video.mp4 instead of metrics.",
)
parser.add_argument(
    "--video_level",
    type=float,
    default=-1.0,
    help="Forward-velocity command for --video [m/s].",
)
parser.add_argument(
    "--video_length_s", type=float, default=10.0, help="Video length in seconds."
)
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()
if args_cli.eval_run_dir is not None and not args_cli.task.endswith("-Train"):
    parser.error(
        "--eval_run_dir requires a *-Train task (evaluation uses the training MDP)"
    )
if args_cli.video:
    if args_cli.eval_run_dir is None:
        parser.error("--video requires --eval_run_dir")
    args_cli.enable_cameras = True
if args_cli.agent is not None:
    _agent_alias = args_cli.agent.strip().lower()
    if _agent_alias == "sac":
        args_cli.agent = "skrl_sac_cfg_entry_point"
    elif _agent_alias == "ppo":
        args_cli.agent = "rsl_rl_cfg_entry_point"
elif args_cli.algorithm is not None and args_cli.algorithm.upper() == "SAC":
    args_cli.agent = "skrl_sac_cfg_entry_point"
else:
    args_cli.agent = "rsl_rl_cfg_entry_point"

if args_cli.task.endswith("-RA") and args_cli.agent != "rsl_rl_cfg_entry_point":
    print(
        f"[WARN]: Task '{args_cli.task}' runs a random-action agent; "
        f"ignoring --agent/--algorithm ('{args_cli.agent}')."
    )

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- post-Kit bootstrap (safe to import isaaclab_tasks / mark_tasks / pxr) ---
_REPO_ROOT = Path(__file__).resolve().parents[1]
# Editable install optional: resolve mark_tasks from the repo even if not pip-installed.
sys.path.insert(0, str(_REPO_ROOT / "source"))
sys.path.insert(0, str(_REPO_ROOT / "motion_tests"))

import mark_tasks  # noqa: F401  # gym.register side effect

# When invoked as `python scripts/cli.py ...`, this file is loaded as `__main__`,
# but agent.py does `from cli import ...`. Alias so the second import reuses the
# same AppLauncher instead of starting Isaac Sim twice.
if __name__ == "__main__":
    sys.modules.setdefault("cli", sys.modules["__main__"])
    from agent import main as _agent_main

    try:
        _agent_main()
    finally:
        if simulation_app.is_running():
            simulation_app.close()
