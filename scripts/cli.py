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
    default="rsl_rl_cfg_entry_point",
    help="Key for agent configuration in gym registry (e.g. 'rsl_rl_cfg_entry_point').",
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
    help="Resume training from a checkpoint under logs/rsl_rl/<experiment>/",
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
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import mark_tasks  # noqa: F401  # task registration side effect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "motion_tests"))
