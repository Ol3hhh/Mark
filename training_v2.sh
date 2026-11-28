#!/bin/bash
# Thesis PPO-vs-SAC batch for mark_v2 (Mark-Flat-v2-Train) -> logs_thesis/v2.
# Same pipeline and protocol as mark_v1 (see training.sh): 3 seeds x {PPO, SAC},
# 98.3M env steps each, deterministic eval + video, then compare_runs.py.
#
#   ./training_v2.sh                       # full batch (~10-11 h)
#   ./training_v2.sh --smoke               # ~15 min pipeline test on v2
#   ./training_v2.sh --algos sac --seeds 42 --out logs_thesis/_pilot/v2_sac
#                                          # pilot: one SAC run at full budget (~2.5 h)
#
# Any other training.sh option is passed through. Do not edit training.sh while it runs.

exec "$(dirname "$(readlink -f "$0")")/training.sh" --robot v2 "$@"
