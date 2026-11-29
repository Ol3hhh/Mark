#!/bin/bash
# Thesis PPO-vs-SAC batch for mark_v3 balance (Mark-Flat-v3-Train) -> logs_thesis/v3.
# Same pipeline and budget as mark_v1/v2 (see training.sh): 98.3M env steps per run.
# The eval differs: no velocity command, so each checkpoint is tested on 256 robots
# with the training start disturbance scaled 1x / 2x / 3x (2x and 3x never trained on).
#
#   ./training_v3.sh --smoke                         # ~15 min pipeline test
#   ./training_v3.sh --reeval logs_thesis/v3         # re-measure existing runs (~10 min/run)
#   ./training_v3.sh --seeds 100,3                   # train + measure the missing seeds
#   ./training_v3.sh                                 # full batch, seeds 42,100,3 (~6 h)
#
# Seed 42 is already trained in logs_thesis/v3 (same config): run --reeval first, then
# --seeds 100,3; the final compare_runs covers every run below logs_thesis/v3.
# Any other training.sh option is passed through. Do not edit training.sh while it runs.

exec "$(dirname "$(readlink -f "$0")")/training.sh" --robot v3 "$@"
