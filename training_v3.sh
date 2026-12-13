#!/bin/bash
# PPO vs SAC batch for mark_v3 -> logs_thesis/v3 (options passed to training.sh).

exec "$(dirname "$(readlink -f "$0")")/training.sh" --robot v3 "$@"
