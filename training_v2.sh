#!/bin/bash
# PPO vs SAC batch for mark_v2 -> logs_thesis/v2 (options passed to training.sh).

exec "$(dirname "$(readlink -f "$0")")/training.sh" --robot v2 "$@"
