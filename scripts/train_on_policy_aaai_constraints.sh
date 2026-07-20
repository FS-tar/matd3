#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname "$0")/train_mappo_aaai_constraints.sh" "$@"
