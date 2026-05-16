#!/usr/bin/env bash
# Téléop main + stack associée (voir scripts/hri pour options).
set -e
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec bash "$WS/scripts/hri/run_arm_hand_teleop.sh" "$@"
