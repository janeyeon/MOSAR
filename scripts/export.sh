#!/usr/bin/env bash
# RLinf checkpoint -> openpi PyTorch checkpoint that the policy server loads.
#   scripts/export.sh runs/mosar 15      # -> runs/mosar/export_s15
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
RUN=${1:?run dir}; STEP=${2:-15}
PYTHONPATH=$ROOT/mosar:$ROOT/openpi/src "$TRAIN_PY" "$ROOT/mosar/export_rl_ckpt.py" \
    --ckpt "$RUN/checkpoints/global_step_$STEP" --out "$RUN/export_s$STEP" --assets-from "$MOSAR_BASE_CKPT"
