#!/usr/bin/env bash
# Train MOSAR on the four RoboLab training tasks (Table 1).
#   scripts/train.sh [run_name] [hydra overrides...]
# Writes runs/<run_name>/ (default: mosar): checkpoints/global_step_{5,10,15}, tensorboard logs, train.log.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NAME=${1:-mosar}; shift || true
export MOSAR_RUN_DIR=$MOSAR_OUT/$NAME
mkdir -p "$MOSAR_RUN_DIR"

# MOSAR inputs: teacher/student prompt maps and the per-task training prompts
export OPSD_SF_INSTR_MAP=$MOSAR_DATA/sf_instr_map.json          # student prompt -> teacher prompt
export OPSD_SF_STUDENT_MAP=$MOSAR_DATA/sf_instr_map_rev.json    # teacher prompt -> student prompts
export OPSD_PROMPT_SPLIT=$MOSAR_DATA/prompt_final_split.json    # 10 training prompts per task
# run state: the student prompts of the current iteration (written by the actor, read by the environments)
export OPSD_PROMPT_ASSIGN=$MOSAR_RUN_DIR/prompt_assign.json
export OPSD_GUARD_MARKER=$MOSAR_RUN_DIR/.collapse
export OPSD_JS_SEED=20260922     # student-prompt sampling seed of the reported run
export OPSD_FP32=1               # fp32 master weights

export ROBOLAB_RENDER_INTERVAL=60 ROBOLAB_HDF5_EXPORT=0
export CUDA_VISIBLE_DEVICES=$MOSAR_GPUS
export MOSAR_GPU_PLACEMENT=0-$(( $(tr ',' '\n' <<<"$MOSAR_GPUS" | wc -l) - 1 ))
export EMBODIED_PATH=$ROOT/RLinf/examples/embodiment
# mosar/ first: its sitecustomize.py installs the RoboLab environment in every Ray worker
export PYTHONPATH=$ROOT/mosar:$ROOT/RLinf:$ROOT/openpi/src:$ROOT/robolab${PYTHONPATH:+:$PYTHONPATH}
export RAY_ADDRESS=local PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_NVLS_ENABLE=0 NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_CUMEM_ENABLE=0

"$TRAIN_PY" "$ROOT/RLinf/examples/embodiment/train_embodied_agent.py" \
    --config-path "$ROOT/configs" --config-name mosar_robolab "$@" 2>&1 | tee -a "$MOSAR_RUN_DIR/train.log"
