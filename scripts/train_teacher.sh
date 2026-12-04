#!/bin/bash
# Stage 2: pure Vero RL from Qwen3-VL-4B-Instruct (experiment VERO_I_gspoDS_kl_600).
# Step 250 is the OPD teacher (Vero-I) for the CoMT RL stages and the RL control row of the paper.
#
#   GPUS=0,1,2,3 MODEL_PATH=<Qwen3-VL-4B-Instruct> COMT_DATA_DIR=<vero_subset dir> COMT_OUTPUT_DIR=<out> \
#     bash scripts/train_teacher.sh [extra hydra overrides]
#
# Config: src/train/rl/configs/vero_teacher.yaml (GSPO + dynamic sampling, KL 0.001, seed 930, 600 steps, save every 10).
# Data: the Vero-600k no-judge v2 subset (rows that need an LLM judge removed, so no judge server is started).
# Re-running with the same EXP resumes from the latest checkpoint (trainer.resume_mode=auto).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
: "${GPUS:?set GPUS, e.g. 0,1,2,3}"
: "${MODEL_PATH:?set MODEL_PATH to the Qwen3-VL-4B-Instruct directory}"
: "${COMT_DATA_DIR:?set COMT_DATA_DIR to the directory with the vero_subset jsonl files and images}"
: "${COMT_OUTPUT_DIR:?set COMT_OUTPUT_DIR (checkpoints and logs go here)}"

export COMT_RL_ROOT=$ROOT/src/train/rl
export MODEL_PATH COMT_OUTPUT_DIR
export TRAIN_FILES=${TRAIN_FILES:-$COMT_DATA_DIR/vero_subset_nojudge_v2_train.verl.jsonl}
export VAL_FILES=${VAL_FILES:-$COMT_DATA_DIR/vero_subset_nojudge_v2_val_small.verl.jsonl}
export IMAGE_ROOT=${IMAGE_ROOT:-$COMT_DATA_DIR}
export TRAINER_EXPERIMENT_NAME=${EXP:-VERO_I_gspoDS_kl_600}
export VLLM_USE_V1=1 RAY_DEDUP_LOGS=0 WANDB_MODE=${WANDB_MODE:-offline}
N=$(echo "${GPUS//,/ }" | wc -w)

mkdir -p "$COMT_OUTPUT_DIR/logs"
cd "$COMT_RL_ROOT"
CUDA_VISIBLE_DEVICES=$GPUS python3 -m verl.trainer.main_ppo \
  --config-path="$COMT_RL_ROOT/configs" --config-name=vero_teacher \
  trainer.n_gpus_per_node="$N" "$@" 2>&1 | tee -a "$COMT_OUTPUT_DIR/logs/$TRAINER_EXPERIMENT_NAME.log"
