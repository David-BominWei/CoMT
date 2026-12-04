#!/bin/bash
# Ablation, stage 2: the "pure" RL, 150 steps from the pure SFT checkpoint-400 with every CoMT token component off
# (experiment NOTOK96_opd_from_ck400; config src/train/rl/configs/comt_pure.yaml). The policy is served as it is
# (the pure SFT saves no head tensors), so no export step is needed between the two stages.
#
#   GPUS=0,1,2,3 MODEL_PATH=<pure SFT checkpoint-400> COMT_OPD_TEACHER=<Vero-I step 250 HF dir> \
#   COMT_DATA_DIR=<vero_subset dir> COMT_OUTPUT_DIR=<out> bash scripts/train_pure_stage2_rl.sh [extra hydra overrides]
#
# Re-running with the same EXP resumes from the latest checkpoint. Step 150 is the paper's pure-RL row.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
: "${GPUS:?set GPUS, e.g. 0,1,2,3}"
: "${MODEL_PATH:?set MODEL_PATH to the pure SFT checkpoint-400 (an HF directory)}"
: "${COMT_OPD_TEACHER:?set COMT_OPD_TEACHER to the Vero-I step-250 HF directory}"
: "${COMT_DATA_DIR:?set COMT_DATA_DIR to the directory with the vero_subset jsonl files and images}"
: "${COMT_OUTPUT_DIR:?set COMT_OUTPUT_DIR (checkpoints and logs go here)}"
EXP=${EXP:-NOTOK96_opd_from_ck400}

export COMT_RL_ROOT=$ROOT/src/train/rl
export MODEL_PATH COMT_OPD_TEACHER COMT_OUTPUT_DIR
export TRAIN_FILES=${TRAIN_FILES:-$COMT_DATA_DIR/vero_subset_nojudge_v3mi_train.verl.jsonl}
export VAL_FILES=${VAL_FILES:-$COMT_DATA_DIR/vero_subset_nojudge_v3mi_val_small.verl.jsonl}
export IMAGE_ROOT=${IMAGE_ROOT:-$COMT_DATA_DIR}
export TRAINER_EXPERIMENT_NAME=$EXP
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600 NCCL_TIMEOUT=3600 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_USE_V1=1 RAY_DEDUP_LOGS=0 WANDB_MODE=${WANDB_MODE:-offline}
N=$(echo "${GPUS//,/ }" | wc -w)

mkdir -p "$COMT_OUTPUT_DIR/logs"
cd "$COMT_RL_ROOT"
CUDA_VISIBLE_DEVICES=$GPUS python3 -m verl.trainer.main_ppo \
  --config-path="$COMT_RL_ROOT/configs" --config-name=comt_pure \
  trainer.n_gpus_per_node="$N" "$@" 2>&1 | tee -a "$COMT_OUTPUT_DIR/logs/$EXP.log"
