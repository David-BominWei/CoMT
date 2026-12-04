#!/bin/bash
# Stages 3-4: CoMT RL. PHASE=rl1 trains 100 steps from the SFT checkpoint-400; PHASE=rl2 trains 50 more steps from the
# RL-1 step-100 weights and heads (cumulative step 150 = the best checkpoint).
#
#   PHASE=rl1|rl2 GPUS=0,1,2,3 \
#   MODEL_PATH=<policy HF dir>          rl1: servable copy of SFT checkpoint-400; rl2: the RL-1 step-100 policy
#   COMT_HEADS_DIR=<heads dir>          rl1: heads of checkpoint-400; rl2: heads dir of the RL-1 step-100 heads
#                                       Both come from scripts/export_checkpoint.sh (--sft-checkpoint for rl1,
#                                       --rl-step <out>/checkpoints/COMTV96_opd_tokadv_from_ck400/global_step_100 for rl2).
#   COMT_OPD_TEACHER=<Vero-I step 250>  OPD teacher (scripts/train_teacher.sh)
#   COMT_TEACHERS_DIR=<expert weights>  sam3/sam3.pt, dinov2-with-registers-large/, Depth-Anything-V2-Large/
#   COMT_DATA_DIR=<vero_subset dir> COMT_OUTPUT_DIR=<out> OPENAI_API_KEY=<key> (or COMT_ENV_FILE=<.env with the key>) \
#     bash scripts/train_comt_stage2_rl.sh [extra hydra overrides]
#
# Configs: src/train/rl/configs/comt_rl1.yaml, comt_rl2.yaml (shared settings in comt_base.yaml).
# The grounding service (comt_rl.ground_server: gpt-4o-mini phrase extraction + SAM3 / DINOv2 / Depth Anything targets)
# runs on the first GPU in a restart loop and parks its models on CPU between requests. A healthy service already on
# COMT_GROUND_PORT is reused.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
PHASE=${PHASE:?set PHASE=rl1 or PHASE=rl2}
: "${GPUS:?set GPUS, e.g. 0,1,2,3}"
: "${MODEL_PATH:?set MODEL_PATH to the policy HF directory}"
: "${COMT_HEADS_DIR:?set COMT_HEADS_DIR to the heads directory of the policy}"
: "${COMT_OPD_TEACHER:?set COMT_OPD_TEACHER to the Vero-I step-250 HF directory}"
: "${COMT_TEACHERS_DIR:?set COMT_TEACHERS_DIR to the directory with the SAM3 / DINOv2 / Depth Anything weights}"
: "${COMT_DATA_DIR:?set COMT_DATA_DIR to the directory with the vero_subset jsonl files and images}"
: "${COMT_OUTPUT_DIR:?set COMT_OUTPUT_DIR (checkpoints and logs go here)}"
case "$PHASE" in
  rl1) CONFIG=comt_rl1; EXP=${EXP:-COMTV96_opd_tokadv_from_ck400} ;;
  rl2) CONFIG=comt_rl2; EXP=${EXP:-COMTV96_opd_decay_from_s100} ;;
  *) echo "PHASE must be rl1 or rl2" >&2; exit 1 ;;
esac

export COMT_RL_ROOT=$ROOT/src/train/rl
export MODEL_PATH COMT_HEADS_DIR COMT_OPD_TEACHER COMT_TEACHERS_DIR COMT_OUTPUT_DIR
export TRAIN_FILES=${TRAIN_FILES:-$COMT_DATA_DIR/vero_subset_nojudge_v3mi_train.verl.jsonl}
export VAL_FILES=${VAL_FILES:-$COMT_DATA_DIR/vero_subset_nojudge_v3mi_val_small.verl.jsonl}
export IMAGE_ROOT=${IMAGE_ROOT:-$COMT_DATA_DIR}
export TRAINER_EXPERIMENT_NAME=$EXP
CKD=$COMT_OUTPUT_DIR/checkpoints/$EXP
N=$(echo "${GPUS//,/ }" | wc -w)

# span guard (vLLM logits processor comt_rl.guard_v94:CoMTSpanGuardV94, set in the config)
export COMT_GUARD_RL=1 COMT_SAM_EMPTY_MODE=choice COMT_N_GDINO_PADS=16
export COMT_MAX_SPANS=32 COMT_POINT_BUDGET=24 COMT_NOREPEAT_NGRAM=4
export COMT_MI_NUDGE_P=0 COMT_MI_NUDGE_BIAS=6 COMT_MI_NUDGE_WIN=24
# grounding-head losses in the actor (comt_rl.actor_aux) and the token-level advantage tensors
export COMT_AUX=1 COMT_AUX_TOKENIZER=$MODEL_PATH COMT_AUX_COEF=0.1 COMT_AUX_SAM=1 COMT_AUX_SAVE_DIR=$CKD/comt_heads
export COMT_TOK_ADV=1 COMT_VIZ_EVERY=10
# long rollouts on one rank must not time out the others; numpy hugepage madvise stalls the dataloader on fragmented hosts
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600 NCCL_TIMEOUT=3600 NUMPY_MADVISE_HUGEPAGE=0
export VLLM_USE_V1=1 RAY_DEDUP_LOGS=0 WANDB_MODE=${WANDB_MODE:-offline}

mkdir -p "$COMT_OUTPUT_DIR/logs" "$CKD"
LOG=$COMT_OUTPUT_DIR/logs

# grounding service
export COMT_GROUND_PORT=${COMT_GROUND_PORT:-52099}
health() { curl -s -o /dev/null "http://127.0.0.1:$COMT_GROUND_PORT/health"; }
if ! health; then
  (
    export CUDA_VISIBLE_DEVICES=${GPUS%%,*}
    while :; do   # the service exits on purpose when its GPU memory leaks past GROUND_HEAL_MIB; restart it
      echo "$(date '+%F %T') starting ground_server" >> "$LOG/ground_server_$EXP.log"
      python3 -m comt_rl.ground_server --port "$COMT_GROUND_PORT" --cache "$COMT_OUTPUT_DIR/ground_cache/$EXP" \
        --targets --offload --noun-fallback >> "$LOG/ground_server_$EXP.log" 2>&1 || true
      echo "$(date '+%F %T') ground_server exited; restarting in 5 s" >> "$LOG/ground_server_$EXP.log"
      sleep 5
    done
  ) &
  echo $! > "$LOG/ground_server_$EXP.pid"   # the restart loop; kill it (then the server) to stop the service
  for _ in $(seq 1 60); do health && break; sleep 10; done
fi
health || { echo "grounding service did not start; see $LOG/ground_server_$EXP.log" >&2; exit 1; }

cd "$COMT_RL_ROOT"
CUDA_VISIBLE_DEVICES=$GPUS python3 -m verl.trainer.main_ppo \
  --config-path="$COMT_RL_ROOT/configs" --config-name="$CONFIG" \
  trainer.n_gpus_per_node="$N" "$@" 2>&1 | tee -a "$LOG/$EXP.log"
