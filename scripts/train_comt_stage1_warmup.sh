#!/bin/bash
# Stage 1: CoMT SFT warm-up from Qwen3-VL-4B-Instruct (experiment comt_v96full_tokinit_seed7).
# Full-parameter SFT with the vision tower frozen, 1 epoch = 400 steps at effective batch 32, a checkpoint every 50
# steps. Checkpoint 400 is the start of RL-1 (scripts/export_checkpoint.sh --sft-checkpoint).
#
#   GPUS=0,1,2,3 COMT_SFT_DATA=<sft data dir> COMT_TEACHERS_DIR=<expert weights> COMT_OUTPUT_DIR=<out> \
#     bash scripts/train_comt_stage1_warmup.sh [extra key=value overrides]
#
# COMT_SFT_DATA holds comt_v95_depthall.json and the precomputed teacher caches the config reads:
#   sam_masks/sam3_1per_mask_depth, sam_masks/sam3_1per_mask_dino, v95_global_gist, v95_depth_field, v80_dino_field
# COMT_TEACHERS_DIR/sam3/sam3.pt is the frozen SAM3 that decodes the SAM-token prompts during training.
# Optional: MODEL_PATH (default COMT_TEACHERS_DIR/Qwen3-VL-4B-Instruct, the pinned copy of download_weights.sh BASE=1),
# RUN_NAME, TOKENIZED_PATH, MASTER_PORT.
#
# The tokenized dataset is written to TOKENIZED_PATH on the first run and reused afterwards. LlamaFactory reuses
# whatever cache sits at that path, so give a new path whenever the data changes.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SFT=$ROOT/src/train/sft
: "${GPUS:?set GPUS, e.g. 0,1,2,3}"
: "${COMT_SFT_DATA:?set COMT_SFT_DATA to the SFT data directory}"
: "${COMT_TEACHERS_DIR:?set COMT_TEACHERS_DIR to the directory with sam3/sam3.pt}"
: "${COMT_OUTPUT_DIR:?set COMT_OUTPUT_DIR (checkpoints, logs and the tokenized cache go here)}"
if [ -z "${MODEL_PATH:-}" ]; then
  MODEL_PATH=$COMT_TEACHERS_DIR/Qwen3-VL-4B-Instruct
  [ -f "$MODEL_PATH/config.json" ] || { echo "no base model at $MODEL_PATH: set MODEL_PATH or run BASE=1 bash scripts/download_weights.sh" >&2; exit 1; }
fi
RUN_NAME=${RUN_NAME:-comt_v96full_tokinit_seed7}
TOKENIZED_PATH=${TOKENIZED_PATH:-$COMT_OUTPUT_DIR/tokenized/comt_v95_depthall_instruct}
NP=$(echo "${GPUS//,/ }" | wc -w)
EFF=32
GA=$(( EFF / NP ))
[ $(( NP * GA )) -eq $EFF ] || { echo "$NP GPUs cannot give an effective batch of $EFF exactly" >&2; exit 1; }

# dataset registry: the comt stage opens the json by the path given here, so it must be absolute; image and mask paths
# inside the json are relative to COMT_SFT_DATA (media_dir), as are the keys of the per-image caches (cache_key_root).
# SFT_DATASET names the json (train_pure_stage1_warmup.sh uses the no-token twin comt_v95_depthall_notok).
SFT_DATASET=${SFT_DATASET:-comt_v95_depthall}
DATASET_DIR=$COMT_OUTPUT_DIR/dataset_info
mkdir -p "$DATASET_DIR" "$COMT_OUTPUT_DIR/logs" "$COMT_OUTPUT_DIR/checkpoints"
printf '{\n  "%s": {"file_name": "%s"}\n}\n' "$SFT_DATASET" "$COMT_SFT_DATA/$SFT_DATASET.json" > "$DATASET_DIR/dataset_info.json"

# CoMT switches read from the environment (as in the v96 run)
export COMT_V80_DISTINCT_PADS=1          # gdino field pads = the 16 distinct <|gdino_pad_k|> tokens
if [ "${COMT_PURE:-0}" != 1 ]; then      # the pure ablation keeps the vocabulary but trains no token, head or bottleneck
  export COMT_ANCHOR_LR=2e-5             # the grounding heads train at 2e-5 while the LM runs at 5e-6
  export COMT_FORCE_NEWTOKEN_INIT=1      # re-init the 27 added-token rows to base scale with distinct directions
  export COMT_BOTTLENECK_SCHEDULE=trapezoid COMT_BN_WARMUP_STEPS=50 \
         COMT_BN_START=0.3 COMT_BN_PEAK=0.5 COMT_BN_END=0.3 COMT_BN_PEAKFRAC=0.5   # bottleneck probability 0.3 -> 0.5 -> 0.3
else
  unset COMT_ANCHOR_LR COMT_FORCE_NEWTOKEN_INIT COMT_BOTTLENECK_SCHEDULE COMT_BN_WARMUP_STEPS COMT_BN_START COMT_BN_PEAK COMT_BN_END COMT_BN_PEAKFRAC
fi
unset COMT_V70_NO_REINJECT               # the v96 run trains without the image-blind ablation forward
export SAM3_CHECKPOINT_PATH=$COMT_TEACHERS_DIR/sam3/sam3.pt
export COMT_TEACHERS_DIR
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=${WANDB_PROJECT:-comt-sft} WANDB_MODE=${WANDB_MODE:-offline}
# the original host needed these for NCCL (several NICs; a ZeRO-2 P2P transfer hung); override if your host does not
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo} NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1} TORCH_NCCL_ASYNC_ERROR_HANDLING=1

D=$COMT_SFT_DATA
# the precomputed caches: a missing or empty one does not stop training, its loss term is just 0, so warn up front
# (the pure ablation trains no head and reads none of them)
if [ "${COMT_PURE:-0}" != 1 ]; then
  for c in sam_masks/sam3_1per_mask_depth sam_masks/sam3_1per_mask_dino v95_global_gist v95_depth_field v80_dino_field; do
    if [ -z "$(ls -A "$D/$c" 2>/dev/null | head -1)" ]; then
      echo "WARNING: cache $D/$c is missing or empty; its loss term will be 0 (see src/train/sft/README.md)" >&2
    fi
  done
fi
cd "$SFT"
CUDA_VISIBLE_DEVICES=$GPUS FORCE_TORCHRUN=1 NNODES=1 NODE_RANK=0 NPROC_PER_NODE=$NP \
MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29196} \
python3 -m llamafactory.cli train configs/comt_v96.yaml \
  model_name_or_path="$MODEL_PATH" dataset="$SFT_DATASET" \
  dataset_dir="$DATASET_DIR" media_dir="$D" \
  tokenized_path="$TOKENIZED_PATH" \
  object_depth_masks_dir="$D/sam_masks/sam3_1per_mask_depth" \
  dino_masks_dir="$D/sam_masks/sam3_1per_mask_dino" \
  global_gist_dir="$D/v95_global_gist" \
  cache_key_root="$D" \
  gdepth_field_dir="$D/v95_depth_field" \
  dino_field_dir="$D/v80_dino_field" \
  deepspeed="$SFT/configs/ds_z2.json" \
  output_dir="$COMT_OUTPUT_DIR/checkpoints/$RUN_NAME" run_name="$RUN_NAME" \
  gradient_accumulation_steps="$GA" "$@" 2>&1 | tee -a "$COMT_OUTPUT_DIR/logs/$RUN_NAME.log"
