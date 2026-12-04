#!/bin/bash
# Ablation, stage 1: the "pure" SFT warm-up (run comt_v96full_notok_seed7): the v96 recipe on the no-visual-token twin of
# the data, with every CoMT token, head, bottleneck and grounding loss off. The added tokens stay in the vocabulary (never
# in the data) so the model is otherwise identical. Same arguments as scripts/train_comt_stage1_warmup.sh:
#
#   GPUS=0,1,2,3 COMT_SFT_DATA=<sft data dir> COMT_TEACHERS_DIR=<expert weights> COMT_OUTPUT_DIR=<out> \
#     bash scripts/train_pure_stage1_warmup.sh [key=value overrides]
#
# The no-token data (comt_v95_depthall_notok.json) is derived from comt_v95_depthall.json by scripts/strip_visual_tokens.py
# the first time; the field caches are not needed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
: "${COMT_SFT_DATA:?set COMT_SFT_DATA to the SFT data directory}"
[ -f "$COMT_SFT_DATA/comt_v95_depthall_notok.json" ] || \
  python3 "$ROOT/scripts/strip_visual_tokens.py" "$COMT_SFT_DATA/comt_v95_depthall.json" "$COMT_SFT_DATA/comt_v95_depthall_notok.json"
export COMT_PURE=1 SFT_DATASET=comt_v95_depthall_notok RUN_NAME=${RUN_NAME:-comt_v96full_notok_seed7}
export TOKENIZED_PATH=${TOKENIZED_PATH:-$COMT_OUTPUT_DIR/tokenized/comt_v95_depthall_notok_instruct}
bash "$ROOT/scripts/train_comt_stage1_warmup.sh" \
  anchor_loss_weight=0.0 enable_anchor_tokens=false enable_bottleneck_mask=false \
  enable_dino_head=false enable_gist_head=false enable_object_depth=false enable_pointer_head=false \
  sam_alignment_check=false sam_allow_zero_tokens=false sam_empty_loss_weight=0.0 sam_precomputed_masks_required=false \
  v80_dino_field_recon=false v80_field_recon=false "$@"
