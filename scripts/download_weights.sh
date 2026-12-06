#!/bin/bash
# Download the frozen expert weights (and, with BASE=1, the base model) at the revisions the paper's runs used,
# and check their sha256.
#
#   COMT_TEACHERS_DIR=<dir> bash scripts/download_weights.sh          sam3/sam3.pt, Depth-Anything-V2-Large/, dinov2-with-registers-large/
#   BASE=1 COMT_TEACHERS_DIR=<dir> bash scripts/download_weights.sh   ... plus Qwen3-VL-4B-Instruct/ (MODEL_PATH of the SFT and teacher stages)
#
# facebook/sam3 is gated: accept its terms on the Hub and log in (`hf auth login`, or HF_TOKEN). Needs huggingface_hub >= 0.34
# (`hf` CLI; any of the three environments has it). Files already present with the right hash are not downloaded again.
set -euo pipefail
: "${COMT_TEACHERS_DIR:?set COMT_TEACHERS_DIR to the directory that will hold the weights}"
D=$COMT_TEACHERS_DIR
HF=${HF:-hf}; command -v "$HF" >/dev/null || HF=huggingface-cli

check() {  # check <file> <sha256>
  echo "$2  $1" | sha256sum -c --quiet - && echo "ok  $1"
}
fetch() {  # fetch <repo> <revision> <file> <local subdir>
  "$HF" download "$1" "$3" --revision "$2" --local-dir "$D/$4" >/dev/null
}
snapshot() {  # snapshot <repo> <revision> <local subdir>
  "$HF" download "$1" --revision "$2" --local-dir "$D/$3" >/dev/null
}

mkdir -p "$D"
# SAM3 (image model checkpoint, 3.45 GB)
fetch facebook/sam3 3c879f39826c281e95690f02c7821c4de09afae7 sam3.pt sam3
check "$D/sam3/sam3.pt" 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
# Depth Anything V2 Large (1.34 GB)
fetch depth-anything/Depth-Anything-V2-Large cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9 depth_anything_v2_vitl.pth Depth-Anything-V2-Large
check "$D/Depth-Anything-V2-Large/depth_anything_v2_vitl.pth" a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345
# DINOv2 with registers, large (HF snapshot, 1.22 GB)
snapshot facebook/dinov2-with-registers-large e4c89a4e05589de9b3e188688a303d0f3c04d0f3 dinov2-with-registers-large
check "$D/dinov2-with-registers-large/model.safetensors" edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b
# base model (8.9 GB)
if [ "${BASE:-0}" = 1 ]; then
  snapshot Qwen/Qwen3-VL-4B-Instruct ebb281ec70b05090aa6165b016eac8ec08e71b17 Qwen3-VL-4B-Instruct
  check "$D/Qwen3-VL-4B-Instruct/model-00001-of-00002.safetensors" 30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9
  check "$D/Qwen3-VL-4B-Instruct/model-00002-of-00002.safetensors" 046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6
  echo "MODEL_PATH=$D/Qwen3-VL-4B-Instruct"
fi
echo "COMT_TEACHERS_DIR=$D"
