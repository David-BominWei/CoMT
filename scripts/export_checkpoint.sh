#!/bin/bash
# Export a finished stage as the next stage's inputs: <out>/policy (servable HF dir, MODEL_PATH) and <out>/heads
# (COMT_HEADS_DIR). Wrapper around comt_rl.export_checkpoint (see its docstring for the options).
#
#   bash scripts/export_checkpoint.sh --sft-checkpoint <LlamaFactory checkpoint-400> --out <dir>          # SFT -> RL-1 inputs
#   bash scripts/export_checkpoint.sh --rl-step <.../checkpoints/EXP/global_step_100> --template <prev policy> --out <dir>   # RL-1 -> RL-2
#   bash scripts/export_checkpoint.sh --policy <hf dir> --heads <heads.pt> --template <prev policy> --out <dir>             # archived step
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export COMT_RL_ROOT=$ROOT/src/train/rl
# path arguments are given relative to the caller's directory: make them absolute before the cd
ARGS=(); prev=""
for a in "$@"; do
  case "$prev" in
    --sft-checkpoint|--rl-step|--template|--out|--policy|--heads) case "$a" in /*) ;; *) a=$PWD/$a ;; esac ;;
  esac
  ARGS+=("$a"); prev=$a
done
cd "$COMT_RL_ROOT"
python3 -m comt_rl.export_checkpoint ${ARGS[@]+"${ARGS[@]}"}
