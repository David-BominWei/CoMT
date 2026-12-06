#!/bin/bash
# Create a Python environment from an exact freeze in requirements/ (uv venv + uv pip).
#
#   bash scripts/setup_env.sh comt <venv dir>     ONE environment for every stage (SFT warm-up, RL, export, evaluation):
#                                                 python 3.10, torch 2.10.0 cu128, transformers 5.20.1, deepspeed 0.19.7,
#                                                 vllm 0.17.0, ray 2.59, VLMEvalKit; causal-conv1d and flash-attn 2.8.3 are
#                                                 compiled here (CUDA 12.x toolkit, ~1 h; FLASH_ATTN=0 skips both)
#
# The three freezes of the paper's own runs are still available, for a bit-exact reproduction of the SFT numbers
# (the SFT ran on transformers 4.57; under 5.20 it is numerically equivalent but not bit-identical, see docs/Install.md):
#   bash scripts/setup_env.sh sft  <venv dir>     python 3.11, torch 2.10.0 cu128, transformers 4.57.1, deepspeed 0.16.9
#   bash scripts/setup_env.sh rl   <venv dir>     python 3.10, torch 2.10.0 cu128, transformers 5.20.1, vllm 0.17.0, ray 2.59
#   bash scripts/setup_env.sh eval <venv dir>     python 3.10, torch 2.14.1 cu130, transformers 5.20.2, VLMEvalKit
#
# Needs `uv` (https://docs.astral.sh/uv/) and network access to PyPI, download.pytorch.org and (for the python) GitHub.
# The repo's own packages are installed editable from this checkout at the end; nothing else is written outside <venv dir>.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV=${1:?comt, sft, rl or eval}; DIR=${2:?venv directory}
case "$DIR" in /*) ;; *) DIR=$PWD/$DIR ;; esac
UV=${UV:-uv}
CU128=(--extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match)
case $ENV in
  comt) PYV=3.10; LOCK=requirements/comt.lock; INDEX=("${CU128[@]}");;
  sft)  PYV=3.11; LOCK=requirements/sft.lock;  INDEX=();;
  rl)   PYV=3.10; LOCK=requirements/rl.lock;   INDEX=("${CU128[@]}");;
  eval) PYV=3.10; LOCK=requirements/eval.lock; INDEX=();;
  *) echo "unknown env $ENV" >&2; exit 1;;
esac
$UV python install "$PYV"
[ -x "$DIR/bin/python" ] || $UV venv "$DIR" --python "$PYV"
PY=$DIR/bin/python
pip() { $UV pip install --python "$PY" "$@"; }

build_cuda_extensions() {  # causal-conv1d (vllm's Mamba kernels, a few minutes) and flash-attn (~1 h), against the installed torch
  [ "${FLASH_ATTN:-1}" = 1 ] || return 0
  # flash-attn has no wheel for every torch/CUDA/arch combination; build it against the installed torch.
  # CUDA_HOME must hold a CUDA 12.x toolkit (nvcc); TORCH_CUDA_ARCH_LIST selects the GPU (8.6 = RTX A6000).
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; export PATH=$CUDA_HOME/bin:$PATH
  export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6} MAX_JOBS=${MAX_JOBS:-32}
  pip --no-deps --no-build-isolation "$(grep -E '^causal[-_]conv1d==' "$ROOT/$LOCK")"
  pip --no-deps --no-build-isolation "flash-attn==2.8.3.post2"
}

# The lock is a complete freeze of a working environment, so it is installed as is (--no-deps): a dependency
# resolution would fail on vllm 0.17.0's metadata (transformers<5) although the RL runs used transformers 5.20.1.
# CUDA extensions without a wheel for this torch (causal-conv1d, flash-attn) are built afterwards against the
# installed torch (--no-build-isolation; an isolated build would compile against a different torch).
grep -vE '^(causal[-_]conv1d|flash[-_]attn)==' "$ROOT/$LOCK" > "$DIR/lock.txt"
pip --no-deps -r "$DIR/lock.txt" "${INDEX[@]}"
case $ENV in
  sft)
    pip -e "$ROOT[experts]" --no-deps
    pip -e "$ROOT/src/experts/sam3" --no-deps
    pip -e "$ROOT/src/train/sft" --no-deps
    $PY -c "import torch, transformers, deepspeed, llamafactory, comt_sft, comt_model, sam3, depth_anything_v2; print('sft env OK: torch', torch.__version__, 'transformers', transformers.__version__, 'deepspeed', deepspeed.__version__)"
    ;;
  comt)
    build_cuda_extensions
    pip -e "$ROOT[experts]" --no-deps
    pip -e "$ROOT/src/experts/sam3" --no-deps
    pip -e "$ROOT/src/train/sft" --no-deps
    pip -e "$ROOT/src/train/rl" --no-deps
    pip -e "$ROOT/src/eval/VLMEvalKit" --no-deps
    $PY -c "import torch, transformers, deepspeed, vllm, ray, llamafactory, comt_sft, verl, vero_reward, comt_rl, comt_model, sam3, depth_anything_v2, vlmeval; from verl.trainer.ppo.ray_trainer import RayPPOTrainer; assert RayPPOTrainer.__mro__[1].__name__ == 'CoMTTrainerMixin'; print('comt env OK: torch', torch.__version__, 'transformers', transformers.__version__, 'deepspeed', deepspeed.__version__, 'vllm', vllm.__version__)"
    [ "${FLASH_ATTN:-1}" = 1 ] && $PY -c "import flash_attn; print('flash-attn', flash_attn.__version__)"
    ;;
  rl)
    build_cuda_extensions
    pip -e "$ROOT[experts]" --no-deps
    pip -e "$ROOT/src/experts/sam3" --no-deps
    pip -e "$ROOT/src/train/rl" --no-deps
    $PY -c "import torch, transformers, vllm, ray, verl, vero_reward, comt_rl, comt_model, sam3; from verl.trainer.ppo.ray_trainer import RayPPOTrainer; assert RayPPOTrainer.__mro__[1].__name__ == 'CoMTTrainerMixin'; print('rl env OK: torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__, 'ray', ray.__version__)"
    [ "${FLASH_ATTN:-1}" = 1 ] && $PY -c "import flash_attn; print('flash-attn', flash_attn.__version__)"
    ;;
  eval)
    pip -e "$ROOT/src/eval/VLMEvalKit" --no-deps
    $PY -c "import torch, transformers, vlmeval, openai; print('eval env OK: torch', torch.__version__, 'transformers', transformers.__version__)"
    ;;
esac
echo "$ENV environment ready: $PY"
