#!/bin/bash
# Evaluate any HF vision-language model with VLMEvalKit against local vLLM servers (one per GPU).
# The CoMT protocol of the paper is scripts/eval_comt.sh; this script is for other models (baselines).
#
#   NAME=<label> MODEL=<hf dir> GPUS=0,1 [EVAL_PYTHON=<python of a separate eval env>] COMT_EVAL_DIR=<out> \
#     bash scripts/eval.sh [--lite] [run_eval.py options, e.g. --data MMStar HRBench4K]
#
# By default it runs the paper's 16 benchmarks in full. --data picks a subset.
# --lite runs the lite subsets (about 300 items per benchmark) used to monitor training instead.
#
# Run it with the environment of scripts/setup_env.sh comt active (vllm and vlmeval). With the paper's separate
# environments: RL env active, EVAL_PYTHON = the eval env's python (it runs the VLMEvalKit client).
# Defaults follow the paper's baseline rows: native resolution, Qwen3-VL sampling, 16k tokens, no extra prompt.
# Optional: VERO_PROMPT=1 (Vero's <think>/<answer> system prompt), REASONING_PARSER ("" for models without
# </think>, e.g. Instruct), EXTRA_SERVE_ARGS, BASE_PORT, NPROC.
# The judge key is OPENAI_API_KEY.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
E=$ROOT/src/eval
: "${NAME:?set NAME (a label for the outputs)}" "${MODEL:?set MODEL to the HF model dir}" "${GPUS:?set GPUS}"
EVAL_PYTHON=${EVAL_PYTHON:-$(command -v python)}   # the VLMEvalKit client; the active environment unless a separate eval env is given
export COMT_EVAL_DIR=${COMT_EVAL_DIR:-$PWD/eval_outputs}
BASE_PORT=${BASE_PORT:-8120}; NPROC=${NPROC:-64}
N=$(echo "${GPUS//,/ }" | wc -w); PORTS=$BASE_PORT-$((BASE_PORT + N - 1))
EXTRA=(); [ "${VERO_PROMPT:-0}" = 1 ] && EXTRA+=(--vero-prompt)

# the paper's benchmarks, in full, unless --lite is given
DATA=(MMMU_DEV_VAL MathVista_MINI CharXiv_reasoning_val CharXiv_descriptive_val MMStar PerceptionBench CV-Bench-2D
      CV-Bench-3D BLINK RealWorldQA VStarBench HRBench4K HRBench8K MME-RealWorld-Lite MMT-Bench_VAL HallusionBench)
ARGS=(); LITE=0; HAS_DATA=0
for a in "$@"; do
  case "$a" in
    --lite) LITE=1 ;;
    --data) HAS_DATA=1; ARGS+=("$a") ;;
    *) ARGS+=("$a") ;;
  esac
done
if [ "$LITE" = 0 ]; then
  EXTRA+=(--full)
  [ "$HAS_DATA" = 1 ] || EXTRA+=(--data "${DATA[@]}")
fi
mkdir -p "$COMT_EVAL_DIR/logs"

bash "$E/stop_policy.sh" "$BASE_PORT" "$N"; sleep 5
trap 'bash "$E/stop_policy.sh" "$BASE_PORT" "$N"' EXIT
bash "$E/serve_policy.sh" "$MODEL" "$GPUS" "$BASE_PORT"
"$EVAL_PYTHON" "$E/run_eval.py" --name "$NAME" --ports "$PORTS" --nproc "$NPROC" ${EXTRA[@]+"${EXTRA[@]}"} ${ARGS[@]+"${ARGS[@]}"} \
  2>&1 | tee -a "$COMT_EVAL_DIR/logs/eval_$NAME.log"
