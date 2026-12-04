#!/bin/bash
# Evaluate a CoMT policy with the paper's protocol: 16 benchmarks, full datasets (MME-RealWorld: its official
# Lite split), native resolution, the span guard at inference, Vero's system prompt, Qwen3-VL sampling
# (temperature 1.0, top-p 0.95, top-k 20), 16k new tokens; judge gpt-4o-mini.
#
#   NAME=<label> MODEL=<policy HF dir> GPUS=0,1 [EVAL_PYTHON=<python of a separate eval env>] COMT_EVAL_DIR=<out> \
#     bash scripts/eval_comt.sh [run_eval.py options, e.g. --data MMStar to run one set]
#
# Run it with the environment of scripts/setup_env.sh comt active (vllm, comt_rl for the span guard, vlmeval). With the
# paper's separate environments: RL env active, EVAL_PYTHON = the eval env's python. The heads are not used.
# MODEL is a servable policy dir (scripts/export_checkpoint.sh). The judge key is OPENAI_API_KEY.
# Scores: EVAL_OUT_ROOT=$COMT_EVAL_DIR/outputs_full $EVAL_PYTHON src/eval/collect.py
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
E=$ROOT/src/eval
: "${NAME:?set NAME (a label for the outputs)}" "${MODEL:?set MODEL to the policy HF dir}" "${GPUS:?set GPUS}"
EVAL_PYTHON=${EVAL_PYTHON:-$(command -v python)}   # the VLMEvalKit client; the active environment unless a separate eval env is given
export COMT_EVAL_DIR=${COMT_EVAL_DIR:-$PWD/eval_outputs}
BASE_PORT=${BASE_PORT:-8190}; NPROC=${NPROC:-48}
N=$(echo "${GPUS//,/ }" | wc -w); PORTS=$BASE_PORT-$((BASE_PORT + N - 1))
DATA=(MMMU_DEV_VAL MathVista_MINI CharXiv_reasoning_val CharXiv_descriptive_val MMStar PerceptionBench CV-Bench-2D
      CV-Bench-3D BLINK RealWorldQA VStarBench HRBench4K HRBench8K MME-RealWorld-Lite MMT-Bench_VAL HallusionBench)

# server: native resolution, span guard, no reasoning parser (the client strips the <think> block)
export EXTRA_SERVE_ARGS="--logits-processors comt_rl.guard_v94:CoMTSpanGuardV94 --max-model-len 40960 --max-num-seqs 24 --max-num-batched-tokens 8192"
export COMT_SAM_EMPTY_MODE=choice COMT_MAX_SPANS=32 COMT_N_GDINO_PADS=16 REASONING_PARSER="" NUMPY_MADVISE_HUGEPAGE=0
mkdir -p "$COMT_EVAL_DIR/logs"

bash "$E/stop_policy.sh" "$BASE_PORT" "$N"; sleep 5
trap 'bash "$E/stop_policy.sh" "$BASE_PORT" "$N"' EXIT
bash "$E/serve_policy.sh" "$MODEL" "$GPUS" "$BASE_PORT"
# client: the full sets with Vero's prompt (a later --data replaces this list)
"$EVAL_PYTHON" "$E/run_eval.py" --name "$NAME" --ports "$PORTS" --nproc "$NPROC" --vero-prompt --full --data "${DATA[@]}" "$@" \
  2>&1 | tee -a "$COMT_EVAL_DIR/logs/eval_$NAME.log"
