#!/bin/bash
# Serve a policy for eval: one vLLM server per GPU on ports BASE_PORT..BASE_PORT+N-1 (served model name "policy").
#   bash src/eval/serve_policy.sh <model_dir> [gpus=0,1,2,3,4,5,6,7] [base_port=8100]
# Run it in the RL environment (vLLM 0.17, transformers 5.20, comt_rl installed for the span guard).
#
# REASONING_PARSER (default qwen3) moves the <think> block out of `content`, so VLMEvalKit scores only the answer.
# REASONING_PARSER="" disables it (CoMT and Instruct models: the eval client then strips everything up to the
# last </think> itself, and an unclosed <think> counts as no answer).
# EXTRA_SERVE_ARGS: e.g. "--logits-processors comt_rl.guard_v94:CoMTSpanGuardV94" (the span guard, as in RL rollouts).
# Images are served at native resolution.
set -e
MODEL=${1:?model dir}; GPUS=${2:-0,1,2,3,4,5,6,7}; BASE_PORT=${3:-8100}
REASONING_PARSER=${REASONING_PARSER-qwen3}; RP=""; [ -n "$REASONING_PARSER" ] && RP="--reasoning-parser $REASONING_PARSER"
export COMT_MAX_SPANS=${COMT_MAX_SPANS:-20}

# A GPU that runs the RL grounding service (comt_rl.ground_server) must not also host a vLLM engine: the service
# would run out of memory on every reward call. Refuse such GPUs.
for g in ${GPUS//,/ }; do
  u=$(nvidia-smi --query-gpu=gpu_uuid --format=csv,noheader -i $g 2>/dev/null)
  for p in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "$u" | cut -d, -f1); do
    if ps -o cmd= -p $p 2>/dev/null | grep -q 'comt_rl.ground_server'; then echo "serve_policy: GPU $g hosts the grounding service (pid $p); use other GPUs"; exit 3; fi
  done
done
LOGDIR=${COMT_EVAL_DIR:-eval_outputs}/logs/serve; mkdir -p $LOGDIR
i=0
for g in ${GPUS//,/ }; do
  port=$((BASE_PORT + i))
  CUDA_VISIBLE_DEVICES=$g nohup vllm serve "$MODEL" --port $port --served-model-name policy \
    --dtype ${SERVE_DTYPE:-bfloat16} --max-model-len 32768 --gpu-memory-utilization 0.9 --limit-mm-per-prompt '{"image": 8}' \
    $RP ${EXTRA_SERVE_ARGS:-} \
    > $LOGDIR/policy_$port.log 2>&1 &
  i=$((i + 1))
done
for p in $(seq $BASE_PORT $((BASE_PORT + i - 1))); do
  for t in $(seq 1 90); do curl -fs localhost:$p/v1/models >/dev/null 2>&1 && break; sleep 10; done
  curl -fs localhost:$p/v1/models >/dev/null && echo "port $p ready" || { echo "port $p FAILED (see $LOGDIR/policy_$p.log)"; exit 1; }
done
