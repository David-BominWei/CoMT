# Evaluation

Evaluation uses [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) (vendored in `src/eval/VLMEvalKit`) against
local vLLM servers, one per GPU, with the VLMEvalKit client in the same environment. Benchmark data is downloaded by VLMEvalKit into `$LMUData` (default `$COMT_EVAL_DIR/LMUData`).

## Evaluate a CoMT model

`scripts/eval_comt.sh` runs the paper's protocol with the environment of [Install](Install.md) active. The judge needs
`OPENAI_API_KEY`.

```bash
NAME=comt MODEL=out/final/policy GPUS=0,1,2,3 COMT_EVAL_DIR=eval_out \
  bash scripts/eval_comt.sh
EVAL_OUT_ROOT=eval_out/outputs_full python src/eval/collect.py    # the scoreboard
```

The servers are stopped when the script exits.

## Evaluate another model

`scripts/eval.sh` serves any vLLM-compatible model without the CoMT span guard. Use it for the base model, the
text-only RL teacher and the ablation without visual tokens. It runs the same benchmarks as `scripts/eval_comt.sh`.
`--data` picks a subset, and `VERO_PROMPT=1` uses the same system prompt as CoMT.

```bash
NAME=qwen3vl4b MODEL=weights/Qwen3-VL-4B-Instruct GPUS=0,1,2,3 \
  COMT_EVAL_DIR=eval_out bash scripts/eval.sh
```

## Protocol

| | setting |
|---|---|
| benchmarks | MMMU (val), MathVista (mini), CharXiv (reasoning, descriptive), MMStar, PerceptionBench, CV-Bench 2D / 3D, BLINK, RealWorldQA, V*, HRBench 4K / 8K, MME-RealWorld (Lite), MMT-Bench (val), HallusionBench |
| answer | the text after `</think>`, inside `<answer>`; a response with an unclosed `<think>` counts as no answer |
| judge | gpt-4o-mini |

PerceptionBench is scored with its official protocol, as implemented in VLMEvalKit (`vlmeval/dataset/perceptionbench.py`).
CharXiv items whose judge call failed (a timeout or an unreadable reply) can be judged again with
`src/eval/rescore_charxiv.py`; items the judge already scored are kept.

More detail on the scripts: [src/eval/README.md](../src/eval/README.md).
