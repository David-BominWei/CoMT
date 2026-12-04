# eval

Evaluation with VLMEvalKit against local vLLM servers. The launchers are `scripts/eval_comt.sh` (a CoMT policy,
the paper's protocol) and `scripts/eval.sh` (any other model).

```
src/eval/
├── VLMEvalKit/        VLMEvalKit, vendored (see VENDORED.md)
├── run_eval.py        the client: registers a LocalVLLM model class, writes the VLMEvalKit configs, runs run.py
├── serve_policy.sh    one vLLM server per GPU (RL environment; optional span guard)
├── stop_policy.sh
├── collect.py         scoreboard from VLMEvalKit's result files
├── rescore_charxiv.py re-judges CharXiv with tolerant parsing of the judge's JSON (collect.py prefers its output)
├── make_lite.py       builds lite_indices/ (about 300 items per benchmark)
└── lite_indices/      the lite subsets of the 13 benchmarks used during training
```

Two environments: the servers run in the RL environment (vLLM, `comt_rl` for the guard), the client in the eval
environment (`scripts/setup_env.sh eval`, which installs `requirements/eval.lock` and `src/eval/VLMEvalKit`). Data is downloaded by VLMEvalKit
into `$LMUData` (default `$COMT_EVAL_DIR/LMUData`). The judge key is `OPENAI_API_KEY`.

## The paper's protocol (`scripts/eval_comt.sh`)

| | setting |
|---|---|
| benchmarks | MMMU (val), MathVista (mini), CharXiv (reasoning, descriptive), MMStar, PerceptionBench, CV-Bench 2D / 3D, BLINK, RealWorldQA, V*, HRBench 4K / 8K, MME-RealWorld (official Lite split), MMT-Bench (val), HallusionBench, and MMVP |
| server | native resolution, span guard `comt_rl.guard_v94:CoMTSpanGuardV94` (up to 32 spans, `<\|sam_empty\|>` as a choice), max model length 40960, no reasoning parser |
| client | Vero's system prompt, temperature 1.0, top-p 0.95, top-k 20, 16384 new tokens; the answer is the text after `</think>`, inside `<answer>`; an unclosed `<think>` scores as no answer |
| judge | gpt-4o-mini |


## Provenance

`run_eval.py`, `collect.py`, `make_lite.py`, `rescore_charxiv.py`, `serve_policy.sh`, `stop_policy.sh` and
`lite_indices/` are the scripts that produced the paper's numbers. Only their paths were made relative (VLMEvalKit next
to these files, outputs under `COMT_EVAL_DIR`), and `run_eval.py` gained `--dry-run`. `collect.py` in full mode lists
the four extra sets of the paper table and reads MMMU's validation split.
