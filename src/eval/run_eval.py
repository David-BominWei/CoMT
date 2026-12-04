"""Run VLMEvalKit on the benchmarks (lite subsets, or --full) against local vLLM policy servers.

  python src/eval/run_eval.py --name base_native --ports 8100-8107 --data MMMU_DEV_VAL BLINK ... [--vero-prompt] [--full]

Paths: VLMEvalKit is the vendored copy next to this file (COMT_VLMEVALKIT overrides it). Outputs, the generated
VLMEvalKit configs and the benchmark data (LMUData) live under COMT_EVAL_DIR (default ./eval_outputs); an LMUData
already set in the environment is kept. The judge key is OPENAI_API_KEY (or a .env file in the VLMEvalKit dir).

- Datasets: VLMEvalKit's own classes/prompts/scoring; dataset.data is filtered to lite_indices/{name}.json.
- Model: OpenAI-compatible calls to local `vllm serve --reasoning-parser qwen3` servers (one per GPU, requests
  spread over all ports). The server strips the <think> block; we also strip <answer> tags so VLMEvalKit's
  answer matching sees only the final answer. A response truncated inside <think> is returned as "" and
  scored as wrong (instead of being retried).
- Judge: gpt-4o-mini for every benchmark (VLMEvalKit's default for MCQ/extraction). The key is OPENAI_API_KEY.
"""

import argparse
import itertools
import json
import os
import random
import re
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VLMEVAL = os.environ.get("COMT_VLMEVALKIT", os.path.join(HERE, "VLMEvalKit"))
EVAL_ROOT = os.path.abspath(os.environ.get("COMT_EVAL_DIR", "eval_outputs"))
LITE_DIR = os.path.join(HERE, "lite_indices")
# Vero's system prompt, the same file the RL stage uses
VERO_SYSTEM_PROMPT = os.path.join(HERE, "..", "train", "rl", "prompts", "system_prompt_chatting.txt")
ALL_DATASETS = ["MMMU_DEV_VAL", "MathVista_MINI", "CharXiv_reasoning_val", "CharXiv_descriptive_val",
                "PerceptionBench", "CV-Bench-2D", "CV-Bench-3D", "BLINK", "MMVP", "RealWorldQA",
                "VStarBench", "HRBench4K", "MME-RealWorld"]
JUDGE = {}  # per-benchmark judge overrides; every benchmark uses gpt-4o-mini


def parse_ports(spec):
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(p) for p in spec.split(",")]


def install_lite_filter(datasets):
    """Filter dataset.data to the lite indices right after construction.

    run.py builds config datasets via cls(**params), bypassing build_dataset, so we wrap __init__ of every
    class that serves one of our datasets (filtering is idempotent, so parent+child wrapping is harmless).
    """
    import functools

    import vlmeval.dataset as vd

    lite = {d: set(json.load(open(f"{LITE_DIR}/{d}.json"))["indices"]) for d in datasets}
    for cls in {c for d in datasets for c in vd.DATASET_CLASSES if d in c.supported_datasets()}:
        orig_init = cls.__init__

        @functools.wraps(orig_init)
        def init(self, *a, _orig=orig_init, **kw):
            _orig(self, *a, **kw)
            name = getattr(self, "dataset_name", None)
            if name in lite and hasattr(self, "data"):
                self.data = self.data[self.data["index"].isin(lite[name])].reset_index(drop=True)
                print(f"[lite] {name}: {len(self.data)} rows", flush=True)

        cls.__init__ = init


TRACE = {}   # --name -> outputs_lite/<name>/traces.jsonl (set in main)


def install_model_class():
    import requests
    import vlmeval.api
    from vlmeval.api.gpt import OpenAIWrapper

    class LocalVLLM(OpenAIWrapper):
        """OpenAI wrapper over several local vLLM servers; returns the final answer only."""

        _rr = itertools.count()          # round-robin cursor (itertools.count is atomic under the GIL)

        def __init__(self, ports, sampling=None, **kwargs):
            self.bases = [f"http://127.0.0.1:{p}/v1/chat/completions" for p in ports]
            self.sampling = sampling or {}
            super().__init__(api_base=self.bases[0], key="EMPTY", img_detail="high", **kwargs)

        def _next_base(self):
            """Round-robin, NOT random.choice.

            random.choice is fine for short requests but catastrophic for long ones: on BLINK
            (multi-image, ~2300 output tokens) it piled 83 running + 47 waiting onto one server
            while 3 others sat at 0 reqs. The overloaded servers admit more sequences than their
            KV cache can hold to completion, thrash, and nothing finishes -- 0/1901 in 55 min.
            Round-robin keeps every server at the same depth. Server choice cannot affect a
            prediction: all 8 serve identical weights with identical sampling params.
            """
            return self.bases[next(self._rr) % len(self.bases)]

        def generate_inner(self, inputs, **kwargs):
            payload = dict(model=self.model, messages=self.prepare_inputs(inputs),
                           max_tokens=self.max_tokens, temperature=self.temperature, **self.sampling)
            resp = requests.post(self._next_base(), json=payload, timeout=self.timeout)
            if resp.status_code != 200:
                return resp.status_code, self.fail_msg, resp
            msg = json.loads(resp.text)["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if TRACE.get("path"):   # keep the full response (reasoning incl. CoMT spans) next to the scored answer
                q = next((x.get("value", "") for x in inputs if isinstance(x, dict) and x.get("type") == "text"), "")
                rec = json.dumps({"q": str(q)[:300], "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                                  "content": content}, ensure_ascii=False)
                with TRACE["lock"]:
                    with open(TRACE["path"], "a") as f:
                        f.write(rec + "\n")
            if "</think>" in content:  # server without reasoning parser: drop the thinking part ourselves
                content = content.rsplit("</think>", 1)[1].strip()
            elif "<think>" in content:  # thinking never closed = truncated; same as the qwen3 parser -> no answer
                content = ""
            m = re.search(r"<answer>(.*?)(?:</answer>|$)", content, re.DOTALL)
            return 0, (m.group(1).strip() if m else content), resp

    vlmeval.api.LocalVLLM = LocalVLLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="model label, e.g. base_native / vero_step200")
    ap.add_argument("--served-model", default="policy", help="--served-model-name of the vLLM servers")
    ap.add_argument("--ports", default="8100-8107")
    ap.add_argument("--data", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--vero-prompt", action="store_true", help="prepend Vero's <think>/<answer> system prompt")
    ap.add_argument("--max-tokens", type=int, default=16384)
    # decoding overrides for literature rows run with their OFFICIAL settings (defaults = our Qwen3-VL protocol)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--nproc", type=int, default=64, help="concurrent requests")
    ap.add_argument("--work-dir", default=None, help="default: outputs_lite (outputs_full with --full)")
    ap.add_argument("--dry-run", action="store_true", help="write the VLMEvalKit configs and print the run.py "
                    "command lines, without evaluating")
    ap.add_argument("--full", action="store_true", help="evaluate the entire datasets (no lite filtering); "
                    "MME-RealWorld is replaced by its official Lite split (1,919 items) unless listed explicitly")
    args = ap.parse_args()
    if args.work_dir is None:
        args.work_dir = f"{EVAL_ROOT}/outputs_full" if args.full else f"{EVAL_ROOT}/outputs_lite"
    args.work_dir = os.path.abspath(args.work_dir)
    if args.full and args.data == ALL_DATASETS:
        args.data = [d if d != "MME-RealWorld" else "MME-RealWorld-Lite" for d in ALL_DATASETS]
    import threading
    os.makedirs(os.path.join(args.work_dir, args.name), exist_ok=True)
    TRACE.update(path=os.path.join(args.work_dir, args.name, "traces.jsonl"), lock=threading.Lock())

    os.environ.setdefault("LMUData", f"{EVAL_ROOT}/LMUData")
    sys.path.insert(0, VLMEVAL)
    os.chdir(VLMEVAL)  # run.py loads .env (judge key) relative to the repo
    if not args.full:
        install_lite_filter(args.data)
    install_model_class()

    model_cfg = {
        "class": "LocalVLLM", "model": args.served_model, "ports": parse_ports(args.ports),
        "temperature": args.temperature, "max_tokens": args.max_tokens, "timeout": 3600, "retry": 3,
        "sampling": {"top_p": args.top_p, "top_k": args.top_k},  # default: Qwen3-VL Thinking recommended sampling
    }
    if args.repetition_penalty is not None:
        model_cfg["sampling"]["repetition_penalty"] = args.repetition_penalty
    if args.vero_prompt:
        model_cfg["system_prompt"] = open(VERO_SYSTEM_PROMPT).read()

    groups = {}
    for d in args.data:
        groups.setdefault(JUDGE.get(d, "gpt-4o-mini"), []).append(d)
    for judge, datasets in groups.items():
        cfg = {"model": {args.name: model_cfg}, "data": {d: {"class": _dataset_class(d), "dataset": d} for d in datasets}}
        cfg_path = os.path.join(args.work_dir, "configs", f"{args.name}__{judge}.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        json.dump(cfg, open(cfg_path, "w"), indent=1)
        sys.argv = [f"{VLMEVAL}/run.py", "--config", cfg_path, "--work-dir", args.work_dir, "--judge", judge,
                    "--api-nproc", str(args.nproc), "--reuse"]
        print(f"[run] {args.name} judge={judge} datasets={datasets}", flush=True)
        if args.dry_run:
            print("[dry-run]", cfg_path, " ".join(sys.argv), flush=True)
            continue
        runpy.run_path(f"{VLMEVAL}/run.py", run_name="__main__")


def _dataset_class(name):
    import vlmeval.dataset as vd
    for cls in vd.DATASET_CLASSES:
        if name in cls.supported_datasets():
            return cls.__name__
    raise ValueError(f"no dataset class for {name}")


if __name__ == "__main__":
    main()
