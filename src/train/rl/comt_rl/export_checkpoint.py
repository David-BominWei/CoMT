"""Turn a finished training stage into the inputs of the next one (or of the evaluation).

Every stage after the SFT warm-up takes two directories: a vLLM-servable HF policy (`MODEL_PATH`) and a heads
directory (`COMT_HEADS_DIR`, see comt_model.heads.heads_dir). This writes both under <out>/policy and <out>/heads.

Sources
  --sft-checkpoint <dir>   a LlamaFactory checkpoint-N: the model shards carry the 87 `anchor_supervisor.*` tensors
                           as a submodule, which vLLM's Qwen3-VL loader rejects; they are dropped from the shards
                           (shards without them are hard-linked) and the heads come from <dir>/anchor_supervisor.bin
                           (absent for the pure ablation: policy only).
  --rl-step <dir>          a verl checkpoint `.../checkpoints/<EXP>/global_step_N`: the policy is actor/huggingface
                           (saved by `save_contents: [..., hf_model]`), the heads the latest `comt_heads/heads_update*.pt`
                           written at or before that step (falls back to heads_latest.pt).
  --policy <hf dir> --heads <file|dir>   explicit inputs (e.g. an archived step: huggingface/ + heads.pt).
A run without CoMT heads (the pure Vero teacher) exports the policy only: --rl-step on a run that has no comt_heads/,
--policy without --heads, or --no-heads. The teacher step-250 policy is what COMT_OPD_TEACHER points at.

verl writes only the files it owns into actor/huggingface (config, generation config, tokenizer, model.safetensors);
the processor files (preprocessor_config.json, video_preprocessor_config.json, added_tokens.json, ...) are copied from
--template, normally the previous stage's MODEL_PATH, when they are missing.

    python -m comt_rl.export_checkpoint --sft-checkpoint <ckpt-400> --out <dir>
    python -m comt_rl.export_checkpoint --rl-step <.../global_step_100> --template <previous policy> --out <dir>
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import torch

from comt_model.heads.heads_dir import write_heads_dir

# files a servable Qwen3-VL directory needs besides the weights and config.json
PROCESSOR_FILES = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "generation_config.json",
)
# copied from the template when present, never required: added_tokens.json exists only for a vocabulary with added
# tokens, vocab.json / merges.txt / special_tokens_map.json are redundant with tokenizer.json, processor_config.json
# is written by transformers >= 5 saves only
OPTIONAL_FILES = ("added_tokens.json", "special_tokens_map.json", "vocab.json", "merges.txt", "processor_config.json")
# LlamaFactory training-state files that do not belong in a servable copy
SFT_SKIP = {
    "anchor_supervisor.bin", "trainer_state.json", "training_args.bin", "trainer_log.jsonl",
    "all_results.json", "train_results.json", "README.md",
}


def link_or_copy(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def strip_anchor_tensors(src, dst):
    """Copy an SFT checkpoint without the anchor_supervisor.* tensors (strip_anchor.py of the training host)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if f in SFT_SKIP or f.endswith((".safetensors", ".bin", ".pt", ".pth", ".png")) or os.path.isdir(p):
            continue
        link_or_copy(p, os.path.join(dst, f))
    idx_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    dropped = {k for k in weight_map if k.startswith("anchor_supervisor.")}
    new_map = {k: v for k, v in weight_map.items() if k not in dropped}
    for shard in sorted(set(weight_map.values())):
        s, d = os.path.join(src, shard), os.path.join(dst, shard)
        here = [k for k in dropped if weight_map[k] == shard]
        if not here:
            link_or_copy(s, d)
            continue
        tensors = {}
        with safe_open(s, "pt") as f:
            for k in f.keys():
                if k not in here:
                    tensors[k] = f.get_tensor(k)
        save_file(tensors, d, metadata={"format": "pt"})
        print(f"{shard}: dropped {len(here)} anchor tensors, kept {len(tensors)}")
    if os.path.exists(idx_path):
        total = sum(os.path.getsize(os.path.join(dst, s)) for s in set(new_map.values()))
        with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": new_map}, f, indent=2)
    print(f"{dst}: {len(new_map)} tensors kept, {len(dropped)} anchor tensors dropped")


def copy_policy(src, dst, template=None):
    """Link/copy an HF directory and fill in processor files missing from it (from `template`)."""
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if os.path.isdir(p):
            continue
        link_or_copy(p, os.path.join(dst, f))
    return fill_processor_files(dst, template)


def fill_processor_files(dst, template=None):
    """Add the processor/tokenizer files `dst` lacks from `template`; returns the names still missing."""
    missing = [f for f in PROCESSOR_FILES + OPTIONAL_FILES if not os.path.exists(os.path.join(dst, f))]
    if missing and template:
        for f in missing:
            t = os.path.join(template, f)
            if os.path.exists(t):
                link_or_copy(t, os.path.join(dst, f))
    missing = [f for f in PROCESSOR_FILES if not os.path.exists(os.path.join(dst, f))]
    if missing:
        print(f"WARNING {dst}: still missing {missing}" + ("" if template else " (pass --template <previous policy dir>)"))
    return missing


def rl_step_heads(step_dir, updates_per_step=2):
    """The heads file for a verl global_step_N dir.

    The actor writes `comt_heads/heads_latest.pt` after every head update and `heads_update<U>.pt` every 50 updates
    (dp_actor.py); with 2 optimizer updates per step the exact file for step N is heads_update<2N>.pt. Order of
    preference: the exact file; heads_latest.pt when N is the run's latest checkpoint (so nothing newer exists);
    otherwise the newest heads_update file at or before 2N (stale by < 25 steps, reported).
    """
    exp_dir = os.path.dirname(step_dir.rstrip("/"))
    heads_dir = os.path.join(exp_dir, "comt_heads")
    step = int(re.search(r"global_step_(\d+)", step_dir).group(1))
    exact = os.path.join(heads_dir, f"heads_update{step * updates_per_step}.pt")
    if os.path.exists(exact):
        return exact
    latest = os.path.join(heads_dir, "heads_latest.pt")
    marker = os.path.join(exp_dir, "latest_checkpointed_iteration.txt")
    if os.path.exists(latest) and os.path.exists(marker) and int(open(marker).read().strip() or 0) == step:
        return latest
    candidates = []
    for c in glob.glob(os.path.join(heads_dir, "heads_update*.pt")):
        u = int(re.search(r"heads_update(\d+)", c).group(1))
        if u <= step * updates_per_step:
            candidates.append((u, c))
    if candidates:
        u, c = max(candidates)
        print(f"NOTE: heads for step {step} taken from {os.path.basename(c)} (head update {u}, {step - u // updates_per_step} steps earlier)")
        return c
    if os.path.exists(latest):
        print(f"NOTE: heads for step {step} taken from heads_latest.pt (the run went past this step)")
        return latest
    raise FileNotFoundError(f"{heads_dir}: no heads_update*.pt / heads_latest.pt (COMT_AUX_SAVE_DIR of the run)")


def hidden_size_of(policy_dir):
    with open(os.path.join(policy_dir, "config.json")) as f:
        cfg = json.load(f)
    return int(cfg.get("hidden_size") or cfg.get("text_config", {}).get("hidden_size"))


def check_policy(policy_dir, expect_tokens=True):
    """The policy must load with transformers' processor; a CoMT policy must also carry the 27 added tokens."""
    from comt_model import ADDED_TOKENS
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(policy_dir)
    vocab = proc.tokenizer.get_vocab()
    missing = [t for t in ADDED_TOKENS if t not in vocab]
    if missing and expect_tokens:
        raise RuntimeError(f"{policy_dir}: tokenizer lacks the added tokens {missing}")
    tokens = f"{len(ADDED_TOKENS)} added tokens present" if not missing else "no CoMT tokens (plain Qwen vocabulary)"
    print(f"{policy_dir}: processor loads, {tokens}, {len(vocab)} vocab entries")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sft-checkpoint", help="LlamaFactory checkpoint-N directory")
    src.add_argument("--rl-step", help="verl .../checkpoints/<EXP>/global_step_N directory")
    src.add_argument("--policy", help="HF policy directory (with --heads)")
    ap.add_argument("--heads", help="heads file or directory (with --policy)")
    ap.add_argument("--template", help="HF directory whose processor/tokenizer files fill gaps in the exported policy")
    ap.add_argument("--out", required=True, help="output root: <out>/policy and <out>/heads are written")
    ap.add_argument("--note", default=None, help="provenance note stored in heads_config.json")
    ap.add_argument("--no-heads", action="store_true", help="export the policy only (a run without CoMT heads)")
    ap.add_argument("--updates-per-step", type=int, default=2, help="optimizer updates per RL step (batch 32 / mini-batch 16)")
    ap.add_argument("--no-check", action="store_true", help="skip loading the processor of the exported policy")
    a = ap.parse_args(argv)
    policy_out, heads_out = os.path.join(a.out, "policy"), os.path.join(a.out, "heads")
    heads_src = None
    if a.sft_checkpoint:
        strip_anchor_tensors(a.sft_checkpoint, policy_out)
        fill_processor_files(policy_out, a.template)
        heads_src = os.path.join(a.sft_checkpoint, "anchor_supervisor.bin")
        note = a.note or f"SFT heads of {os.path.abspath(a.sft_checkpoint)}"
        if a.no_heads or not os.path.exists(heads_src):   # the pure ablation trains no heads
            print(f"{a.sft_checkpoint}: no anchor_supervisor.bin (a run without CoMT heads); exporting the policy only")
            heads_src = None
    elif a.rl_step:
        hf = os.path.join(a.rl_step, "actor", "huggingface")
        if not os.path.exists(os.path.join(hf, "model.safetensors")):
            sys.exit(f"{hf}: no model.safetensors; the run must save with checkpoint.save_contents including hf_model")
        copy_policy(hf, policy_out, a.template)
        has_heads = os.path.isdir(os.path.join(os.path.dirname(a.rl_step.rstrip("/")), "comt_heads"))
        if has_heads and not a.no_heads:
            heads_src = rl_step_heads(a.rl_step, a.updates_per_step)
            note = a.note or f"RL heads {os.path.basename(heads_src)} of {os.path.abspath(a.rl_step)}"
        else:
            print(f"{a.rl_step}: no comt_heads/ (a run without CoMT heads); exporting the policy only")
    else:
        copy_policy(a.policy, policy_out, a.template)
        if a.heads and not a.no_heads:
            heads_src, note = a.heads, a.note or f"heads from {os.path.abspath(a.heads)}"
    if heads_src:
        write_heads_dir(heads_src, heads_out, hidden_size=hidden_size_of(policy_out), note=note)
    if not a.no_check:
        check_policy(policy_out, expect_tokens=heads_src is not None)
    print(f"MODEL_PATH={policy_out}" + (f"\nCOMT_HEADS_DIR={heads_out}" if heads_src else ""))


if __name__ == "__main__":
    main()
