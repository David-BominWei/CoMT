"""Turn a finished training stage into the inputs of the next one (or of the evaluation).

Every stage after the SFT warm-up takes two directories: a vLLM-servable HF policy (`MODEL_PATH`) and a heads
directory (`COMT_HEADS_DIR`, see comt_model.heads.heads_dir). This writes both under <out>/policy and <out>/heads.

Sources
  --sft-checkpoint <dir>   a LlamaFactory checkpoint-N: the model shards carry the 87 `anchor_supervisor.*` tensors
                           as a submodule, which vLLM's Qwen3-VL loader rejects; they are dropped from the shards
                           (shards without them are hard-linked) and the heads come from <dir>/anchor_supervisor.bin
                           (absent for the pure ablation: policy only).
  --rl-step <dir>          a verl checkpoint `.../checkpoints/<EXP>/global_step_N`: the policy is actor/huggingface
                           (saved by `save_contents: [..., hf_model]`), the heads actor/comt_heads.pt of the same
                           step (checked against N).
  --policy <hf dir> --heads <file|dir>   explicit inputs (e.g. an archived step: huggingface/ + heads.pt).
A run without CoMT heads (the pure Vero teacher) exports the policy only: --rl-step on a run that saved no heads,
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


def _fresh(path):
    """Remove `path` before writing it: outputs may be hard links into the source checkpoint, and writing through
    one would change the source."""
    if os.path.lexists(path):
        os.remove(path)
    return path


def weight_shards(d):
    """The safetensors shards of an HF directory: from model.safetensors.index.json, or the single model.safetensors.
    Raises if a shard the index names is missing."""
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        missing = [x for x in shards if not os.path.exists(os.path.join(d, x))]
        if missing:
            raise FileNotFoundError(f"{d}: shards named in the index are missing: {missing}")
        return shards
    if os.path.exists(os.path.join(d, "model.safetensors")):
        return ["model.safetensors"]
    raise FileNotFoundError(f"{d}: neither model.safetensors nor model.safetensors.index.json")


def strip_anchor_tensors(src, dst):
    """Copy an SFT checkpoint without the anchor_supervisor.* tensors. The source is never written: shards without
    anchor tensors are linked, the others and the index are written as new files."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if (f in SFT_SKIP or f == "model.safetensors.index.json" or os.path.isdir(p)
                or f.endswith((".safetensors", ".bin", ".pt", ".pth", ".png"))):
            continue
        link_or_copy(p, os.path.join(dst, f))
    # which tensor lives in which shard, read from the shards themselves (the index may have been rewritten before)
    shards = sorted(set(weight_shards(src)) | {f for f in os.listdir(src) if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f)})
    weight_map = {}
    for shard in shards:
        with safe_open(os.path.join(src, shard), "pt") as f:
            weight_map.update({k: shard for k in f.keys()})
    dropped = {k for k in weight_map if k.startswith("anchor_supervisor.")}
    new_map = {k: v for k, v in weight_map.items() if k not in dropped}
    for shard in shards:
        s, d = os.path.join(src, shard), os.path.join(dst, shard)
        here = [k for k in dropped if weight_map[k] == shard]
        if not here:
            link_or_copy(s, d)
            continue
        if not any(v == shard for v in new_map.values()):   # a shard of anchor tensors only
            if os.path.lexists(d):
                os.remove(d)
            continue
        tensors = {}
        with safe_open(s, "pt") as f:
            for k in f.keys():
                if k not in here:
                    tensors[k] = f.get_tensor(k)
        save_file(tensors, _fresh(d), metadata={"format": "pt"})
        print(f"{shard}: dropped {len(here)} anchor tensors, kept {len(tensors)}")
    out_shards = sorted(set(new_map.values()))
    idx_out = os.path.join(dst, "model.safetensors.index.json")
    if out_shards != ["model.safetensors"]:
        total = sum(os.path.getsize(os.path.join(dst, x)) for x in out_shards)
        with open(_fresh(idx_out), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": new_map}, f, indent=2)
    elif os.path.lexists(idx_out):
        os.remove(idx_out)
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
    """The heads file of a verl global_step_N dir: actor/comt_heads.pt, saved together with the policy of that step.

    The file records the step it was saved at, which must be N. Runs without that file (an older layout) are accepted
    only with the exact per-update file comt_heads/heads_update<N * updates_per_step>.pt; nothing older or newer is used.
    """
    import torch
    step = int(re.search(r"global_step_(\d+)", step_dir).group(1))
    path = os.path.join(step_dir, "actor", "comt_heads.pt")
    if os.path.exists(path):
        saved = int(torch.load(path, map_location="cpu", weights_only=False).get("global_step", -1))
        if saved != step:
            raise RuntimeError(f"{path} was saved at step {saved}, not {step}")
        return path
    exact = os.path.join(os.path.dirname(step_dir.rstrip("/")), "comt_heads", f"heads_update{step * updates_per_step}.pt")
    if os.path.exists(exact):
        return exact
    raise FileNotFoundError(f"{step_dir}: no actor/comt_heads.pt (nor {exact}); no heads saved at this step")


def has_rl_heads(step_dir):
    return (os.path.exists(os.path.join(step_dir, "actor", "comt_heads.pt"))
            or os.path.isdir(os.path.join(os.path.dirname(step_dir.rstrip("/")), "comt_heads")))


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
        try:
            weight_shards(hf)   # a single model.safetensors or an index whose shards are all present
        except FileNotFoundError as exc:
            sys.exit(f"{exc}; the run must save with checkpoint.save_contents including hf_model")
        copy_policy(hf, policy_out, a.template)
        if has_rl_heads(a.rl_step) and not a.no_heads:
            heads_src = rl_step_heads(a.rl_step, a.updates_per_step)
            note = a.note or f"RL heads {os.path.basename(heads_src)} of {os.path.abspath(a.rl_step)}"
        else:
            print(f"{a.rl_step}: no CoMT heads (a run without them); exporting the policy only")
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
