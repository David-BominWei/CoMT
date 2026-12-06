"""Write a heads directory that `load_heads()` accepts.

A heads directory holds two files:
  heads_config.json       architecture constants (hidden size, DINO dim, field grid, decoder size, pads per span)
  anchor_supervisor.bin   plain state dict of the 87 head tensors (42.8M parameters for Qwen3-VL-4B)

Sources the heads can come from:
  * the `anchor_supervisor.bin` saved next to a LlamaFactory SFT checkpoint (the SFT stage);
  * a `heads.pt` / `comt_heads.pt` / `heads_update<N>.pt` written by the RL actor
    ({"heads": state_dict, "updates": N}, see comt_rl.actor_mixin);
  * an existing heads directory (re-exported with a new note).

The state dict is re-serialized with cloned contiguous tensors: an SFT `anchor_supervisor.bin` can otherwise carry the
whole ZeRO flat buffer (GBs) behind 87 small views.

    python -m comt_model.heads.heads_dir <source> <out_dir> [--hidden-size 2560] [--note "..."]
"""
import argparse
import json
import os
from collections import OrderedDict

import torch

from ..tokens import N_GDEPTH_PADS, N_GDINO_PADS, N_SAM_PADS

DEFAULT_HIDDEN_SIZE = 2560  # Qwen3-VL-4B


def default_config(hidden_size=DEFAULT_HIDDEN_SIZE):
    """The head architecture of the released checkpoints (the field decoder is pad-count agnostic)."""
    return {
        "hidden_size": int(hidden_size),
        "dino_feature_dim": 1024,
        "field_grid": 37,
        "decoder_d_model": 256,
        "decoder_layers": 2,
        "gdepth_tokens_per_level": 1,
        "pointer_projector_hidden": 0,
        "tokens_per_span": {"sam": N_SAM_PADS, "gdino": N_GDINO_PADS, "gdepth": N_GDEPTH_PADS},
        "teachers": {
            "sam": "SAM3 (frozen, external mask decoder)",
            "dino": "DINOv2-L/14 with registers, patch field 37x37x1024",
            "gdepth": "Depth-Anything-V2-L (4 intermediate levels)",
        },
    }


def load_state_dict(source):
    """State dict from a heads file or directory; returns (state_dict, info) where info has the RL update count if any."""
    if os.path.isdir(source):
        for name in ("heads.safetensors", "anchor_supervisor.bin"):
            path = os.path.join(source, name)
            if os.path.exists(path):
                source = path
                break
        else:
            raise FileNotFoundError(f"{source}: no heads.safetensors / anchor_supervisor.bin")
    if source.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(source), {}
    obj = torch.load(source, map_location="cpu", weights_only=False)
    info = {}
    if isinstance(obj, dict) and "heads" in obj and isinstance(obj["heads"], dict):
        info["rl_head_updates"] = int(obj.get("updates", -1))
        obj = obj["heads"]
    if not isinstance(obj, dict) or not all(torch.is_tensor(v) for v in obj.values()):
        raise ValueError(f"{source}: not a state dict")
    return obj, info


def write_heads_dir(source, out_dir, hidden_size=None, note=None, verify=True):
    """Write <out_dir>/heads_config.json + anchor_supervisor.bin from `source`; returns the config written."""
    sd, info = load_state_dict(source)
    src_cfg = None
    if os.path.isdir(source) and os.path.exists(os.path.join(source, "heads_config.json")):
        from .comt_heads import read_config

        src_cfg = read_config(source)
    cfg = dict(src_cfg) if src_cfg else default_config(hidden_size or DEFAULT_HIDDEN_SIZE)
    if hidden_size and cfg["hidden_size"] != int(hidden_size):
        raise ValueError(f"hidden_size {hidden_size} requested but the source config says {cfg['hidden_size']}")
    cfg["source"] = os.path.abspath(source)
    cfg.update(info)
    if note:
        cfg["note"] = note
    os.makedirs(out_dir, exist_ok=True)
    compact = OrderedDict((k, v.detach().clone().contiguous()) for k, v in sd.items())
    tmp = os.path.join(out_dir, "anchor_supervisor.bin.tmp")
    torch.save(compact, tmp)
    os.replace(tmp, os.path.join(out_dir, "anchor_supervisor.bin"))
    with open(os.path.join(out_dir, "heads_config.json.tmp"), "w") as f:
        json.dump(cfg, f, indent=1)
    os.replace(os.path.join(out_dir, "heads_config.json.tmp"), os.path.join(out_dir, "heads_config.json"))
    if verify:
        from .comt_heads import load_heads

        heads = load_heads(out_dir)
        n = sum(p.numel() for p in heads.parameters())
        print(f"{out_dir}: {len(compact)} tensors, {n / 1e6:.2f}M parameters, strict load OK")
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="anchor_supervisor.bin, heads*.pt, heads.safetensors, or a directory holding one")
    ap.add_argument("out_dir")
    ap.add_argument("--hidden-size", type=int, default=None, help=f"policy hidden size (default {DEFAULT_HIDDEN_SIZE})")
    ap.add_argument("--note", default=None, help="free-text provenance stored in heads_config.json")
    a = ap.parse_args()
    write_heads_dir(a.source, a.out_dir, hidden_size=a.hidden_size, note=a.note)


if __name__ == "__main__":
    main()
