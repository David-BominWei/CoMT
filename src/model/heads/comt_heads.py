"""The CoMT grounding heads and a standalone loader.

`load_heads()` builds every trained head with the training architecture and loads a heads directory with
strict=True. It does not need the SFT training stack.

    from comt_model.heads import load_heads
    heads = load_heads("<heads_dir>", device="cuda")     # heads_config.json + anchor_supervisor.bin or heads.safetensors
    field = heads.gdino_field_decoder.decoder(z16)       # [B, 16, 2560] gdino pad hiddens -> [B, 37*37, 1024] DINOv2 field
    prompt = heads.sam_projector(z4.mean(1))             # [B, 4, 2560] SAM pad hiddens -> [B, 256] SAM3 prompt

Head inventory (hidden = 2560 for Qwen3-VL-4B):
  sam_projector         2560 -> 2560 -> 256   SAM3 prompt embedding; mask BCE + Dice through the frozen SAM3 decoder
  dino_head, gdino_head 2560 -> 1024          global DINOv2 feature (InfoNCE)
  gdepth_head           2560 -> 1024          global Depth Anything feature (InfoNCE)
  dino_field_decoder    pads -> [37x37, 1024] per-object masked DINOv2 field (1 - cos)
  gdino_field_decoder   pads -> [37x37, 1024] full-image DINOv2 field (1 - cos)
  gdepth_level_head     token j -> Depth Anything level j -> 32x32 depth map (L1 + grad + rank)
  object_depth_head     2560 -> 1             scalar object depth (margin ranking)
  pointer_projector     2560 -> 2560 -> 2560  <point> hidden -> mean pad hidden of the target SAM span (cosine)
  sam_empty_null        [2560]                learned null latent for <|sam_empty|> spans (loaded when the checkpoint has it)

"""
import json
import os
import re

import torch
import torch.nn as nn

from .pointer import PointerProjector
from .recon_heads import FieldReconHead, GdepthLevelRecon


class SamBranchHeads(nn.Module):
    def __init__(self, c):
        super().__init__()
        H, D = c["hidden_size"], c["dino_feature_dim"]
        self.object_depth_head = nn.Linear(H, 1)
        self.dino_head = nn.Linear(H, D)
        self.gdino_head = nn.Linear(H, D)
        self.gdepth_head = nn.Linear(H, D)
        g = c["field_grid"]
        self.dino_field_decoder = FieldReconHead(H, D, g, g, d_model=c["decoder_d_model"], n_layers=c["decoder_layers"])
        self.gdino_field_decoder = FieldReconHead(H, D, g, g, d_model=c["decoder_d_model"], n_layers=c["decoder_layers"])
        self.gdepth_level_head = GdepthLevelRecon(H, [1024] * 4, out_hw=32, tokens_per_level=c["gdepth_tokens_per_level"])
        self.sam_projector = nn.Sequential(nn.Linear(H, H), nn.ReLU(inplace=True), nn.Linear(H, 256), nn.Dropout(0.0))


class CoMTHeads(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.sam_branch = SamBranchHeads(c)
        self.pointer_projector = PointerProjector(c["hidden_size"], c["pointer_projector_hidden"])

    def __getattr__(self, name):  # heads.gdino_field_decoder is heads.sam_branch.gdino_field_decoder
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("sam_branch"), name)


def read_config(heads_dir):
    """heads_config.json as a dict. Files written before the release prefix three keys with a version tag
    (`vNN_field_grid`, `vNN_decoder_d_model`, `vNN_decoder_layers`); the tag is dropped here."""
    with open(os.path.join(heads_dir, "heads_config.json")) as f:
        c = json.load(f)
    return {re.sub(r"^v\d+_", "", k): v for k, v in c.items()}


def load_heads(heads_dir, device="cpu", dtype=torch.float32):
    c = read_config(heads_dir)
    m = CoMTHeads(c)
    st = os.path.join(heads_dir, "heads.safetensors")
    if os.path.exists(st):
        from safetensors.torch import load_file
        sd = load_file(st)
    else:
        sd = torch.load(os.path.join(heads_dir, "anchor_supervisor.bin"), map_location="cpu", weights_only=False)
    if "sam_branch.sam_empty_null" in sd:
        m.sam_branch.sam_empty_null = nn.Parameter(torch.zeros(c["hidden_size"]))
    m.load_state_dict(sd, strict=True)
    return m.to(device=device, dtype=dtype).eval()
