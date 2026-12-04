"""Frozen CoMT teachers, reproducing the v80 training targets exactly (the precompute scripts of the SFT caches):

  dino_field(img)        -> [37,37,1024] fp16   DINOv2-reg-L, 518 bicubic, ImageNet norm, last 1369 patch tokens
                                                 (precompute_dino_field.py / precompute_object_dinos.py:53-64)
  depth_levels(img)      -> [4,37,37,1024] fp16 DepthAnything-V2-L intermediate layers [4,11,17,23], per-patch L2
                                                 (precompute_gdepth_field.py:34-48)
  depth_map32(img)       -> [32,32] f32         DA-V2-L infer_image(518), per-image min-max (larger = nearer), bilinear
                                                 (precompute_gdepth_maps.py:47-56)
  sam_masks(img, texts)  -> list of [256,256] uint8 or None per text: SAM3 text prompt on the 256x256-resized image,
                            best-scoring non-empty mask (comt_precompute_sam3_masks.py:556-612, one mask per object)
  object_depths(masks, depth) -> rank-normalized median depth per mask, 1 = nearest (precompute_object_depths.py)
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Directory with the frozen expert weights (scripts/download_weights.sh):
#   sam3/sam3.pt, dinov2-with-registers-large/ (HF snapshot), Depth-Anything-V2-Large/depth_anything_v2_vitl.pth
# depth_anything_v2 and sam3 are the vendored packages under src/experts. Shared by the SFT cache builder
# (scripts/build_sft_caches.py) and the RL grounding service (comt_rl.ground_server, through comt_rl.teachers).
TEACHERS = os.environ.get("COMT_TEACHERS_DIR", "")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DA_LEVELS = [4, 11, 17, 23]


def _norm518(img):
    x = torch.from_numpy(np.asarray(img.convert("RGB").resize((518, 518), Image.BICUBIC), dtype=np.float32) / 255.0)
    return (x.permute(2, 0, 1)[None] - MEAN) / STD


class CoMTTeachers:
    def __init__(self, device="cuda", load=("dino", "depth", "sam")):
        self.dev = device
        if "dino" in load:
            from transformers import AutoModel
            self.dino = AutoModel.from_pretrained(f"{TEACHERS}/dinov2-with-registers-large").to(device).eval()
        if "depth" in load:
            from depth_anything_v2.dpt import DepthAnythingV2
            self.da = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
            self.da.load_state_dict(torch.load(f"{TEACHERS}/Depth-Anything-V2-Large/depth_anything_v2_vitl.pth", map_location="cpu"))
            self.da = self.da.to(device).eval()
        if "sam" in load:
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            model = build_sam3_image_model(checkpoint_path=f"{TEACHERS}/sam3/sam3.pt", load_from_HF=False, device=device)
            self.sam_proc = Sam3Processor(model.eval(), device=device)

    def to(self, device):
        """park the teachers on CPU between uses (shared GPU with the RL job), or bring them back."""
        if device == self.dev:
            return self
        self.dev = device
        if hasattr(self, "dino"):
            self.dino.to(device)
        if hasattr(self, "da"):
            self.da.to(device)
        if hasattr(self, "sam_proc"):
            from sam3.model.sam3_image_processor import Sam3Processor
            self.sam_proc = Sam3Processor(self.sam_proc.model.to(device), device=device)
        if device == "cpu":
            torch.cuda.empty_cache()
        return self

    @torch.no_grad()
    def dino_field(self, img):
        x = _norm518(img).to(self.dev, dtype=next(self.dino.parameters()).dtype)
        out = self.dino(pixel_values=x).last_hidden_state
        return out[0, -1369:, :].reshape(37, 37, -1).float().cpu().numpy().astype(np.float16)

    @torch.no_grad()
    def depth_levels(self, img):
        x = _norm518(img).to(self.dev, dtype=next(self.da.parameters()).dtype)
        feats = self.da.pretrained.get_intermediate_layers(x, DA_LEVELS, return_class_token=True)
        toks = F.normalize(torch.stack([f[0].float()[0] for f in feats], 0), dim=-1)   # [4,1369,1024]
        return toks.view(4, 37, 37, -1).cpu().numpy().astype(np.float16)

    @torch.no_grad()
    def depth_dense(self, img):
        raw = np.array(img.convert("RGB"))[:, :, ::-1]                                    # BGR, as DA expects
        return torch.from_numpy(np.ascontiguousarray(self.da.infer_image(raw, input_size=518)).astype(np.float32))

    @staticmethod
    def depth_map32(dense):
        mn, mx = float(dense.min()), float(dense.max())
        dz = (dense - mn) / (mx - mn + 1e-6)
        return F.interpolate(dz[None, None], size=(32, 32), mode="bilinear", align_corners=False)[0, 0].clamp_(0, 1).numpy()

    @staticmethod
    def object_depths(masks256, dense):
        """median DA depth inside each mask (resized to mask res), rank-normalized to [0,1], 1 = nearest."""
        if len(masks256) == 0:
            return np.zeros(0, np.float32)
        d = F.interpolate(dense[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
        med = np.array([np.median(d[m > 0]) if m.sum() > 0 else 0.0 for m in masks256], np.float32)
        if len(med) == 1:
            return np.ones(1, np.float32)
        ranks = med.argsort().argsort().astype(np.float32)                               # larger depth value = nearer
        return ranks / (len(med) - 1)

    @torch.no_grad()
    def sam_masks(self, img, texts):
        with torch.autocast("cuda", dtype=torch.bfloat16):                                # SAM3 runs in bf16 (sam3_teacher_bf16)
            return self._sam_masks(img, texts)

    @torch.no_grad()
    def sam_candidates(self, img, texts, dedup_iou=0.95, max_per_text=8, full_res=True, threshold=None, with_scores=False):
        """All SAM3 instance masks per text prompt (as [256,256] uint8; (mask, score) pairs if with_scores), score-sorted,
        near-duplicates removed.
        full_res: detect on the original image (SAM3 resizes to 1008 itself) rather than the 256x256 decode-res
        copy; recall on small/thin objects is much higher. threshold: SAM3 confidence (processor default 0.5)."""
        if threshold is not None:
            self.sam_proc.confidence_threshold = threshold
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if full_res:   # SAM3 detects at 1008 but upsamples masks to the input size: cap it (6000x4000 -> 6GB/prompt)
                im = img.convert("RGB")
                if max(im.size) > 1024:
                    sc = 1024 / max(im.size)
                    im = im.resize((max(1, round(im.size[0] * sc)), max(1, round(im.size[1] * sc))), Image.BILINEAR)
            else:
                im = img.convert("RGB").resize((256, 256))
            state = self.sam_proc.set_image(im)
            out, cache = [], {}
            for t in texts:
                if not t:
                    out.append([])
                    continue
                if t not in cache:
                    res = self.sam_proc.set_text_prompt(state=state, prompt=t)
                    masks, scores = res.get("masks"), res.get("scores")
                    cands = []
                    if masks is not None and len(masks):
                        masks = masks.float().reshape(-1, *masks.shape[-2:])
                        if masks.shape[-2:] != (256, 256):
                            masks = F.interpolate(masks[:, None], size=(256, 256), mode="nearest")[:, 0]
                        order = torch.argsort(scores.float().flatten(), descending=True) if scores is not None and scores.numel() == masks.shape[0] else range(masks.shape[0])
                        sc = scores.float().flatten() if scores is not None and scores.numel() == masks.shape[0] else None
                        for i in order:
                            m = (masks[i] > 0.5).to(torch.uint8).cpu().numpy()
                            if m.sum() == 0 or any(mask_iou(c[0] if with_scores else c, m) >= dedup_iou for c in cands):
                                continue
                            cands.append((m, float(sc[i]) if sc is not None else 1.0) if with_scores else m)
                            if len(cands) >= max_per_text:
                                break
                    cache[t] = cands
                out.append(cache[t])
        return out

    def _sam_masks(self, img, texts):
        state = self.sam_proc.set_image(img.convert("RGB").resize((256, 256)))
        out = []
        for t in texts:
            if not t:
                out.append(None)
                continue
            res = self.sam_proc.set_text_prompt(state=state, prompt=t)
            masks, scores = res.get("masks"), res.get("scores")
            if masks is None or len(masks) == 0:
                out.append(None)
                continue
            masks = masks.float().reshape(-1, *masks.shape[-2:])
            order = torch.argsort(scores.float().flatten(), descending=True) if scores is not None and scores.numel() == masks.shape[0] else range(masks.shape[0])
            best = next((masks[i] for i in order if (masks[i] > 0.5).sum() > 0), None)
            if best is None:
                out.append(None)
                continue
            if best.shape[-2:] != (256, 256):
                best = F.interpolate(best[None, None], size=(256, 256), mode="nearest")[0, 0]
            out.append((best > 0.5).to(torch.uint8).cpu().numpy())
        return out


def mask_iou(a, b):
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0
