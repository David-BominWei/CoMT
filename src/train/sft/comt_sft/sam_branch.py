# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import OrderedDict
from collections.abc import Sequence
import hashlib
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    import torch.distributed as dist
except Exception:  # pragma: no cover
    dist = None

from .anchor_losses import compute_sam_alignment_loss
from .dino_align import DinoAligner
from .gdepth_da import LevelwiseDAAligner
from .quantizer import build_quantizer

_logger = logging.getLogger(__name__)


SAM_START_TOKEN = "<|sam_start|>"
SAM_END_TOKEN = "<|sam_end|>"
# v86: closes a SAM span whose probe found nothing. The model chooses it over <|sam_end|>
# from the pad hidden states alone -- no projection head runs at inference -- so it keeps its
# CE label, and every place that treats <|sam_end|> as *the* terminator has to accept it too.
SAM_EMPTY_TOKEN = "<|sam_empty|>"
SAM_PAD_TOKEN = "<|sam_pad|>"
DEFAULT_IGNORE_INDEX = -100
_QUANTIZER_STAT_MAP = {
    "codebook_perplexity": "sam_quantizer_codebook_perplexity",
    "usage_fraction": "sam_quantizer_usage_fraction",
    "dead_code_fraction": "sam_quantizer_dead_code_fraction",
}


def _eq_pad(ids_tensor, pad_id):
    """ids == pad_id where pad_id is an int or a tuple/list of ints (2026-10-22 g16: 16 distinct gdino pad tokens)."""
    if isinstance(pad_id, (tuple, list)):
        return torch.isin(ids_tensor, torch.as_tensor(list(pad_id), device=ids_tensor.device, dtype=ids_tensor.dtype))
    return ids_tensor == int(pad_id)


def _flatten_prompt_text(prompt) -> str | None:
    if prompt is None:
        return None
    if isinstance(prompt, str):
        prompt = prompt.strip()
        return prompt if prompt else None
    prompt = str(prompt).strip()
    return prompt if prompt else None


def _collect_prompt_texts_keep_order(prompt) -> list[str]:
    if prompt is None:
        return []
    if isinstance(prompt, (list, tuple)):
        texts = []
        for item in prompt:
            texts.extend(_collect_prompt_texts_keep_order(item))
        return texts
    text = _flatten_prompt_text(prompt)
    return [text] if text else []


def _compute_mask_bbox_center_2d(mask: torch.Tensor) -> tuple[float, float, float, float]:
    mask_bin = mask > 0.5
    ys, xs = torch.nonzero(mask_bin, as_tuple=True)
    if xs.numel() == 0:
        return float("inf"), float("inf"), float("inf"), float("inf")

    x_min = float(xs.min().item())
    x_max = float(xs.max().item())
    y_min = float(ys.min().item())
    y_max = float(ys.max().item())
    center_x = 0.5 * (x_min + x_max)
    center_y = 0.5 * (y_min + y_max)
    return center_x, center_y, x_min, y_min


def sort_masks_left_to_right(masks: torch.Tensor | None, *, return_order: bool = False):
    if masks is None:
        return (None, None) if return_order else None
    if masks.dim() == 2:
        masks = masks.unsqueeze(0)
    if masks.dim() != 3 or masks.size(0) <= 1:
        if return_order:
            order = None
            if masks is not None and masks.dim() == 3 and masks.size(0) == 1:
                order = torch.zeros((1,), dtype=torch.long, device=masks.device)
            return masks, order
        return masks

    keyed_indices = []
    for idx in range(int(masks.size(0))):
        center_x, center_y, x_min, y_min = _compute_mask_bbox_center_2d(masks[idx])
        keyed_indices.append((center_x, center_y, x_min, y_min, idx))
    keyed_indices.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))

    order = torch.tensor([item[4] for item in keyed_indices], dtype=torch.long, device=masks.device)
    sorted_masks = masks.index_select(0, order)
    if return_order:
        return sorted_masks, order
    return sorted_masks


def sort_mask_tensor_left_to_right(masks: torch.Tensor | None, *, logits: bool) -> torch.Tensor | None:
    if masks is None:
        return None

    base = masks
    squeeze_channel = False
    if base.dim() == 4 and base.size(1) == 1:
        base = base[:, 0]
        squeeze_channel = True
    elif base.dim() == 2:
        base = base.unsqueeze(0)

    if base.dim() != 3 or base.size(0) <= 1:
        return masks

    sort_source = base.sigmoid().float() if logits else base.float()
    _, order = sort_masks_left_to_right(sort_source, return_order=True)
    if order is None or order.numel() <= 1:
        return masks

    sorted_base = base.index_select(0, order)
    if squeeze_channel:
        return sorted_base.unsqueeze(1)
    return sorted_base


def normalize_segment_prompts(segment_prompts) -> list[str]:
    return _collect_prompt_texts_keep_order(segment_prompts)


def _coerce_mask_tensor(masks, *, device: torch.device) -> torch.Tensor:
    if not torch.is_tensor(masks):
        masks = torch.as_tensor(masks)
    masks = masks.to(device=device, dtype=torch.float32)
    if masks.dim() == 4 and masks.size(1) == 1:
        masks = masks[:, 0]
    elif masks.dim() == 2:
        masks = masks.unsqueeze(0)
    if masks.dim() != 3:
        raise ValueError(f"Expected masks with shape [N, H, W] or [N, 1, H, W], got {tuple(masks.shape)}.")
    return masks


# Dynamic-resolution: SAM masks are supervised at this square resolution. Set ONCE per process at
# SamBranch construction via set_mask_resolution() (constant thereafter -> DDP-safe). Default 256 (legacy).
_MASK_RESOLUTION = 256

# Dynamic-resolution: when set, precomputed `sam3_1per_mask` files are redirected to their high-res
# re-objected version in this dir (if present); every other mask file falls back to its original path.
_MASK_REDIRECT_DIR = None


def set_mask_resolution(resolution: int) -> None:
    global _MASK_RESOLUTION
    _MASK_RESOLUTION = int(resolution)


def set_mask_redirect_dir(path) -> None:
    global _MASK_REDIRECT_DIR
    _MASK_REDIRECT_DIR = str(path) if path else None


def _normalize_gt_mask_tensor(masks, *, device: torch.device) -> torch.Tensor:
    masks = _coerce_mask_tensor(masks, device=device)
    r = _MASK_RESOLUTION
    if masks.shape[-2:] != (r, r):
        masks = F.interpolate(masks.unsqueeze(1), size=(r, r), mode="nearest").squeeze(1)
    return (masks > 0.5).float()


def _collapse_gt_masks_object_level(masks: torch.Tensor) -> torch.Tensor:
    masks = _normalize_gt_mask_tensor(masks, device=masks.device)
    if int(masks.size(0)) <= 1:
        return masks
    return (masks > 0.5).any(dim=0, keepdim=True).float()


def _normalize_pred_mask_tensor(masks, *, device: torch.device) -> torch.Tensor:
    masks = _coerce_mask_tensor(masks, device=device)
    r = _MASK_RESOLUTION
    if masks.shape[-2:] != (r, r):
        masks = F.interpolate(masks.unsqueeze(1), size=(r, r), mode="bilinear", align_corners=False).squeeze(1)
    return masks.float()


class GdepthReconHead(nn.Module):
    """v63: reconstruct a 32x32 relative-depth map from the 4 global-depth (<gdepth>) hidden states.
    Each of the 4 hiddens corresponds to a quadrant (row-major: TL, TR, BL, BR -- same order as the
    2x2 adaptive-avg-pool used to build the teacher). A SHARED 2-layer MLP maps each hidden -> a 16x16
    patch; the four patches are assembled by quadrant into a 32x32 map; an OPTIONAL 3x3 conv smooths
    quadrant seams. Output is a relative-depth map (larger = nearer, matching DepthAnything-V2)."""

    def __init__(self, hidden_size: int, mlp_hidden: int = 512, use_conv: bool = True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 16 * 16),
        )
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1) if use_conv else None

    def forward(self, hiddens: torch.Tensor) -> torch.Tensor:
        # hiddens: [4, H] (TL, TR, BL, BR). Returns Dhat: [32, 32].
        p = self.mlp(hiddens.to(self.mlp[0].weight.dtype)).view(4, 16, 16)
        top = torch.cat([p[0], p[1]], dim=1)   # [16, 32]  TL | TR
        bot = torch.cat([p[2], p[3]], dim=1)   # [16, 32]  BL | BR
        d = torch.cat([top, bot], dim=0)       # [32, 32]
        if self.conv is not None:
            d = self.conv(d[None, None])[0, 0]
        return d


def gdepth_reconstruction_loss(
    pred: torch.Tensor, target: torch.Tensor, *,
    rec_w: float = 1.0, grad_w: float = 0.5, rank_w: float = 0.1,
    huber_delta: float = 0.1, rank_pairs: int = 1024, rank_tau: float = 0.03, rank_margin: float = 0.0,
):
    """L_gdepth = rec_w*Huber + grad_w*Grad + rank_w*Rank.  pred,target: [32,32], per-image min-max
    normalized to [0,1] with LARGER = NEARER (DepthAnything-V2 disparity-like convention, verified in
    precompute_object_depths.py). Ranking skips pairs with |target_i - target_j| < rank_tau (ambiguous).
    Returns (total, (l_rec, l_grad, l_rank))."""
    target = target.to(pred.dtype)
    l_rec = F.huber_loss(pred, target, delta=float(huber_delta))
    # spatial gradient matching (finite difference)
    pgx = pred[:, 1:] - pred[:, :-1]; pgy = pred[1:, :] - pred[:-1, :]
    tgx = target[:, 1:] - target[:, :-1]; tgy = target[1:, :] - target[:-1, :]
    l_grad = F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)
    # sampled-pair ordinal ranking; +s => i is nearer (target_i > target_j)
    fp = pred.reshape(-1); ft = target.reshape(-1); n = ft.numel()
    ii = torch.randint(0, n, (int(rank_pairs),), device=pred.device)
    jj = torch.randint(0, n, (int(rank_pairs),), device=pred.device)
    dt = ft[ii] - ft[jj]
    keep = dt.abs() >= float(rank_tau)
    if bool(keep.any()):
        s = torch.sign(dt[keep])
        dp = fp[ii][keep] - fp[jj][keep]
        l_rank = F.relu(float(rank_margin) - s * dp).mean()
    else:
        l_rank = pred.new_zeros(())
    total = float(rec_w) * l_rec + float(grad_w) * l_grad + float(rank_w) * l_rank
    return total, (l_rec.detach(), l_grad.detach(), l_rank.detach())


class SamBranch(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        backbones,
        sam_token_id: int,
        sam_start_token_id: int | None = None,
        sam_empty_token_id: int | None = None,
        sam_empty_loss_weight: float = 1.0,
        sam_end_token_id: int | None = None,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        use_response_only: bool = True,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        precomputed_mask_cache_size: int = 512,
        quantizer_mode: str = "none",
        quantizer_bottleneck_dim: int | None = None,
        quantizer_codebook_size: int = 128,
        quantizer_commitment_weight: float = 0.25,
        quantizer_codebook_weight: float = 1.0,
        quantizer_entropy_weight: float = 0.0,
        quantizer_warmup_forward_calls: int = 0,
        quantizer_use_residual: bool = True,
        quantizer_n_splits: int = 1,
        enable_back_projection: bool = False,
        direct_reinject: bool = False,
        visual_token_id: int | None = None,
        visual_token_append: bool = False,
        gdepth_tokens_per_level: int = 1,
        enable_object_depth: bool = False,
        object_depth_margin: float = 0.1,
        object_depth_masks_dir: str | None = None,
        enable_dino_head: bool = False,
        dino_masks_dir: str | None = None,
        cache_key_root: str | None = None,
        dino_feature_dim: int = 1024,
        dino_tau: float = 0.07,
        dino_queue_size: int = 4096,
        dino_center_ema: bool = True,
        dino_center_momentum: float = 0.99,
        dino_use_dedicated_span: bool = False,
        dino_start_token_id: int | None = None,
        dino_end_token_id: int | None = None,
        dino_pad_token_id: int | None = None,
        enable_gist_head: bool = False,
        gdino_token_ids: tuple | None = None,   # (start, pad, end) for <|gdino_*|>
        gdepth_token_ids: tuple | None = None,  # (start, pad, end) for <|gdepth_*|>
        global_gist_dir: str | None = None,
        gdepth_head_mode: str = "infonce",          # v63: {"infonce" (default), "reconstruct"}
        gdepth_recon_mlp_hidden: int = 512,
        gdepth_recon_use_conv: bool = True,
        gdepth_rec_weight: float = 1.0,
        gdepth_grad_weight: float = 0.5,
        gdepth_rank_weight: float = 0.1,
        gdepth_huber_delta: float = 0.1,
        gdepth_rank_pairs: int = 1024,
        gdepth_rank_tau: float = 0.03,
        gdepth_rank_margin: float = 0.0,
        gdepth_da_tau: float = 0.07,
        gdepth_da_queue: int = 4096,
        gdepth_da_exclude_same_image: bool = True,
        # --- v80: full-field DINOv2 reconstruction from the 4-token bottleneck ---
        v80_field_recon: bool = False,
        v80_loss_mode: str = "gc_rc",
        v80_dino_field_recon: bool = False,
        dino_field_dir: str | None = None,
        gdepth_field_dir: str | None = None,
        gdepth_level_loss_weight: float = 1.0,
        v80_decoder_d_model: int = 256,
        v80_decoder_layers: int = 2,
        v80_learn_queries: bool = False,
        v80_field_grid: int = 37,
        dino_field_loss_weight: float = 1.0,
        gdino_field_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.backbones = backbones
        # Per-object depth head: predict each object's relative depth from its slot latent,
        # trained by a within-image pairwise ranking loss. Localized (no global-teacher blur).
        self.enable_object_depth = bool(enable_object_depth)
        self.object_depth_margin = float(object_depth_margin)
        self.object_depth_masks_dir = object_depth_masks_dir
        self.object_depth_head = nn.Linear(self.hidden_size, 1) if self.enable_object_depth else None
        self._object_depth_cache: OrderedDict[str, list] = OrderedDict()
        # Approach B: per-object DINOv2 head on the SAM slot latent (shared latent). Predicts each
        # object's DINOv2 descriptor, aligned by within-image InfoNCE (collapse-guarded). Tests
        # whether piling DINO on the SAM slot (already carrying mask + depth) is "too much".
        self.enable_dino_head = bool(enable_dino_head)
        self.dino_masks_dir = dino_masks_dir
        # per-image caches (global gist, DINO field, depth field) are keyed by md5 of the image path relative to
        # this root (None: of the path string as given)
        self.cache_key_root = os.path.abspath(cache_key_root) if cache_key_root else None
        self.dino_feature_dim = int(dino_feature_dim)
        # Approach A: pool the object's DEDICATED <|dino_pad|> span (own latents, 1:1 after each
        # SAM span) instead of reusing the SAM slot -> decouples semantics from the mask/depth slot.
        self.dino_use_dedicated_span = bool(dino_use_dedicated_span)
        self.dino_start_token_id = None if dino_start_token_id is None else int(dino_start_token_id)
        self.dino_end_token_id = None if dino_end_token_id is None else int(dino_end_token_id)
        self.dino_pad_token_id = None if dino_pad_token_id is None else int(dino_pad_token_id)
        self.dino_head = nn.Linear(self.hidden_size, self.dino_feature_dim) if self.enable_dino_head else None
        self.dino_aligner = (
            DinoAligner(
                feature_dim=self.dino_feature_dim,
                tau=dino_tau,
                queue_size=dino_queue_size,
                center_ema=dino_center_ema,
                center_momentum=dino_center_momentum,
                diag_name="dino-sam",
            )
            if self.enable_dino_head
            else None
        )
        self._object_dino_cache: OrderedDict[str, object] = OrderedDict()
        # v50 GLOBAL-GIST heads: project the <|gdino_pad|>/<|gdepth_pad|> hiddens and InfoNCE-align them
        # to the precomputed [4,D] global teachers (4 pads <-> 4 spatial cells), collapse-guarded like
        # the object DINO head. Keyed by md5(image)[:16] via _load_global_gist.
        self.enable_gist_head = bool(enable_gist_head)
        self.global_gist_dir = global_gist_dir
        self._global_gist_cache: OrderedDict[str, object] = OrderedDict()
        self.gdino_ids = tuple(gdino_token_ids) if gdino_token_ids else (None, None, None)
        self.gdepth_ids = tuple(gdepth_token_ids) if gdepth_token_ids else (None, None, None)
        self.gdino_head = nn.Linear(self.hidden_size, self.dino_feature_dim) if self.enable_gist_head else None
        self.gdepth_head = nn.Linear(self.hidden_size, self.dino_feature_dim) if self.enable_gist_head else None
        self.gdino_aligner = (DinoAligner(feature_dim=self.dino_feature_dim, tau=dino_tau, queue_size=dino_queue_size,
                                          center_ema=dino_center_ema, center_momentum=dino_center_momentum,
                                          diag_name="gist-dino") if self.enable_gist_head else None)
        self.gdepth_aligner = (DinoAligner(feature_dim=self.dino_feature_dim, tau=dino_tau, queue_size=dino_queue_size,
                                           center_ema=dino_center_ema, center_momentum=dino_center_momentum,
                                           diag_name="gist-depth") if self.enable_gist_head else None)
        # v63: optional depth-RECONSTRUCTION head replacing the gdepth InfoNCE alignment. Kept opt-in
        # (mode defaults to "infonce" so v58/v62 are byte-identical). The InfoNCE head/aligner above are
        # left built for backward-compat + A/B; only ONE is used per `gdepth_head_mode`.
        self.gdepth_head_mode = str(gdepth_head_mode).strip().lower()
        # v82: "dual_da_level" runs BOTH gdepth paths at once. Measured motivation -- grouping every
        # evaluated model by gdepth mode, CV-Bench-3D Distance is 89.9 (n=3) under da_native and
        # 88.3 (n=6) under v80_level_recon, while the Depth sub-score moves the other way. The two
        # objectives appear to protect different halves of the 3D task, so instead of choosing, sum
        # them. These predicates keep every existing single-mode config behaving exactly as before.
        self._gdepth_use_da = self.gdepth_head_mode in ("da_native", "dual_da_level")
        self._gdepth_use_level = self.gdepth_head_mode in ("v80_level_recon", "dual_da_level")
        # v83: the 4 tokens are expanded into patch fields and decoded by the FROZEN
        # DepthAnything DPT head, so lowering the loss requires the tokens to carry depth.
        self._gdepth_use_dpt = self.gdepth_head_mode == "v83_dpt_recon"
        self.gdepth_rec_weight = float(gdepth_rec_weight)
        self.gdepth_grad_weight = float(gdepth_grad_weight)
        self.gdepth_rank_weight = float(gdepth_rank_weight)
        self.gdepth_huber_delta = float(gdepth_huber_delta)
        self.gdepth_rank_pairs = int(gdepth_rank_pairs)
        self.gdepth_rank_tau = float(gdepth_rank_tau)
        self.gdepth_rank_margin = float(gdepth_rank_margin)
        self.gdepth_recon_head = (
            GdepthReconHead(self.hidden_size, mlp_hidden=int(gdepth_recon_mlp_hidden),
                            use_conv=bool(gdepth_recon_use_conv))
            if (self.enable_gist_head and self.gdepth_head_mode == "reconstruct") else None
        )
        # v64 da_native: per-level cross-image InfoNCE to pooled DepthAnything levels (`gdepth_da` target).
        # gdepth_head above (Linear H->dino_feature_dim) is reused as the projector. Own level-wise aligner.
        self.gdepth_da_aligner = (
            LevelwiseDAAligner(feature_dim=self.dino_feature_dim, n_levels=4, tau=float(gdepth_da_tau),
                               queue_size=int(gdepth_da_queue), exclude_same_image=bool(gdepth_da_exclude_same_image))
            if (self.enable_gist_head and self._gdepth_use_da) else None
        )
        # --- v80: full-field DINOv2 reconstruction heads (shared field for dino[masked] + gdino[full]) ---
        self.v80_field_recon = bool(v80_field_recon)
        self.v80_loss_mode = str(v80_loss_mode or "gc_rc")
        self.v80_dino_field_recon = bool(v80_dino_field_recon)
        self.dino_field_dir = dino_field_dir or None
        self.gdepth_field_dir = gdepth_field_dir or None
        self.gdepth_level_loss_weight = float(gdepth_level_loss_weight)
        self._gdepth_field_cache: OrderedDict[str, object] = OrderedDict()
        for _arg, _dir in (("dino_field_dir", self.dino_field_dir), ("gdepth_field_dir", self.gdepth_field_dir)):
            if _dir and not os.path.isdir(_dir):
                _logger.warning("%s=%s does not exist: every image will miss its field file and that loss term "
                                "will be 0.", _arg, _dir)
        self.dino_field_loss_weight = float(dino_field_loss_weight)
        self.gdino_field_loss_weight = float(gdino_field_loss_weight)
        self.v80_field_grid = int(v80_field_grid)
        self._dino_field_cache: OrderedDict[str, object] = OrderedDict()
        if self.v80_field_recon:
            from comt_model.heads.v80_heads import FieldReconHead
            _g = int(v80_field_grid)
            self.dino_field_decoder = FieldReconHead(self.hidden_size, self.dino_feature_dim, _g, _g,
                                                     d_model=int(v80_decoder_d_model), n_layers=int(v80_decoder_layers))
            self.gdino_field_decoder = FieldReconHead(self.hidden_size, self.dino_feature_dim, _g, _g,
                                                      d_model=int(v80_decoder_d_model), n_layers=int(v80_decoder_layers))
        else:
            self.dino_field_decoder = None
            self.gdino_field_decoder = None
        # --- v80 level_recon: 4 gdepth tokens -> per-level dense response -> depth map (no pooling) ---
        if self.enable_gist_head and self._gdepth_use_level:
            from comt_model.heads.v80_heads import GdepthLevelRecon
            # DepthAnything vitl intermediate layers are all 1024-wide (the [256,512,1024,1024] in the
            # v80_heads smoke are DPT out_channels, not the intermediate token dims).
            self.gdepth_tpl = int(gdepth_tokens_per_level or 1)
            self.gdepth_level_head = GdepthLevelRecon(self.hidden_size, [1024] * 4, out_hw=32,
                                                     tokens_per_level=self.gdepth_tpl)
        else:
            self.gdepth_level_head = None
        if self.enable_gist_head and self._gdepth_use_dpt:
            from comt_model.heads.v80_heads import GdepthDPTRecon
            from depth_anything_v2.dpt import DepthAnythingV2
            _da = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
            _ck = os.path.join(os.environ.get("COMT_TEACHERS_DIR", ""), "Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth")
            _da.load_state_dict(torch.load(_ck, map_location="cpu"))
            _da.eval()
            for _p in _da.parameters():
                _p.requires_grad_(False)
            self.gdepth_dpt_head = GdepthDPTRecon(self.hidden_size, _da.depth_head, [1024] * 4)
        else:
            self.gdepth_dpt_head = None
        self.sam_token_id = int(sam_token_id)
        self.sam_start_token_id = None if sam_start_token_id is None else int(sam_start_token_id)
        self.sam_end_token_id = None if sam_end_token_id is None else int(sam_end_token_id)
        # v86: a span may close on <|sam_empty|> instead. Those spans have no mask to predict --
        # the probe found nothing -- so they are pulled toward a null latent rather than decoded.
        self.sam_empty_token_id = None if sam_empty_token_id is None else int(sam_empty_token_id)
        # The target an empty span's pooled latent is pulled toward. Learned rather than fixed at
        # zero: a zero target makes the cosine undefined, and what "nothing here" should look like
        # in this space is not something we can write down in advance. One vector, shared by every
        # empty span, so the pad hiddens that precede <|sam_empty|> land somewhere distinct from
        # the ones that precede <|sam_end|> -- which is the only thing inference can read.
        self.sam_empty_null = nn.Parameter(torch.zeros(self.hidden_size))
        nn.init.normal_(self.sam_empty_null, std=0.02)
        self.sam_empty_loss_weight = float(sam_empty_loss_weight)
        self.ignore_index = int(ignore_index)
        self.use_response_only = bool(use_response_only)
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.precomputed_mask_cache_size = max(0, int(precomputed_mask_cache_size))
        self._group_image_indices: dict = {}
        self._precomputed_mask_cache: OrderedDict[str, list[torch.Tensor]] = OrderedDict()
        self.quantizer_mode = str(quantizer_mode).strip().lower()
        self.enable_back_projection = bool(enable_back_projection)
        self.direct_reinject = bool(direct_reinject)
        self.visual_token_id = None if visual_token_id is None else int(visual_token_id)
        self.visual_token_append = bool(visual_token_append)

        # Non-residual VQ and split VQ route information purely through the codebook bottleneck,
        # so the projector takes bottleneck_dim input instead of the full hidden state.
        _vq_non_residual = (
            self.quantizer_mode == "vq"
            and quantizer_bottleneck_dim
            and (not quantizer_use_residual or int(quantizer_n_splits) > 1)
        )
        projector_input_dim = int(quantizer_bottleneck_dim) if _vq_non_residual else self.hidden_size

        self.sam_projector = nn.Sequential(
            nn.Linear(projector_input_dim, projector_input_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projector_input_dim, 256),
            nn.Dropout(0.0),
        )
        self.sam_quantizer = build_quantizer(
            mode=self.quantizer_mode,
            input_dim=self.hidden_size,
            bottleneck_dim=quantizer_bottleneck_dim,
            codebook_size=quantizer_codebook_size,
            commitment_weight=quantizer_commitment_weight,
            codebook_weight=quantizer_codebook_weight,
            entropy_weight=quantizer_entropy_weight,
            warmup_forward_calls=quantizer_warmup_forward_calls,
            use_residual=quantizer_use_residual,
            n_splits=int(quantizer_n_splits),
        )
        # Back-projection MLP: maps slot_latent → replacement embedding for <|sam_pad|> positions.
        # Trained by a second-pass CE loss; gradient is isolated from SAM losses via detach.
        # When direct_reinject=True the last hidden state is used directly — no MLP needed.
        if self.enable_back_projection and not self.direct_reinject:
            self.sam_back_projector = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
        else:
            self.sam_back_projector = None

    def decode_quantized_from_code_indices(
        self,
        code_indices_per_span: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Stage-2 inference: reconstruct quantized slot features from discrete code indices.

        Each element of code_indices_per_span is a 1-D int tensor of length n_splits
        (one index per sub-codebook). Returns a list of [1, bottleneck_dim] float tensors
        that can be passed directly into self.sam_projector to obtain SAM prompt embeddings.

        Only valid when self.sam_quantizer is a SplitVectorQuantizer (n_splits > 1).
        """
        from .quantizer import SplitVectorQuantizer
        if not isinstance(self.sam_quantizer, SplitVectorQuantizer):
            raise TypeError(
                "decode_quantized_from_code_indices requires a SplitVectorQuantizer "
                f"(sam_quantizer_num_splits > 1), got {type(self.sam_quantizer).__name__}."
            )
        vq: SplitVectorQuantizer = self.sam_quantizer
        results: list[torch.Tensor] = []
        with torch.no_grad():
            for code_indices in code_indices_per_span:
                # code_indices: [n_splits] int tensor
                sub_vecs: list[torch.Tensor] = []
                for k, idx in enumerate(code_indices.tolist()):
                    cb_n = torch.nn.functional.normalize(vq.codebooks[k].weight, p=2, dim=-1)
                    sub_vecs.append(cb_n[int(idx)])  # [sub_dim]
                quantized = torch.stack(sub_vecs, dim=0).view(1, -1)  # [1, bottleneck_dim]
                results.append(quantized)
        return results

    def _ddp_safe_zero_loss(self, reference: torch.Tensor) -> torch.Tensor:
        loss = reference.new_zeros(())
        for parameter in self.parameters():
            if parameter.requires_grad:
                loss = loss + parameter.sum() * 0.0
        return loss

    def _zero_quantizer_stats(self, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        zero = reference.new_zeros(())
        return {value: zero.clone() for value in _QUANTIZER_STAT_MAP.values()}

    def _prefix_quantizer_stats(
        self,
        stats: dict[str, torch.Tensor] | None,
        *,
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        prefixed = self._zero_quantizer_stats(reference)
        if stats is None:
            return prefixed
        for source_key, target_key in _QUANTIZER_STAT_MAP.items():
            if source_key in stats:
                prefixed[target_key] = stats[source_key]
        return prefixed

    def _extract_contiguous_token_groups(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        *,
        valid_pos_mask_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        token_positions = torch.nonzero(input_ids_row == self.sam_token_id, as_tuple=False).flatten()
        if valid_pos_mask_row is not None and token_positions.numel() > 0:
            token_positions = token_positions[valid_pos_mask_row.index_select(0, token_positions)]
        if token_positions.numel() == 0:
            return []

        groups = []
        start = 0
        for idx in range(1, token_positions.numel()):
            if int(token_positions[idx].item()) != int(token_positions[idx - 1].item()) + 1:
                group_positions = token_positions[start:idx]
                groups.append(hidden_states_row.index_select(0, group_positions))
                start = idx
        group_positions = token_positions[start:]
        groups.append(hidden_states_row.index_select(0, group_positions))
        return groups

    def _extract_token_groups_and_prompt_indices_from_anchor_spans(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        *,
        valid_pos_mask_row: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[int], int] | None:
        if self.sam_start_token_id is None or self.sam_end_token_id is None:
            return None

        seq_len = int(input_ids_row.size(0))
        groups: list[torch.Tensor] = []
        empty_groups: list[torch.Tensor] = []
        prompt_indices: list[int] = []
        valid_span_count = 0
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != self.sam_start_token_id:
                pos += 1
                continue

            # A span closed by <|sam_empty|> has no <|sam_end|>. Scanning for <|sam_end|> alone
            # runs off the end of the sequence and breaks out of the whole loop, dropping that
            # span AND every span after it -- silently, with no error and no supervision.
            end_pos = pos + 1
            while end_pos < seq_len:
                tid = int(input_ids_row[end_pos].item())
                if tid == self.sam_end_token_id: break
                if self.sam_empty_token_id is not None and tid == self.sam_empty_token_id: break
                end_pos += 1
            if end_pos >= seq_len:
                break
            is_empty_span = (self.sam_empty_token_id is not None
                             and int(input_ids_row[end_pos].item()) == self.sam_empty_token_id)

            span_valid = True
            if valid_pos_mask_row is not None:
                span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
                if not span_valid and end_pos > pos + 1:
                    span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
                # When anchor tokens are masked from CE (labels=-100), fall back to checking
                # the token immediately before the span to confirm we're in the response region.
                if not span_valid and pos > 0:
                    span_valid = bool(valid_pos_mask_row[pos - 1].item())

            if span_valid:
                span_prompt_idx = valid_span_count
                valid_span_count += 1
                span_ids = input_ids_row[pos + 1 : end_pos]
                local_sam = torch.nonzero(span_ids == self.sam_token_id, as_tuple=False).flatten()
                if local_sam.numel() > 0:
                    sam_positions = local_sam + (pos + 1)
                    # Do not filter by valid_pos_mask here: anchor tokens may be masked
                    # from CE loss (label=-100) while still being valid SAM supervision targets.
                    if sam_positions.numel() > 0:
                        if is_empty_span:
                            empty_groups.append(hidden_states_row.index_select(0, sam_positions))
                        else:
                            groups.append(hidden_states_row.index_select(0, sam_positions))
                            prompt_indices.append(span_prompt_idx)

            pos = end_pos + 1

        # Empty spans are kept out of `prompt_indices`: they consume no segmentation prompt and no
        # precomputed mask group, so the strict prompt/group count checks downstream stay exact.
        self._last_empty_groups = empty_groups
        return groups, prompt_indices, valid_span_count

    def extract_sam_token_groups_and_prompt_indices(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        labels_row: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[int], int]:
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)

        span_result = self._extract_token_groups_and_prompt_indices_from_anchor_spans(
            input_ids_row,
            hidden_states_row,
            valid_pos_mask_row=valid_pos_mask_row,
        )
        if span_result is not None:
            return span_result

        groups = self._extract_contiguous_token_groups(
            input_ids_row,
            hidden_states_row,
            valid_pos_mask_row=valid_pos_mask_row,
        )
        prompt_indices = list(range(len(groups)))
        return groups, prompt_indices, len(prompt_indices)

    def extract_sam_token_groups(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        labels_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        return self.extract_sam_token_groups_and_prompt_indices(
            input_ids_row,
            hidden_states_row,
            labels_row,
        )[0]

    def project_sam_token_group(self, group_hidden_states: torch.Tensor) -> torch.Tensor:
        if group_hidden_states.dim() != 2:
            raise ValueError(
                f"Expected `group_hidden_states` with shape [N, H], got {tuple(group_hidden_states.shape)}."
            )
        return self.sam_projector(group_hidden_states.to(self.sam_projector[0].weight.dtype))

    def pool_sam_token_group(self, group_hidden_states: torch.Tensor) -> torch.Tensor:
        if group_hidden_states.dim() != 2:
            raise ValueError(
                f"Expected `group_hidden_states` with shape [N, H], got {tuple(group_hidden_states.shape)}."
            )
        # One contiguous SAM span now corresponds to one decode prompt. While the
        # dataset still may emit multiple `<|sam_pad|>` tokens inside that span,
        # keep the reduction deterministic and explicit instead of pretending
        # those tokens are a meaningful prompt sequence for SAM3.
        return group_hidden_states.float().mean(dim=0, keepdim=True)

    def collect_empty_span_latents(self, input_ids, hidden_states, labels=None) -> list:
        """Pooled latents of every <|sam_empty|>-closed span in the batch.

        Collected on its own pass rather than inside the main loop: a sample whose only span is
        empty produces no masks at all and returns through the early no-masks branch, which the
        main loop never reaches."""
        out = []
        if self.sam_empty_token_id is None or self.sam_start_token_id is None:
            return out
        for si in range(int(input_ids.size(0))):
            row = input_ids[si]
            lab = labels[si] if labels is not None else None
            valid = lab.ne(self.ignore_index) if (lab is not None and self.use_response_only) else None
            self._last_empty_groups = []
            self._extract_token_groups_and_prompt_indices_from_anchor_spans(
                row, hidden_states[si], valid_pos_mask_row=valid
            )
            for g in self._last_empty_groups:
                out.append(self.build_sam_slot_latent(g))
        return out

    def empty_span_null_loss(self, empty_latents: list, zero: torch.Tensor):
        """Pull each empty span's latent onto the shared null vector (cosine)."""
        if not empty_latents or self.sam_empty_loss_weight <= 0.0:
            return self._ddp_safe_zero_loss(zero), zero.clone()
        tgt = self.sam_empty_null.to(empty_latents[0].dtype)
        stacked = torch.stack([x.reshape(-1) for x in empty_latents], dim=0)
        cos = F.cosine_similarity(stacked, tgt.unsqueeze(0).expand_as(stacked), dim=-1)
        return (1.0 - cos).mean() * self.sam_empty_loss_weight, zero + float(len(empty_latents))

    def build_sam_slot_latent(self, group_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.pool_sam_token_group(group_hidden_states)

    def export_sam_slot_latents(
        self,
        *,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        exported_latents: list[torch.Tensor] = []
        for sample_idx in range(int(input_ids.size(0))):
            sample_labels = labels[sample_idx] if labels is not None else None
            sam_groups, _, _ = self.extract_sam_token_groups_and_prompt_indices(
                input_ids[sample_idx],
                hidden_states[sample_idx],
                sample_labels,
            )
            if len(sam_groups) == 0:
                exported_latents.append(hidden_states.new_zeros((0, self.hidden_size)))
                continue
            slot_latents = [self.build_sam_slot_latent(group_hidden_states).squeeze(0) for group_hidden_states in sam_groups]
            exported_latents.append(torch.stack(slot_latents, dim=0))
        return exported_latents

    def adapt_sam_slot_latent(
        self,
        slot_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if slot_latent.numel() == 0:
            zero = slot_latent.new_zeros(())
            return slot_latent, zero.clone(), self._zero_quantizer_stats(zero)

        quantizer_output = self.sam_quantizer(slot_latent)
        return (
            quantizer_output.latents,
            quantizer_output.quantizer_loss,
            self._prefix_quantizer_stats(quantizer_output.stats, reference=slot_latent),
        )

    def project_sam_slot(self, slot_latent: torch.Tensor) -> torch.Tensor:
        if slot_latent.dim() == 2 and int(slot_latent.size(0)) != 1:
            slot_latent = self.build_sam_slot_latent(slot_latent)
        elif slot_latent.dim() == 1:
            slot_latent = slot_latent.unsqueeze(0)
        if slot_latent.dim() != 2:
            raise ValueError(f"Expected `slot_latent` with shape [H] or [1, H], got {tuple(slot_latent.shape)}.")
        return self.sam_projector(slot_latent.to(self.sam_projector[0].weight.dtype))

    def _normalize_precomputed_mask_file_entry(self, file_entry) -> str | None:
        if file_entry is None:
            return None
        if isinstance(file_entry, str):
            file_entry = file_entry.strip()
            return file_entry if file_entry else None
        if isinstance(file_entry, os.PathLike):
            file_entry = os.fspath(file_entry).strip()
            return file_entry if file_entry else None
        if isinstance(file_entry, (list, tuple)):
            files = [self._normalize_precomputed_mask_file_entry(item) for item in file_entry]
            files = [item for item in files if item]
            if len(files) == 0:
                return None
            if len(files) == 1:
                return files[0]
            raise ValueError("Each sample may provide at most one precomputed SAM mask file.")
        raise TypeError(f"Unsupported precomputed mask entry type: {type(file_entry).__name__}.")

    def load_precomputed_group_masks(self, mask_file) -> list[torch.Tensor] | None:
        mask_file = self._normalize_precomputed_mask_file_entry(mask_file)
        if mask_file is None:
            return None

        # Dynamic-resolution redirect: use the high-res re-objected mask if one exists for this file.
        if _MASK_REDIRECT_DIR is not None and "sam3_1per_mask" in mask_file:
            candidate = os.path.join(_MASK_REDIRECT_DIR, os.path.basename(mask_file))
            if os.path.exists(candidate):
                mask_file = candidate

        cached = self._precomputed_mask_cache.get(mask_file)
        if cached is not None:
            self._precomputed_mask_cache.move_to_end(mask_file)
            return [group.clone() for group in cached]

        if not os.path.exists(mask_file):
            raise FileNotFoundError(f"Precomputed SAM mask file not found: `{mask_file}`.")

        with np.load(mask_file, allow_pickle=False) as pack:
            if "masks_concat" not in pack or "mask_offsets" not in pack:
                raise ValueError(f"Precomputed SAM mask file `{mask_file}` must contain `masks_concat` and `mask_offsets`.")
            masks_concat = np.asarray(pack["masks_concat"])
            offsets = np.asarray(pack["mask_offsets"]).astype(np.int64).reshape(-1)
            # Which image each group was segmented from. The precompute has always written this;
            # training never read it and mapped group k to image k instead, which is only correct
            # when every image contributes exactly one group.
            if "group_image_indices" in pack:
                self._group_image_indices[mask_file] = (
                    np.asarray(pack["group_image_indices"]).astype(np.int64).reshape(-1).tolist()
                )

        if offsets.ndim != 1 or offsets.size < 1:
            raise ValueError(f"Invalid `mask_offsets` in `{mask_file}`.")
        if masks_concat.ndim == 2:
            masks_concat = masks_concat[None, ...]
        if masks_concat.ndim != 3:
            raise ValueError(f"Invalid `masks_concat` shape {tuple(masks_concat.shape)} in `{mask_file}`.")

        total_masks = int(masks_concat.shape[0])
        if offsets[0] != 0 or offsets[-1] != total_masks or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError(f"Invalid `mask_offsets` in `{mask_file}`.")

        groups: list[torch.Tensor] = []
        for idx in range(offsets.size - 1):
            start = int(offsets[idx])
            end = int(offsets[idx + 1])
            if end <= start:
                groups.append(torch.zeros((0, _MASK_RESOLUTION, _MASK_RESOLUTION), dtype=torch.float32))
                continue

            group_masks = _normalize_gt_mask_tensor(masks_concat[start:end], device=torch.device("cpu"))
            if group_masks.size(0) > 1:
                group_masks = sort_masks_left_to_right(group_masks)
            groups.append(group_masks.cpu())

        self._precomputed_mask_cache[mask_file] = [group.clone() for group in groups]
        while len(self._precomputed_mask_cache) > self.precomputed_mask_cache_size > 0:
            self._precomputed_mask_cache.popitem(last=False)
        if self.precomputed_mask_cache_size == 0:
            self._precomputed_mask_cache.clear()
        return [group.clone() for group in groups]

    def get_sam_gt_masks(self, image, text_prompt, *, precomputed_group=None, device: torch.device) -> torch.Tensor:
        prompt_texts = normalize_segment_prompts(text_prompt)
        prompt_is_nonempty = len(prompt_texts) > 0
        if precomputed_group is not None:
            gt_masks = _normalize_gt_mask_tensor(precomputed_group, device=device)
        else:
            gt_masks = self.backbones.get_sam_gt_masks_from_text_prompt(image, text_prompt)
            gt_masks = _normalize_gt_mask_tensor(gt_masks, device=device)

        gt_masks = sort_mask_tensor_left_to_right(gt_masks, logits=False)
        gt_masks = _collapse_gt_masks_object_level(gt_masks)
        if prompt_is_nonempty and int(gt_masks.size(0)) == 0:
            raise ValueError(f"Non-empty SAM prompt decoded to zero GT masks: {prompt_texts}.")
        return gt_masks

    def _load_sample_images(self, sample_images) -> list:
        if sample_images is None:
            return []
        if isinstance(sample_images, (str, os.PathLike)) or not isinstance(sample_images, (list, tuple)):
            items = [sample_images]
        else:
            items = list(sample_images)

        loaded = []
        for item in items:
            if isinstance(item, (str, os.PathLike)):
                from PIL import Image

                with Image.open(os.fspath(item)) as image:
                    loaded.append(image.convert("RGB"))
            elif hasattr(item, "convert"):
                loaded.append(item.convert("RGB"))
            else:
                loaded.append(item)
        return loaded

    def _resolve_sample_prompts(self, sam3_segment_prompts, sample_idx: int) -> list[str]:
        if sam3_segment_prompts is None or sample_idx >= len(sam3_segment_prompts):
            return []
        return normalize_segment_prompts(sam3_segment_prompts[sample_idx])

    def _resolve_sample_precomputed_groups(self, sam3_precomputed_masks_file, sample_idx: int) -> list[torch.Tensor] | None:
        if sam3_precomputed_masks_file is None or sample_idx >= len(sam3_precomputed_masks_file):
            return None
        return self.load_precomputed_group_masks(sam3_precomputed_masks_file[sample_idx])

    def _split_precomputed_group_for_ordered_matching(self, group_masks: torch.Tensor) -> list[torch.Tensor]:
        group_masks = _normalize_gt_mask_tensor(group_masks, device=torch.device("cpu")).cpu()
        if int(group_masks.size(0)) <= 1:
            return [group_masks]
        return [group_masks[idx : idx + 1].clone() for idx in range(int(group_masks.size(0)))]

    def _align_precomputed_groups_to_prompt_count(
        self,
        precomputed_groups: list[torch.Tensor] | None,
        expected_prompt_count: int,
    ) -> list[torch.Tensor] | None:
        if precomputed_groups is None:
            return None
        if len(precomputed_groups) == int(expected_prompt_count):
            return precomputed_groups

        expanded_groups: list[torch.Tensor] = []
        for group_masks in precomputed_groups:
            expanded_groups.extend(self._split_precomputed_group_for_ordered_matching(group_masks))

        if len(expanded_groups) == int(expected_prompt_count):
            return expanded_groups

        raise ValueError(
            "Precomputed SAM groups could not be aligned to expanded segment prompts: "
            f"raw_groups={len(precomputed_groups)}, expanded_groups={len(expanded_groups)}, "
            f"expected_prompts={int(expected_prompt_count)}."
        )

    def _try_align_precomputed_groups_to_prompt_count(
        self,
        precomputed_groups: list[torch.Tensor] | None,
        expected_prompt_count: int,
    ) -> list[torch.Tensor] | None:
        try:
            return self._align_precomputed_groups_to_prompt_count(precomputed_groups, expected_prompt_count)
        except ValueError:
            return None

    def _drop_empty_precomputed_groups(
        self,
        precomputed_groups: list[torch.Tensor] | None,
    ) -> list[torch.Tensor] | None:
        if precomputed_groups is None:
            return None

        filtered_groups = [group for group in precomputed_groups if int(group.size(0)) > 0]
        if len(filtered_groups) == len(precomputed_groups):
            return precomputed_groups
        return filtered_groups

    def _select_precomputed_groups_for_active_prompt_indices(
        self,
        precomputed_groups: list[torch.Tensor] | None,
        *,
        total_prompt_count: int,
        active_prompt_indices: Sequence[int],
    ) -> list[torch.Tensor] | None:
        if precomputed_groups is None:
            return None

        aligned_groups = self._try_align_precomputed_groups_to_prompt_count(precomputed_groups, total_prompt_count)
        if aligned_groups is not None:
            return [aligned_groups[int(idx)] for idx in active_prompt_indices]

        aligned_groups = self._try_align_precomputed_groups_to_prompt_count(precomputed_groups, len(active_prompt_indices))
        if aligned_groups is not None:
            return aligned_groups

        nonempty_groups = self._drop_empty_precomputed_groups(precomputed_groups)
        if nonempty_groups is not None and len(nonempty_groups) != len(precomputed_groups):
            aligned_groups = self._try_align_precomputed_groups_to_prompt_count(nonempty_groups, total_prompt_count)
            if aligned_groups is not None:
                return [aligned_groups[int(idx)] for idx in active_prompt_indices]

            aligned_groups = self._try_align_precomputed_groups_to_prompt_count(
                nonempty_groups, len(active_prompt_indices)
            )
            if aligned_groups is not None:
                return aligned_groups

        raise ValueError(
            "Precomputed SAM groups could not be aligned to active segment prompts: "
            f"raw_groups={len(precomputed_groups)}, total_prompts={int(total_prompt_count)}, "
            f"active_prompt_indices={list(map(int, active_prompt_indices))}."
        )

    def _find_sam_pad_positions_per_span(
        self,
        input_ids_row: torch.Tensor,
        labels_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Return the <|sam_pad|> position tensors for each active span.

        Mirrors the span-extraction logic in `_extract_token_groups_and_prompt_indices_from_anchor_spans`
        exactly, so the returned positions correspond 1-to-1 with the groups returned by
        `extract_sam_token_groups`.
        """
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)

        if self.sam_start_token_id is None or self.sam_end_token_id is None:
            # Contiguous-group fallback: re-build groups from contiguous runs of sam_token_id.
            token_positions = torch.nonzero(input_ids_row == self.sam_token_id, as_tuple=False).flatten()
            if valid_pos_mask_row is not None and token_positions.numel() > 0:
                token_positions = token_positions[valid_pos_mask_row.index_select(0, token_positions)]
            if token_positions.numel() == 0:
                return []
            groups_pos: list[torch.Tensor] = []
            start = 0
            for idx in range(1, token_positions.numel()):
                if int(token_positions[idx].item()) != int(token_positions[idx - 1].item()) + 1:
                    groups_pos.append(token_positions[start:idx])
                    start = idx
            groups_pos.append(token_positions[start:])
            return groups_pos

        seq_len = int(input_ids_row.size(0))
        groups_pos: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != self.sam_start_token_id:
                pos += 1
                continue
            # A span closed by <|sam_empty|> has no <|sam_end|>. Scanning for <|sam_end|> alone
            # runs off the end of the sequence and breaks out of the whole loop, dropping that
            # span AND every span after it -- silently, with no error and no supervision.
            end_pos = pos + 1
            while end_pos < seq_len:
                tid = int(input_ids_row[end_pos].item())
                if tid == self.sam_end_token_id: break
                if self.sam_empty_token_id is not None and tid == self.sam_empty_token_id: break
                end_pos += 1
            if end_pos >= seq_len:
                break
            is_empty_span = (self.sam_empty_token_id is not None
                             and int(input_ids_row[end_pos].item()) == self.sam_empty_token_id)

            span_valid = True
            if valid_pos_mask_row is not None:
                span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
                if not span_valid and end_pos > pos + 1:
                    span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
                if not span_valid and pos > 0:
                    span_valid = bool(valid_pos_mask_row[pos - 1].item())

            if span_valid:
                span_ids = input_ids_row[pos + 1 : end_pos]
                local_sam = torch.nonzero(span_ids == self.sam_token_id, as_tuple=False).flatten()
                if local_sam.numel() > 0:
                    sam_positions = local_sam + (pos + 1)
                    # Match original: do NOT filter positions by valid_pos_mask here.
                    # Empty spans are skipped so this list stays 1:1 with extract_sam_token_groups,
                    # which the back-projection path asserts on.
                    if sam_positions.numel() > 0 and not is_empty_span:
                        groups_pos.append(sam_positions)

            pos = end_pos + 1

        return groups_pos

    def _find_visual_token_positions_per_span(
        self,
        input_ids_row: torch.Tensor,
        pad_positions_list: list[torch.Tensor],
    ) -> list[torch.Tensor | None]:
        """Return per-span <|visual_token|> position tensors immediately after each <|sam_end|>.

        For a span with N pad positions [p0, ..., p_{N-1}], the visual tokens are expected at
        [p_{N-1}+2, ..., p_{N-1}+1+N] (skipping <|sam_end|> at p_{N-1}+1).
        Returns None for a span if the expected positions don't contain visual_token_id.
        """
        if self.visual_token_id is None:
            return [None] * len(pad_positions_list)
        seq_len = int(input_ids_row.size(0))
        result: list[torch.Tensor | None] = []
        for pad_positions in pad_positions_list:
            if pad_positions.numel() == 0:
                result.append(None)
                continue
            N = int(pad_positions.numel())
            last_pad = int(pad_positions[-1].item())
            vt_start = last_pad + 2  # last_pad+1 is <|sam_end|>; visual tokens start here
            vt_end = vt_start + N
            if vt_end > seq_len:
                result.append(None)
                continue
            vt_ids = input_ids_row[vt_start:vt_end]
            if not bool((vt_ids == self.visual_token_id).all().item()):
                result.append(None)
                continue
            result.append(torch.arange(vt_start, vt_end, dtype=torch.long))
        return result

    def extract_sam_back_projections(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
        """For each sample return a list of (injection_positions [N], back_proj [N, H]) per span.

        When visual_token_append=True the injection targets are the <|visual_token|> positions
        immediately after each <|sam_end|>; otherwise they are the <|sam_pad|> positions themselves.
        Returns an empty per-sample list when `enable_back_projection` is False.
        """
        if not self.enable_back_projection:
            return [[] for _ in range(int(input_ids.size(0)))]

        result: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for sample_idx in range(int(input_ids.size(0))):
            sample_labels = labels[sample_idx] if labels is not None else None
            pad_positions_list = self._find_sam_pad_positions_per_span(
                input_ids[sample_idx], sample_labels
            )

            if self.visual_token_append:
                vt_positions_list = self._find_visual_token_positions_per_span(
                    input_ids[sample_idx], pad_positions_list
                )
            else:
                vt_positions_list = [None] * len(pad_positions_list)

            sample_result: list[tuple[torch.Tensor, torch.Tensor]] = []

            if self.direct_reinject:
                # Hidden state at each pad position is injected into the corresponding target.
                for pad_positions, vt_positions in zip(pad_positions_list, vt_positions_list, strict=True):
                    back_proj = hidden_states[sample_idx][pad_positions].detach().float()  # [N, H]
                    injection_positions = vt_positions if (self.visual_token_append and vt_positions is not None) else pad_positions
                    sample_result.append((injection_positions, back_proj))
            else:
                sam_groups = self.extract_sam_token_groups(
                    input_ids[sample_idx], hidden_states[sample_idx], sample_labels
                )
                if len(pad_positions_list) != len(sam_groups):
                    result.append([])
                    continue
                for pad_positions, vt_positions, group_hs in zip(pad_positions_list, vt_positions_list, sam_groups, strict=True):
                    slot_latent = self.build_sam_slot_latent(group_hs)  # [1, H]
                    back_proj = self.sam_back_projector(slot_latent.detach().float())  # [1, H]
                    injection_positions = vt_positions if (self.visual_token_append and vt_positions is not None) else pad_positions
                    sample_result.append((injection_positions, back_proj))

            result.append(sample_result)
        return result

    def _load_object_depths(self, masks_file) -> list[float] | None:
        """Load precomputed per-object rank-normalized depths (object_depths[N]) for a sample,
        keyed by the SAM mask file's basename. 1=closest, 0=farthest. None if unavailable."""
        if not self.enable_object_depth or not self.object_depth_masks_dir or masks_file is None:
            return None
        key = os.path.basename(str(masks_file))
        if key in self._object_depth_cache:
            self._object_depth_cache.move_to_end(key)
            return self._object_depth_cache[key]
        path = os.path.join(self.object_depth_masks_dir, key)
        depths = None
        if os.path.exists(path):
            try:
                import numpy as _np
                depths = _np.load(path)["object_depths"].astype("float32").tolist()
            except Exception:
                depths = None
        self._object_depth_cache[key] = depths
        if len(self._object_depth_cache) > 4096:
            self._object_depth_cache.popitem(last=False)
        return depths

    def _load_object_dinos(self, masks_file):
        """Load precomputed per-object DINOv2 teacher features (object_dino[N, D]) for a sample,
        keyed by the SAM mask file's basename. Returns a numpy [N, D] array or None."""
        if not self.enable_dino_head or not self.dino_masks_dir or masks_file is None:
            return None
        key = os.path.basename(str(masks_file))
        if key in self._object_dino_cache:
            self._object_dino_cache.move_to_end(key)
            return self._object_dino_cache[key]
        path = os.path.join(self.dino_masks_dir, key)
        feats = None
        if os.path.exists(path):
            try:
                feats = np.load(path)["object_dino"].astype("float32")
            except Exception:
                feats = None
        self._object_dino_cache[key] = feats
        if len(self._object_dino_cache) > 4096:
            self._object_dino_cache.popitem(last=False)
        return feats

    def _cache_key(self, image_path) -> str:
        """Key of the per-image teacher caches: md5(path)[:16], the path taken relative to `cache_key_root`."""
        p = str(image_path)
        if self.cache_key_root:
            ap = os.path.abspath(p)
            if ap == self.cache_key_root or ap.startswith(self.cache_key_root + os.sep):
                p = os.path.relpath(ap, self.cache_key_root)
        return hashlib.md5(p.encode()).hexdigest()[:16]

    def _load_global_gist(self, image_path):
        """v50: load precomputed GLOBAL gist teacher features for an image, keyed by md5(image)[:16].
        Returns (gdino[4,D], gdepth[4,D]|None, gdepth_map[32,32]|None, gdepth_da[4,1024]|None), or all None."""
        if not self.global_gist_dir or not image_path:
            return None, None, None, None
        key = self._cache_key(image_path)
        if key in self._global_gist_cache:
            self._global_gist_cache.move_to_end(key)
            return self._global_gist_cache[key]
        path = os.path.join(self.global_gist_dir, key + ".npz")
        val = (None, None, None, None)
        if os.path.exists(path):
            try:
                d = np.load(path)
                gd = d["gdino"].astype("float32")
                gp = d["gdepth"].astype("float32") if "gdepth" in d else None
                # v63: reconstruction target -- per-image min-max [0,1] 32x32 depth map (larger=nearer).
                gm = d["gdepth_map"].astype("float32") if "gdepth_map" in d else None
                # v64 da_native: 4 mean-pooled DepthAnything intermediate levels [4,1024], L2-normed.
                gda = d["gdepth_da"].astype("float32") if "gdepth_da" in d else None
                val = (gd, gp, gm, gda)
            except Exception:
                val = (None, None, None, None)
        self._global_gist_cache[key] = val
        if len(self._global_gist_cache) > 4096:
            self._global_gist_cache.popitem(last=False)
        return val

    def _warn_missing_field(self, arg_name, path, image_path):
        """A missing or unreadable field file silently turns its loss term into 0 for that image, so say so: the first
        5 cases, then every 1000th (counted per arg and per process)."""
        counts = self.__dict__.setdefault("_missing_field_counts", {})
        n = counts[arg_name] = counts.get(arg_name, 0) + 1
        if n <= 5 or n % 1000 == 0:
            _logger.warning(
                "%s: field file missing or unreadable (%s, image %s); its loss term is 0 for this image. "
                "%d such images so far in this process. Check that %s points to the complete cache.",
                arg_name, path, image_path, n, arg_name)

    def _load_dino_field(self, image_path):
        """v80: load the FULL DINOv2 patch field [gh,gw,D] for an image (md5(path-string) key, matches
        _load_global_gist). Returns a float32 CPU tensor or None."""
        if not self.dino_field_dir or not image_path:
            return None
        key = self._cache_key(image_path)
        if key in self._dino_field_cache:
            self._dino_field_cache.move_to_end(key); return self._dino_field_cache[key]
        path = os.path.join(self.dino_field_dir, key + ".npz")
        fld = None
        if os.path.exists(path):
            try: fld = torch.from_numpy(np.load(path)["field"].astype("float32"))  # [gh,gw,D]
            except Exception: fld = None
        if fld is None:
            self._warn_missing_field("dino_field_dir", path, image_path)
        self._dino_field_cache[key] = fld
        if len(self._dino_field_cache) > 512:
            self._dino_field_cache.popitem(last=False)
        return fld

    def _load_gdepth_field(self, image_path):
        """v80 level_recon: load the DENSE per-level DepthAnything field [4,gh,gw,D] for an image
        (md5(path-string) key, matches _load_global_gist / _load_dino_field). float32 CPU or None.
        ~11 MB/image fp16 on disk, so the cache is kept smaller than the dino-field one."""
        if not self.gdepth_field_dir or not image_path:
            return None
        key = self._cache_key(image_path)
        if key in self._gdepth_field_cache:
            self._gdepth_field_cache.move_to_end(key); return self._gdepth_field_cache[key]
        path = os.path.join(self.gdepth_field_dir, key + ".npz")
        fld = None
        if os.path.exists(path):
            try: fld = torch.from_numpy(np.load(path)["field"].astype("float32"))  # [4,gh,gw,D]
            except Exception: fld = None
        if fld is None:
            self._warn_missing_field("gdepth_field_dir", path, image_path)
        self._gdepth_field_cache[key] = fld
        if len(self._gdepth_field_cache) > 128:
            self._gdepth_field_cache.popitem(last=False)
        return fld

    def _apply_v80_field_losses(self, losses, input_ids, hidden_states, labels, images, sam3_precomputed_masks_file, zero):
        """v80: override dino_loss/gist_dino_loss with FULL-FIELD reconstruction over the batch."""
        if not self.v80_field_recon:
            return
        dinos, gdinos, n = [], [], 0.0
        for si in range(int(input_ids.size(0))):
            _imgref = images[si] if images is not None and si < len(images) else None
            ipaths = self._resolve_sample_image_paths(_imgref)
            lbl = labels[si] if labels is not None and si < len(labels) else None
            mf = sam3_precomputed_masks_file[si] if (sam3_precomputed_masks_file is not None and si < len(sam3_precomputed_masks_file)) else None
            # One (block, image) pair per image. Single-image rows run exactly the old single pass.
            for _k, imgp in enumerate(ipaths):
                dl, gl, act = self._v80_field_losses(
                    input_ids[si], hidden_states[si], lbl, imgp, mf,
                    block_idx=_k, with_object_dino=(_k == 0),
                )
                if float(act) > 0:
                    dinos.append(dl); gdinos.append(gl); n += 1.0
        if gdinos:
            g = torch.stack(gdinos).mean()
            losses["gist_dino_loss"] = g
            losses["gist_dino_active"] = zero + n
            losses["v80_gdino_field_loss"] = g.detach()
            _d = [x for x in dinos if float(x) != 0.0]
            if _d:
                dm = torch.stack(_d).mean()
                losses["dino_loss"] = dm
                losses["dino_active"] = zero + float(len(_d))
                losses["v80_dino_field_loss"] = dm.detach()

    def _load_object_masks_grid(self, masks_file, gh, gw):
        """v80 per-object dino: load the sample's SAM object masks (the SAME file that
        `sam3_precomputed_masks_file` points to, a full path with `masks_concat[N,256,256]`) and
        downsample to the [gh,gw] DINO patch grid. Returns soft coverage weights [N,gh,gw] in [0,1],
        or None. The N masks are 1:1 (and in order) with the emitted <|dino_pad|> spans."""
        if not masks_file:
            return None
        path = str(masks_file)
        if not os.path.exists(path):
            return None
        try:
            mc = np.load(path)["masks_concat"].astype("float32")     # [N,256,256]
        except Exception:
            return None
        if mc.ndim != 3 or mc.shape[0] == 0:
            return None
        m = torch.from_numpy(mc).unsqueeze(1)                        # [N,1,H,W]
        g = torch.nn.functional.adaptive_avg_pool2d(m, (gh, gw)).squeeze(1)  # [N,gh,gw]
        return g

    def _extract_dino_field_pads(self, input_ids_row, hidden_states_row):
        """v80 per-object dino: the RAW 4 <|dino_pad|> hiddens for each dino span (between
        <|dino_start|> and <|dino_end|>), in emission order. Returns a list of [4,H] tensors."""
        sid, pid, eid = self.dino_start_token_id, self.dino_pad_token_id, self.dino_end_token_id
        if sid is None or eid is None:
            return []
        ids = input_ids_row.tolist()
        out = []
        i = 0
        while i < len(ids):
            if ids[i] == int(sid):
                j = next((k for k in range(i + 1, len(ids)) if ids[k] == int(eid)), -1)
                if j - i >= 5:                                        # start + >=4 pads + end
                    idx = torch.arange(i + 1, i + 5, device=input_ids_row.device)
                    out.append(hidden_states_row.index_select(0, idx))   # [4,H]
                i = j + 1 if j > i else i + 1
            else:
                i += 1
        return out

    def _v80_masked_field_recon(self, Zk, Y, w):
        """Masked global+residual recon of one object's field region. Zk:[1,4,H] raw dino hiddens,
        Y:[P,D] full DINO field, w:[P] soft mask weights. Direction-only (Z_dec) for stability."""
        import torch.nn.functional as _F
        dev = Y.device
        Zd = Zk.to(dev); Zd = Zd / (Zd.norm(dim=-1, keepdim=True) + 1e-6) * (Zd.size(-1) ** 0.5)
        pred = self.dino_field_decoder.decoder(Zd)[0]                # [P,D]
        wn = (w / (w.sum() + 1e-6)).unsqueeze(-1)                    # [P,1] normalized coverage
        mu = (wn * Y).sum(0, keepdim=True)                          # [1,D] masked global mean
        p_mu = (wn * pred).sum(0, keepdim=True)
        R, pR = Y - mu, pred - p_mu
        global_cos = _F.cosine_similarity(p_mu, mu, dim=-1).mean()
        rc = _F.cosine_similarity(pR, R, dim=-1)                    # [P]
        resid_cos = (w * rc).sum() / (w.sum() + 1e-6)               # mask-weighted residual cosine
        return 0.5 * (1.0 - global_cos) + 1.0 * (1.0 - resid_cos)

    def _v80_field_losses(self, input_ids_row, hidden_states_row, labels_row, image_path, masks_file=None,
                          block_idx: int = 0, with_object_dino: bool = True):
        """v80: reconstruct the DINOv2 field from the 4 gdino tokens (FULL field) + optional per-object
        dino masked-field recon (Δ2). Returns (dino_field_loss, gdino_field_loss, active).

        `block_idx` selects which gdino block supervises this image. It used to be hardwired to the
        first four <|gdino_pad|> positions in the sequence against images[0], so on a multi-image
        sample every block after the first had no teacher at all -- the model could satisfy the loss
        with one averaged field, which is what the probe saw (best-minus-second-best residual 0.023).
        """
        dev = hidden_states_row.device
        zero = hidden_states_row.new_zeros(())
        fld = self._load_dino_field(image_path)
        if os.environ.get("COMT_V80_DEBUG") and getattr(self, "_v80_dbg", 0) < 10:
            self._v80_dbg = getattr(self, "_v80_dbg", 0) + 1
            _gp = self.gdino_ids[1] if self.gdino_ids else None
            _n = int(_eq_pad(input_ids_row, _gp).sum()) if _gp is not None else -1
            print(f"[v80-dbg] imgp={str(image_path)[-40:]} field={'OK' if fld is not None else 'NONE'} gdino_pads={_n}", flush=True)
        if fld is None or self.gdino_field_decoder is None:
            return zero, zero, zero
        gh, gw, D = fld.shape
        _tmode = os.environ.get("COMT_V80_TARGET")
        if _tmode == "pool4x4":
            # coarsen the target field to a 4x4-pooled-then-upsampled version (production-aid test)
            _y = fld.to(dev).permute(2, 0, 1).unsqueeze(0)            # [1,D,gh,gw]
            _s = torch.nn.functional.adaptive_avg_pool2d(_y, (4, 4))
            _u = torch.nn.functional.interpolate(_s, size=(gh, gw), mode="nearest")
            target = _u.squeeze(0).permute(1, 2, 0).reshape(gh * gw, D).unsqueeze(0)  # [1,P,D]
        else:
            target = fld.reshape(gh * gw, D).to(dev).unsqueeze(0)      # [1,P,D]
        # SPATIAL-RESIDUAL loss: mean-center the field per image so 'predict the global mean at every
        # patch' (the cos~0.5 shortcut / per-sample-constant baseline) is no longer a valid solution.
        if os.environ.get("COMT_V80_SPATIAL_RESIDUAL"):
            target = target - target.mean(dim=1, keepdim=True)
        gdino_loss = zero
        active = zero
        # gdino-slot extraction. Default: the <|gdino_pad|> id (4 identical carriers). DISTINCT mode:
        # take the 4 positions BETWEEN <|gdino_start|> and <|gdino_end|> (robust to distinct pad ids
        # <|gdino_pad_1..4|>), so the ablation's 4 distinct learned slot tokens are read correctly.
        Z = None
        if (os.environ.get("COMT_V80_DISTINCT_PADS") or (self.gdino_ids and isinstance(self.gdino_ids[1], (tuple, list)))) and self.gdino_ids and self.gdino_ids[0] is not None:   # 2026-10-22 g16: a pad-id SET always uses the bracket path
            gstart_id, _, gend_id = self.gdino_ids
            sp = (input_ids_row == int(gstart_id)).nonzero(as_tuple=False).flatten()
            ep = (input_ids_row == int(gend_id)).nonzero(as_tuple=False).flatten()
            # 2026-10-22 g16: ALL K pads between the block_idx-th <|gdino_start|> and its <|gdino_end|> (K=16 for the
            # g16 data with <|gdino_pad_1..16|>, K=4 for the old data); the field decoder is K-agnostic.
            if int(sp.numel()) > int(block_idx):
                s0 = int(sp[int(block_idx)]); _after = ep[ep > s0]
                e0 = int(_after[0]) if int(_after.numel()) else -1
                if e0 - s0 >= 2:                                       # start + >=1 pad + end
                    idx = torch.arange(s0 + 1, e0, device=input_ids_row.device)
                    Z = hidden_states_row.index_select(0, idx).to(dev).unsqueeze(0)   # [1,K,H]
        else:
            gpad_id = self.gdino_ids[1] if self.gdino_ids else None
            if gpad_id is not None:
                gpos = (input_ids_row == int(gpad_id)).nonzero(as_tuple=False).flatten()
                _lo = 4 * int(block_idx)
                if int(gpos.numel()) >= _lo + 4:
                    Z = hidden_states_row.index_select(0, gpos[_lo:_lo + 4]).to(dev).unsqueeze(0)  # [1,4,H]
        if Z is not None:
            _dd = os.environ.get("COMT_V80_DUMP")
            if _dd:
                os.makedirs(_dd, exist_ok=True)
                _k = self._cache_key(image_path)
                _fp = os.path.join(_dd, _k + ".pt")
                if not os.path.exists(_fp):
                    torch.save({"Z": Z.detach().float().cpu(), "Y": target.detach().float().cpu(),
                                "gh": int(gh), "gw": int(gw), "img": str(image_path)}, _fp)
                    print(f"[v80-dump] wrote {_fp} Z{tuple(Z.shape)} Y{tuple(target.shape)}", flush=True)
            active = hidden_states_row.new_ones(())
            if True:
                # REVISED decomposed objective (user spec). target = global mean mu + spatial residual R.
                #   L = lam_g*(1-cos(mu_hat,mu)) + lam_r*(Huber(R*_hat,R*) + 0.25*(1-cos(R*_hat,R*)))
                #       + lam_p*InfoNCE_positional   ; R* = per-feature-std-standardized residual (stopgrad).
                # ALWAYS ON when v80_field_recon (this fn only runs then). The Z_dec unit-RMS stabilization
                # (below) is MANDATORY for real runs -- the old raw-Z path ran the residual stream to ~1e6.
                # COMT_V80_LOSSMODE overrides the loss rung (Exp6): rawcos | gc_rc | gc_rc_huber |
                # gc_rc_huber_pos | full. Real-run DEFAULT = gc_rc (best residcos 0.67, globalcos~1.0, simplest).
                import torch.nn.functional as _F
                mode = os.environ.get("COMT_V80_LOSSMODE") or getattr(self, "v80_loss_mode", None) or "gc_rc"
                lam_g, lam_r, lam_p, alpha = 0.5, 1.0, 0.1, 0.25
                # STABILITY: direction-only slot hiddens to the decoder (unit-RMS) -> loss invariant to
                # hidden magnitude, killing the norm-inflation runaway. Raw Z kept for slot diagnostics.
                Z_dec = Z / (Z.norm(dim=-1, keepdim=True) + 1e-6) * (Z.size(-1) ** 0.5)
                pred = self.gdino_field_decoder.decoder(Z_dec)       # [1,P,D]
                Y = target                                            # [1,P,D] raw field
                mu = Y.mean(dim=1, keepdim=True); R = Y - mu          # global + residual (raw)
                p_mu = pred.mean(dim=1, keepdim=True); p_R = pred - p_mu
                global_cos = _F.cosine_similarity(p_mu, mu, dim=-1).mean()
                # per-feature std (stopgrad, clamped away from near-zero-variance dims)
                sig = (R.pow(2).mean(dim=1, keepdim=True) + 1e-6).sqrt().detach()   # [1,1,D]
                sig = sig.clamp_min(0.05 * float(sig.mean()))
                if mode == "full":
                    Rs, pRs = R / sig, p_R / sig
                else:
                    Rs, pRs = R, p_R
                if mode == "rawcos":
                    gdino_loss = 1.0 - _F.cosine_similarity(pred, Y, dim=-1).mean()
                else:
                    res_cos = _F.cosine_similarity(pRs, Rs, dim=-1).mean()
                    if mode == "gc_rc":
                        L_res = 1.0 - res_cos
                    else:
                        L_res = _F.smooth_l1_loss(pRs, Rs, beta=1.0) + alpha * (1.0 - res_cos)
                    L = lam_g * (1.0 - global_cos) + lam_r * L_res
                    if mode in ("gc_rc_huber_pos", "full"):
                        rh = _F.normalize(pRs[0], dim=-1); rt = _F.normalize(Rs[0], dim=-1)   # [P,D]
                        Pn = rh.size(0); K = 32; tau = 0.1
                        pos = (rh * rt).sum(-1, keepdim=True)                          # [P,1]
                        nidx = torch.randint(0, Pn, (Pn, K), device=rh.device)
                        neg = torch.einsum('pd,pkd->pk', rh, rt[nidx])                 # [P,K]
                        logits = torch.cat([pos, neg], dim=1) / tau
                        L_pos = _F.cross_entropy(logits, torch.zeros(Pn, dtype=torch.long, device=rh.device))
                        L = L + lam_p * L_pos
                    gdino_loss = L
                # ---- TRACKING (no_grad): consistent RAW metrics across modes + slot geometry ----
                if os.environ.get("COMT_V80_LOG_SHUFFLE"):
                    with torch.no_grad():
                        full_cos = _F.cosine_similarity(pred, Y, dim=-1).mean()
                        rcos = _F.cosine_similarity(p_R, R, dim=-1).mean()            # PRIMARY: raw residual cosine
                        perm = torch.randperm(R.size(1), device=R.device)
                        shuf = _F.cosine_similarity(p_R, R.index_select(1, perm), dim=-1).mean()
                        h = Z[0]; hb = h.mean(0, keepdim=True); hc = h - hb           # [4,H] centered slots
                        rn = hc.norm(dim=1); residratio = float(rn.mean() / (hb.norm() + 1e-6))
                        hn = h / (h.norm(dim=1, keepdim=True) + 1e-6)
                        cc = hn @ hn.t(); off = cc[~torch.eye(4, dtype=torch.bool, device=cc.device)]
                        sv = torch.linalg.svdvals(hc); e = sv.pow(2) / sv.pow(2).sum().clamp_min(1e-9)
                        eff = float(torch.exp(-(e * (e + 1e-12).log()).sum()))       # participation ratio
                        line = (f"[v80-decomp] mode={mode} fullcos={float(full_cos):.4f} residcos={float(rcos):.4f} "
                                f"shufgap={float(rcos - shuf):.4f} globalcos={float(global_cos):.4f} "
                                f"slotcos={float(off.mean()):.4f} residratio={residratio:.4f} effrank={eff:.3f} "
                                f"sharednorm={float(hb.norm()):.1f}")
                        if os.environ.get("COMT_V80_SLOTABLATE"):
                            def _rc(Zin):
                                Zn = Zin / (Zin.norm(dim=-1, keepdim=True) + 1e-6) * (Zin.size(-1) ** 0.5)
                                pr = self.gdino_field_decoder.decoder(Zn); prR = pr - pr.mean(dim=1, keepdim=True)
                                rc = _F.cosine_similarity(prR, R, dim=-1).mean()
                                sg = rc - _F.cosine_similarity(prR, R.index_select(1, perm), dim=-1).mean()
                                return float(rc), float(sg)
                            z1r = Z[:, :1, :].expand(-1, 4, -1).contiguous()
                            z1o = torch.zeros_like(Z); z1o[:, 0, :] = Z[:, 0, :]
                            r4, g4 = _rc(Z); rr, gr = _rc(z1r); ro, go = _rc(z1o)
                            line += f" ab4={r4:.3f}/{g4:.3f} ab1rep={rr:.3f}/{gr:.3f} ab1only={ro:.3f}/{go:.3f}"
                        print(line, flush=True)
            else:
                gdino_loss = self.gdino_field_decoder(Z, target)
                # SPATIAL-SHUFFLE SENSITIVITY: recon loss vs a position-permuted target (no_grad). At
                # convergence, shuf>>real => the tokens encode real per-patch spatial layout; shuf~=real
                # => only a spatially-uniform (global-direction) prediction was learned.
                if os.environ.get("COMT_V80_LOG_SHUFFLE"):
                    with torch.no_grad():
                        perm = torch.randperm(target.size(1), device=target.device)
                        shuf = self.gdino_field_decoder(Z, target.index_select(1, perm))
                    print(f"[v80-shuf] real={float(gdino_loss):.4f} shuf={float(shuf):.4f}", flush=True)
        # ---- Δ2: per-object DINO masked-field reconstruction (shared field, mask-selected patches) ----
        dino_loss = zero
        if with_object_dino and getattr(self, "v80_dino_field_recon", False) and self.dino_field_decoder is not None:
            Yflat = fld.reshape(gh * gw, D).to(dev)                  # [P,D] shared field
            grids = self._load_object_masks_grid(masks_file, gh, gw)  # [Nm,gh,gw] or None
            pads = self._extract_dino_field_pads(input_ids_row, hidden_states_row)  # list [4,H]
            if grids is not None and len(pads) > 0 and int(grids.shape[0]) == len(pads):
                losses_k = []
                for k in range(len(pads)):
                    w = grids[k].reshape(gh * gw).to(dev)            # [P] soft coverage
                    if float(w.sum()) < 1e-3:
                        continue
                    losses_k.append(self._v80_masked_field_recon(pads[k].unsqueeze(0), Yflat, w))
                if losses_k:
                    dino_loss = torch.stack(losses_k).mean()
                    if os.environ.get("COMT_V80_DEBUG") and getattr(self, "_v80_dbg2", 0) < 6:
                        self._v80_dbg2 = getattr(self, "_v80_dbg2", 0) + 1
                        print(f"[v80-dino] objects={len(losses_k)} dino_masked_loss={float(dino_loss):.4f}", flush=True)
            # MEMTEST dump: save this sample's TRAINED tokens + field + masks for the real/foreign/constant
            # token-dependence analysis (COMT_V80_MEMDUMP=<dir>). One file per image (skip if exists).
            _md = os.environ.get("COMT_V80_MEMDUMP")
            if _md and grids is not None and len(pads) == int(grids.shape[0]) and len(pads) > 0:
                os.makedirs(_md, exist_ok=True)
                _fp = os.path.join(_md, self._cache_key(image_path) + ".pt")
                if not os.path.exists(_fp) and 'Z' in dir() and Z is not None:
                    # Also dump the decoder weights ONCE. Without them the dumped tokens live in
                    # model-hidden space (H=2560) while the field is DINOv2 space (D=1024), so any
                    # real/foreign/constant comparison done outside has to invent a mapping --
                    # truncating H to D gives numbers that measure nothing.
                    _dec_fp = os.path.join(_md, "_decoder.pt")
                    if not os.path.exists(_dec_fp):
                        try:
                            torch.save({"state_dict": {k: v.detach().float().cpu() for k, v in
                                                       self.dino_field_decoder.state_dict().items()}},
                                       _dec_fp)
                            print(f"[v80-memdump] wrote _decoder.pt", flush=True)
                        except Exception as _e:
                            print(f"[v80-memdump] decoder dump failed: {_e}", flush=True)
                    torch.save({"gdino_Z": Z.detach().float().cpu(),                 # [1,4,H]
                                "dino_pads": [p.detach().float().cpu() for p in pads],  # list [4,H]
                                "field": Yflat.detach().float().cpu(),                # [P,D]
                                "masks": grids.detach().float().cpu(),                # [Nm,gh,gw]
                                "img": str(image_path)}, _fp)
                    print(f"[v80-memdump] wrote {os.path.basename(_fp)} objs={len(pads)}", flush=True)
        return dino_loss, gdino_loss, active

    def _extract_gist_pads(self, input_ids_row, hidden_row, labels_row, ids):
        """Return the gist span's pad hidden states [n_pads, H], or None.

        ids = (start_id, pad_id, end_id). Mirrors the SAM span scan: response-membership is
        decided from the SPAN (start/end token, any interior label, or the token before the span),
        NOT from the pad's own label — the gist pads are masked out of CE (label=-100) like every
        anchor pad, so filtering on their own label would drop them entirely.
        """
        start_id, pad_id, end_id = (ids if ids is not None else (None, None, None))
        if pad_id is None:
            return None
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)

        seq_len = int(input_ids_row.size(0))
        # Fast path: no start/end tokens defined -> fall back to a scan gated on the surrounding text.
        if start_id is None or end_id is None:
            pos = _eq_pad(input_ids_row, pad_id).nonzero(as_tuple=False).flatten()
            if pos.numel() == 0:
                return None
            if valid_pos_mask_row is not None:
                lo = int(pos.min().item()); hi = int(pos.max().item())
                span_valid = bool(valid_pos_mask_row[max(0, lo - 1)].item()) or bool(
                    valid_pos_mask_row[min(seq_len - 1, hi + 1)].item()
                )
                if not span_valid:
                    return None
            return hidden_row.index_select(0, pos)

        selected: list[int] = []
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != start_id:
                pos += 1
                continue
            end_pos = pos + 1
            while end_pos < seq_len and int(input_ids_row[end_pos].item()) != end_id:
                end_pos += 1
            if end_pos >= seq_len:
                break
            span_valid = True
            if valid_pos_mask_row is not None:
                span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
                if not span_valid and end_pos > pos + 1:
                    span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
                if not span_valid and pos > 0:
                    span_valid = bool(valid_pos_mask_row[pos - 1].item())
            if span_valid:
                span_ids = input_ids_row[pos + 1 : end_pos]
                local = torch.nonzero(_eq_pad(span_ids, pad_id), as_tuple=False).flatten()
                if local.numel() > 0:
                    selected.extend((local + (pos + 1)).tolist())
            pos = end_pos + 1
        if not selected:
            return None
        idx = torch.as_tensor(selected, device=hidden_row.device, dtype=torch.long)
        return hidden_row.index_select(0, idx)                    # [n_pads, H]

    def _extract_gist_pads_per_block(self, input_ids_row, hidden_row, labels_row, ids) -> list:
        """Same scan as `_extract_gist_pads`, but one tensor per <start>..<end> span instead of
        every span's pads concatenated.

        Concatenating was harmless while every sample had exactly one image. On a multi-image
        sample it is the bug: the teacher is loaded for images[0] only and `_gist_pair` trims to
        min(n_pads, 4), so the first block gets image 0's supervision and every later block gets
        none -- the model was free to make one averaged field serve all the images, which is what
        the multi-image probe measured (best-minus-second-best residual 0.023).
        """
        start_id, pad_id, end_id = (ids if ids is not None else (None, None, None))
        if pad_id is None or start_id is None or end_id is None:
            pads = self._extract_gist_pads(input_ids_row, hidden_row, labels_row, ids)
            return [pads] if pads is not None else []
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)
        seq_len = int(input_ids_row.size(0))
        blocks: list = []
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != start_id:
                pos += 1
                continue
            end_pos = pos + 1
            while end_pos < seq_len and int(input_ids_row[end_pos].item()) != end_id:
                end_pos += 1
            if end_pos >= seq_len:
                break
            span_valid = True
            if valid_pos_mask_row is not None:
                span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
                if not span_valid and end_pos > pos + 1:
                    span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
                if not span_valid and pos > 0:
                    span_valid = bool(valid_pos_mask_row[pos - 1].item())
            if span_valid:
                span_ids = input_ids_row[pos + 1 : end_pos]
                local = torch.nonzero(_eq_pad(span_ids, pad_id), as_tuple=False).flatten()
                if local.numel() > 0:
                    idx = (local + (pos + 1)).to(hidden_row.device)
                    blocks.append(hidden_row.index_select(0, idx))
            pos = end_pos + 1
        return blocks

    def _resolve_sample_image_paths(self, imgref) -> list:
        """Every image path for one sample, in order. `images[i]` is a list for multi-image rows."""
        if imgref is None:
            return []
        if isinstance(imgref, (list, tuple)):
            return [p for p in imgref if isinstance(p, str)]
        return [imgref] if isinstance(imgref, str) else []

    def _gist_pair(self, head, pads, teacher):
        """Project gist pad hiddens -> [n,D] student; match to teacher [m,D] (cell-wise; trims to min)."""
        if head is None or pads is None or teacher is None:
            return None, None
        t = torch.as_tensor(teacher, device=pads.device, dtype=pads.dtype)     # [m,D]
        n = min(int(pads.shape[0]), int(t.shape[0]))
        if n == 0:
            return None, None
        stud = head(pads[:n].to(head.weight.dtype)).to(pads.dtype)             # [n,D]
        return stud, t[:n]

    def _apply_gist_losses(self, losses, gist_ds, gist_dt, gist_ps, gist_pt, zero,
                           gist_recon_pads=None, gist_recon_maps=None,
                           gist_da_pads=None, gist_da_tgts=None, gist_da_ids=None,
                           gist_lvl_pads=None, gist_lvl_fields=None, gist_lvl_maps=None,
                           gist_dpt_pads=None, gist_dpt_maps=None):
        """v50 GLOBAL-GIST losses. gdino is always InfoNCE. gdepth is InfoNCE (default) OR v63 depth
        RECONSTRUCTION (gdepth_head_mode='reconstruct'). Written into `losses` in place. MUST run on
        EVERY sample -- gist supervision is independent of whether the sample has SAM masks."""
        # ---- gdino: InfoNCE (unchanged) ----
        if self.enable_gist_head and self.gdino_aligner is not None and len(gist_ds) > 0:
            if os.environ.get("COMT_DUMP_GDINO"):
                import numpy as _np
                _dp = os.environ["COMT_DUMP_GDINO"]
                _ex = []
                if os.path.exists(_dp):
                    try: _ex = list(_np.load(_dp, allow_pickle=True)["items"])
                    except Exception: _ex = []
                for _si, _ti in zip(list(gist_ds), list(gist_dt)):
                    if len(_ex) >= 8: break
                    _ex.append({"stud": _si.detach().float().cpu().numpy(),
                                "teach": torch.as_tensor(_ti).detach().float().cpu().numpy()})
                _np.savez(_dp, items=_np.array(_ex, dtype=object))
            gl = self.gdino_aligner.align(gist_ds, gist_dt)
            losses["gist_dino_loss"] = gl if gl is not None else self._ddp_safe_zero_loss(zero)
            losses["gist_dino_active"] = zero + float(len(gist_ds))
        else:
            losses["gist_dino_loss"] = self._ddp_safe_zero_loss(zero)
            losses["gist_dino_active"] = zero.clone()
        # ---- gdepth: v64 da_native (per-level cross-image InfoNCE to pooled DepthAnything levels) ----
        if self.enable_gist_head and self._gdepth_use_da and self.gdepth_da_aligner is not None:
            # DDP-SAFE: the aligner's per-level all_gather is a COLLECTIVE -> every rank must enter it the
            # same number of times with the SAME shape, even on micro-batches with NO depth sample (else the
            # calling rank deadlocks waiting for the non-calling rank). This branch (mode==da_native) is a
            # static config, and the enclosing anchor-supervisor forward runs rank-uniformly every step, so
            # it is safe to add collectives here. We negotiate a rank-consistent batch size via
            # all_reduce(MAX), then pad each rank up to it with DUMMY rows (valid=False): dummies traverse the
            # all_gather so shapes match, but contribute zero loss and are never enqueued nor used as negatives.
            local_B = len(gist_da_pads)
            _ddp = dist is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
            if _ddp:
                _bt = torch.tensor([local_B], device=zero.device, dtype=torch.long)
                dist.all_reduce(_bt, op=dist.ReduceOp.MAX)
                global_B = int(_bt.item())
            else:
                global_B = local_B
            if global_B > 0:
                Hh = self.gdepth_head.weight.shape[1]
                pad_n = global_B - local_B
                pad_list = list(gist_da_pads) + [self.gdepth_head.weight.new_zeros((4, Hh)) for _ in range(pad_n)]
                pred = self.gdepth_head(torch.stack(pad_list, dim=0).to(self.gdepth_head.weight.dtype))  # [global_B,4,D]
                Dd = pred.size(-1)
                if local_B > 0:
                    tgt_real = torch.stack(gist_da_tgts, dim=0).to(pred.dtype)                            # [local_B,4,D]
                    ids_real = torch.as_tensor(gist_da_ids, device=pred.device, dtype=torch.long)
                else:
                    tgt_real = pred.new_zeros((0, 4, Dd)); ids_real = pred.new_zeros((0,), dtype=torch.long)
                if pad_n > 0:
                    tgt = torch.cat([tgt_real, pred.new_zeros((pad_n, 4, Dd))], 0)
                    ids = torch.cat([ids_real, torch.full((pad_n,), -1, device=pred.device, dtype=torch.long)], 0)
                else:
                    tgt = tgt_real; ids = ids_real
                valid = torch.zeros((global_B,), device=pred.device, dtype=torch.bool)
                valid[:local_B] = True
                dl, info = self.gdepth_da_aligner(pred, tgt, img_ids=ids, valid=valid)
                losses["gist_depth_da_loss"] = dl.detach()
                losses["gist_depth_loss"] = dl
                losses["gist_depth_active"] = zero + float(local_B)
                losses["gist_depth_neg"] = zero + float(sum(info["neg_per_level"]) / max(1, len(info["neg_per_level"])))
                losses["gist_depth_falseneg"] = zero + float(sum(info["false_neg_per_level"]))
                if local_B > 0 and os.environ.get("COMT_DUMP_GDA"):
                    import numpy as _np
                    _dp = os.environ["COMT_DUMP_GDA"]; _ex = []
                    if os.path.exists(_dp):
                        try: _ex = list(_np.load(_dp, allow_pickle=True)["items"])
                        except Exception: _ex = []
                    for _b in range(local_B):
                        if len(_ex) >= 64: break
                        _ex.append({"pred": pred[_b].detach().float().cpu().numpy(),
                                    "tgt": tgt[_b].detach().float().cpu().numpy(),
                                    "id": int(ids[_b].item()),
                                    "neg": info["neg_per_level"], "fneg": info["false_neg_per_level"]})
                    _np.savez(_dp, items=_np.array(_ex, dtype=object))
            else:
                _dummy = sum(p.sum() for p in self.gdepth_head.parameters()) * 0.0
                losses["gist_depth_loss"] = self._ddp_safe_zero_loss(zero) + _dummy
                losses["gist_depth_active"] = zero.clone()
        # ---- gdepth: reconstruct (v63) OR InfoNCE ----
        elif self.enable_gist_head and self.gdepth_head_mode == "reconstruct" and self.gdepth_recon_head is not None:
            if gist_recon_pads:
                terms = []
                for _pads, _map in zip(gist_recon_pads, gist_recon_maps):
                    _pred = self.gdepth_recon_head(_pads)                       # [32,32]
                    # DEBUG DUMP (env-gated): save predicted vs GT depth map from the REAL forward
                    if os.environ.get("COMT_DUMP_GDEPTH"):
                        import numpy as _np
                        _dp = os.environ["COMT_DUMP_GDEPTH"]
                        _existing = []
                        if os.path.exists(_dp):
                            try: _existing = list(_np.load(_dp, allow_pickle=True)["items"])
                            except Exception: _existing = []
                        if len(_existing) < 8:
                            _existing.append({"pred": _pred.detach().float().cpu().numpy(),
                                              "gt": _np.asarray(_map.detach().float().cpu().numpy())})
                            _np.savez(_dp, items=_np.array(_existing, dtype=object))
                    _l, _ = gdepth_reconstruction_loss(
                        _pred, _map,
                        rec_w=self.gdepth_rec_weight, grad_w=self.gdepth_grad_weight, rank_w=self.gdepth_rank_weight,
                        huber_delta=self.gdepth_huber_delta, rank_pairs=self.gdepth_rank_pairs,
                        rank_tau=self.gdepth_rank_tau, rank_margin=self.gdepth_rank_margin,
                    )
                    terms.append(_l)
                losses["gist_depth_loss"] = torch.stack(terms).mean()
                losses["gist_depth_active"] = zero + float(len(terms))
            else:
                # keep the recon head's params in the graph so DDP doesn't flag them unused
                _dummy = sum(p.sum() for p in self.gdepth_recon_head.parameters()) * 0.0
                losses["gist_depth_loss"] = self._ddp_safe_zero_loss(zero) + _dummy
                losses["gist_depth_active"] = zero.clone()
        # ---- gdepth: v83 dpt_recon (4 tokens -> patch fields -> FROZEN DPT decoder -> depth) ----
        if self.enable_gist_head and self._gdepth_use_dpt and self.gdepth_dpt_head is not None:
            if gist_dpt_pads:
                terms = [self.gdepth_dpt_head.loss(p_, m_) for p_, m_ in zip(gist_dpt_pads, gist_dpt_maps)]
                losses["gist_depth_loss"] = torch.stack(terms).mean()
                losses["gist_depth_active"] = zero + float(len(terms))
            else:
                _dummy = sum(p_.sum() for p_ in self.gdepth_dpt_head.parameters() if p_.requires_grad) * 0.0
                losses["gist_depth_loss"] = self._ddp_safe_zero_loss(zero) + _dummy
                losses["gist_depth_active"] = zero.clone()
        # ---- gdepth: v80 level_recon (token j -> DA level j -> dense response -> depth map) ----
        # In dual_da_level this is NOT an elif: both objectives run and their losses are summed.
        # da_native contains an all_gather, so it must stay rank-uniform -- it is evaluated first,
        # unconditionally, and this block only ADDS to whatever it wrote.
        if self.enable_gist_head and self._gdepth_use_level and self.gdepth_level_head is not None:
            # No collectives here (per-sample L1 + grad-match + ordinal ranking), so unlike da_native this
            # branch needs no rank-uniform batch negotiation -- only the reconstruct-style dummy-param
            # term so DDP does not flag the projectors unused on micro-batches with no depth sample.
            if gist_lvl_pads:
                terms = []
                for _pads, _fld, _map in zip(gist_lvl_pads, gist_lvl_fields, gist_lvl_maps):
                    _levels = [_fld[j] for j in range(int(_fld.shape[0]))]      # 4 x [gh,gw,D]
                    terms.append(self.gdepth_level_head.loss(_pads, _levels, _map))
                _lvl = torch.stack(terms).mean() * self.gdepth_level_loss_weight
                losses["gist_depth_level_loss"] = _lvl.detach()
                if self._gdepth_use_da and "gist_depth_loss" in losses:
                    losses["gist_depth_loss"] = losses["gist_depth_loss"] + _lvl
                else:
                    losses["gist_depth_loss"] = _lvl
                losses["gist_depth_active"] = zero + float(len(terms))
                if os.environ.get("COMT_DUMP_GDLVL"):
                    import numpy as _np
                    _dp = os.environ["COMT_DUMP_GDLVL"]; _ex = []
                    if os.path.exists(_dp):
                        try: _ex = list(_np.load(_dp, allow_pickle=True)["items"])
                        except Exception: _ex = []
                    if len(_ex) < 16:
                        with torch.no_grad():
                            _pr = self.gdepth_level_head.dense(gist_lvl_pads[0],
                                                               [gist_lvl_fields[0][j] for j in range(4)])
                            _rp = self.gdepth_level_head.report(gist_lvl_pads[0],
                                                                [gist_lvl_fields[0][j] for j in range(4)],
                                                                gist_lvl_maps[0])
                        _ex.append({"pred": _pr.float().cpu().numpy(),
                                    "gt": gist_lvl_maps[0].float().cpu().numpy(), "report": _rp})
                        _np.savez(_dp, items=_np.array(_ex, dtype=object))
            else:
                _dummy = sum(p.sum() for p in self.gdepth_level_head.parameters()) * 0.0
                if self._gdepth_use_da and "gist_depth_loss" in losses:
                    losses["gist_depth_loss"] = losses["gist_depth_loss"] + _dummy
                else:
                    losses["gist_depth_loss"] = self._ddp_safe_zero_loss(zero) + _dummy
                    losses["gist_depth_active"] = zero.clone()
        elif (self.enable_gist_head and self.gdepth_aligner is not None and len(gist_ps) > 0
              and not (self._gdepth_use_da or self._gdepth_use_level or self._gdepth_use_dpt)):
            gl = self.gdepth_aligner.align(gist_ps, gist_pt)
            losses["gist_depth_loss"] = gl if gl is not None else self._ddp_safe_zero_loss(zero)
            losses["gist_depth_active"] = zero + float(len(gist_ps))
        elif not (self._gdepth_use_da or self._gdepth_use_level or self._gdepth_use_dpt):
            losses["gist_depth_loss"] = self._ddp_safe_zero_loss(zero)
            losses["gist_depth_active"] = zero.clone()
        return losses

    def _extract_dino_slot_latents(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        labels_row: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """Pool each dedicated <|dino_start|>..<|dino_end|> span's pad hidden states -> [1, H] slot.

        Mirrors the SAM span scan (same response-only validity rules) so the k-th DINO slot
        corresponds to the k-th active SAM group (dataset emits DINO spans 1:1 after SAM spans).
        """
        if self.dino_start_token_id is None or self.dino_end_token_id is None or self.dino_pad_token_id is None:
            return []
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)

        seq_len = int(input_ids_row.size(0))
        slots: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != self.dino_start_token_id:
                pos += 1
                continue
            end_pos = pos + 1
            while end_pos < seq_len and int(input_ids_row[end_pos].item()) != self.dino_end_token_id:
                end_pos += 1
            if end_pos >= seq_len:
                break

            span_valid = True
            if valid_pos_mask_row is not None:
                span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
                if not span_valid and end_pos > pos + 1:
                    span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
                if not span_valid and pos > 0:
                    span_valid = bool(valid_pos_mask_row[pos - 1].item())
            if span_valid:
                span_ids = input_ids_row[pos + 1 : end_pos]
                local_pads = torch.nonzero(span_ids == self.dino_pad_token_id, as_tuple=False).flatten()
                if local_pads.numel() > 0:
                    pad_positions = local_pads + (pos + 1)
                    slots.append(hidden_states_row.index_select(0, pad_positions).float().mean(dim=0, keepdim=True))
            pos = end_pos + 1

        return slots

    def _object_depth_ranking_loss(self, pred_depths: torch.Tensor, teacher: list[float]) -> torch.Tensor:
        """Within-image pairwise margin ranking: for every pair (i,j) with teacher_i < teacher_j
        (i farther), enforce pred_i < pred_j by the margin. Scale/offset invariant -> optimizes
        depth ORDERING (front/behind), which is what the questions ask."""
        n = pred_depths.size(0)
        if n < 2:
            return pred_depths.new_zeros(())
        t = pred_depths.new_tensor(teacher)  # [n]
        pi = pred_depths.view(-1)
        diff_pred = pi.view(n, 1) - pi.view(1, n)      # pred_i - pred_j
        diff_teacher = t.view(n, 1) - t.view(1, n)      # teacher_i - teacher_j
        # pairs where teacher says i is CLOSER (t_i > t_j): want pred_i - pred_j >= margin
        closer = (diff_teacher > 0).float()
        losses = torch.relu(self.object_depth_margin - diff_pred) * closer
        denom = closer.sum().clamp_min(1.0)
        return losses.sum() / denom

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None,
        images,
        sam3_segment_prompts=None,
        sam3_precomputed_masks_file=None,
    ) -> dict[str, torch.Tensor]:
        zero = hidden_states.new_zeros(())
        pred_masks_list: list[torch.Tensor] = []
        gt_masks_list: list[torch.Tensor] = []
        sam_active = zero.clone()
        sam_quantizer_loss = zero.clone()
        sam_prompt_distill_loss = zero.clone()
        sam_quantizer_stats = self._zero_quantizer_stats(zero)
        quantizer_weight = 0.0
        prompt_distill_weight = 0.0
        object_depth_loss = zero.clone()
        object_depth_weight = 0.0
        dino_student_per_image: list[torch.Tensor] = []
        dino_teacher_per_image: list[torch.Tensor] = []
        gist_ds: list[torch.Tensor] = []  # global-DINO gist student/teacher
        gist_dt: list[torch.Tensor] = []
        gist_ps: list[torch.Tensor] = []  # global-depth gist student/teacher (infonce mode)
        gist_pt: list[torch.Tensor] = []
        gist_recon_pads: list[torch.Tensor] = []   # v63 reconstruct mode: raw <gdepth> pad hiddens [4,H]
        gist_recon_maps: list[torch.Tensor] = []   # v63 reconstruct mode: target depth map [32,32]
        gist_da_pads: list[torch.Tensor] = []      # v64 da_native: raw <gdepth> pad hiddens [4,H]
        gist_da_tgts: list[torch.Tensor] = []      # v64 da_native: pooled DepthAnything levels [4,1024]
        gist_da_ids: list[int] = []                # v64 da_native: STABLE per-image id (false-neg mask)
        gist_lvl_pads: list[torch.Tensor] = []     # v80 level_recon: raw <gdepth> pad hiddens [4,H]
        gist_lvl_fields: list[torch.Tensor] = []   # v80 level_recon: dense per-level DA field [4,gh,gw,D]
        gist_lvl_maps: list[torch.Tensor] = []     # v80 level_recon: target depth map [32,32]
        gist_dpt_pads: list[torch.Tensor] = []     # v83 dpt_recon: raw <gdepth> pad hiddens [4,H]
        gist_dpt_maps: list[torch.Tensor] = []     # v83 dpt_recon: target depth map [32,32]
        decode_sam_slot = getattr(self.backbones, "decode_sam3_with_visual_prompt_embeddings", None)
        if decode_sam_slot is None:
            decode_sam_slot = getattr(self.backbones, "decode_sam3_with_token_embeddings", None)
        if decode_sam_slot is None:
            raise AttributeError("SAM branch backbones must expose a SAM3 decode helper.")

        for sample_idx in range(int(input_ids.size(0))):
            sample_labels = labels[sample_idx] if labels is not None else None
            # v50 global-gist supervision: project gdino/gdepth pad hiddens, align to precomputed teachers.
            if self.enable_gist_head:
                _ir, _hr = input_ids[sample_idx], hidden_states[sample_idx]
                _imgref = images[sample_idx] if images is not None and sample_idx < len(images) else None
                _ipaths = self._resolve_sample_image_paths(_imgref)
                _ipath = _ipaths[0] if _ipaths else None
                _gd_t, _gp_t, _gm_t, _gda_t = self._load_global_gist(_ipath)
                # gdino: one block per image, paired in order. Single-image samples take the k=0
                # branch and behave exactly as before.
                _gd_blocks = self._extract_gist_pads_per_block(_ir, _hr, sample_labels, self.gdino_ids)
                for _k, _blk in enumerate(_gd_blocks):
                    if _k >= len(_ipaths):
                        # More blocks than images: no teacher exists for them. Supervising them
                        # against image 0 is what taught the averaged field in the first place.
                        break
                    _tk = _gd_t if _k == 0 else self._load_global_gist(_ipaths[_k])[0]
                    _s, _t = self._gist_pair(self.gdino_head, _blk, _tk)
                    if _s is not None:
                        gist_ds.append(_s); gist_dt.append(_t)
                if self._gdepth_use_da and self.gdepth_da_aligner is not None:
                    # v64: collect the 4 <gdepth> pad hiddens + pooled DepthAnything-level target + stable id.
                    _pads = self._extract_gist_pads(_ir, _hr, sample_labels, self.gdepth_ids)
                    if _pads is not None and _gda_t is not None and int(_pads.shape[0]) >= 4:
                        gist_da_pads.append(_pads[:4])
                        gist_da_tgts.append(torch.as_tensor(_gda_t, device=_hr.device))
                        gist_da_ids.append(int(hashlib.md5(str(_ipath).encode()).hexdigest()[:12], 16) % (2**31) if _ipath else 0)
                if self._gdepth_use_dpt and self.gdepth_dpt_head is not None:
                    # v83 needs ONLY the 4 hiddens + the [32,32] teacher map -- no dense field file.
                    _pads = self._extract_gist_pads(_ir, _hr, sample_labels, self.gdepth_ids)
                    if _pads is not None and _gm_t is not None and int(_pads.shape[0]) >= 4:
                        gist_dpt_pads.append(_pads[:4])
                        gist_dpt_maps.append(torch.as_tensor(_gm_t, device=_hr.device))
                if self._gdepth_use_level and self.gdepth_level_head is not None:
                    # v80: collect the raw 4 <gdepth> pad hiddens + the DENSE per-level DepthAnything
                    # field [4,gh,gw,D] + the [32,32] depth-map target. Token j supervises level j, so
                    # unlike da_native nothing is pooled and the 4 tokens cannot collapse onto one another.
                    _pads = self._extract_gist_pads(_ir, _hr, sample_labels, self.gdepth_ids)
                    _lf = self._load_gdepth_field(_ipath) if (_pads is not None and _gm_t is not None) else None
                    if _pads is not None and _gm_t is not None and _lf is not None and int(_pads.shape[0]) >= 4:
                        gist_lvl_pads.append(_pads[:4 * int(getattr(self, 'gdepth_tpl', 1) or 1)])
                        gist_lvl_fields.append(_lf.to(_hr.device))
                        gist_lvl_maps.append(torch.as_tensor(_gm_t, device=_hr.device))
                elif (self.gdepth_head_mode == "reconstruct" and self.gdepth_recon_head is not None
                      and not (self._gdepth_use_da or self._gdepth_use_level or self._gdepth_use_dpt)):
                    # v63: collect the raw 4 <gdepth> pad hiddens + the [32,32] depth-map target.
                    _pads = self._extract_gist_pads(_ir, _hr, sample_labels, self.gdepth_ids)
                    if _pads is not None and _gm_t is not None and int(_pads.shape[0]) >= 4:
                        gist_recon_pads.append(_pads[:4])
                        gist_recon_maps.append(torch.as_tensor(_gm_t, device=_hr.device))
                elif not (self._gdepth_use_da or self._gdepth_use_level or self._gdepth_use_dpt):
                    _s, _t = self._gist_pair(self.gdepth_head, self._extract_gist_pads(_ir, _hr, sample_labels, self.gdepth_ids), _gp_t)
                    if _s is not None:
                        gist_ps.append(_s); gist_pt.append(_t)
            sam_groups, active_prompt_indices, total_prompt_count = self.extract_sam_token_groups_and_prompt_indices(
                input_ids[sample_idx],
                hidden_states[sample_idx],
                sample_labels,
            )
            raw_sample_prompts = self._resolve_sample_prompts(sam3_segment_prompts, sample_idx)
            if len(raw_sample_prompts) == total_prompt_count:
                sample_prompts = [raw_sample_prompts[int(idx)] for idx in active_prompt_indices]
                precomputed_total_prompt_count = total_prompt_count
                precomputed_active_prompt_indices = active_prompt_indices
            elif len(raw_sample_prompts) == len(sam_groups):
                sample_prompts = raw_sample_prompts
                precomputed_total_prompt_count = len(sample_prompts)
                precomputed_active_prompt_indices = list(range(len(sample_prompts)))
            else:
                raise ValueError(
                    "SAM token group count must match segment prompt count for sample "
                    f"{sample_idx} after filtering inactive spans, got {len(sam_groups)} groups, "
                    f"{len(raw_sample_prompts)} raw prompts, "
                    f"{int(total_prompt_count)} valid anchor spans, and active prompt indices "
                    f"{list(map(int, active_prompt_indices))}."
                )

            if len(sam_groups) == 0:
                continue

            sample_images = []
            if images is not None and sample_idx < len(images):
                sample_images = self._load_sample_images(images[sample_idx])
            if len(sample_images) == 0:
                raise ValueError(f"SAM branch received token groups but no images for sample {sample_idx}.")

            sample_precomputed_groups = self._resolve_sample_precomputed_groups(sam3_precomputed_masks_file, sample_idx)
            sample_precomputed_groups = self._select_precomputed_groups_for_active_prompt_indices(
                sample_precomputed_groups,
                total_prompt_count=precomputed_total_prompt_count,
                active_prompt_indices=precomputed_active_prompt_indices,
            )
            if sample_precomputed_groups is not None and len(sample_precomputed_groups) != len(sample_prompts):
                raise ValueError(
                    f"Precomputed SAM group count must match segment prompt count for sample {sample_idx}, got "
                    f"{len(sample_precomputed_groups)} groups and {len(sample_prompts)} prompts."
                )
            image_state_cache: dict[int, object] = {}
            # Per-object depth: load teacher depths for this sample and align to the active groups.
            sample_pred_depths: list[torch.Tensor] = []
            sample_teacher_depths = None
            if self.enable_object_depth and sam3_precomputed_masks_file is not None and sample_idx < len(sam3_precomputed_masks_file):
                _td = self._load_object_depths(sam3_precomputed_masks_file[sample_idx])
                if _td is not None:
                    if len(_td) == precomputed_total_prompt_count:
                        sample_teacher_depths = [_td[int(i)] for i in precomputed_active_prompt_indices]
                    elif len(_td) == len(sam_groups):
                        sample_teacher_depths = list(_td)
            # Per-object DINO: teacher features aligned to the active groups.
            sample_pred_dinos: list[torch.Tensor] = []
            sample_teacher_dinos = None
            sample_dino_slots: list[torch.Tensor] | None = None
            if self.enable_dino_head and sam3_precomputed_masks_file is not None and sample_idx < len(sam3_precomputed_masks_file):
                _tf = self._load_object_dinos(sam3_precomputed_masks_file[sample_idx])
                if _tf is not None:
                    if _tf.shape[0] == precomputed_total_prompt_count:
                        sample_teacher_dinos = _tf[[int(i) for i in precomputed_active_prompt_indices]]
                    elif _tf.shape[0] == len(sam_groups):
                        sample_teacher_dinos = _tf
                if sample_teacher_dinos is not None and self.dino_use_dedicated_span:
                    # Approach A: pool each object's dedicated <|dino_pad|> span. Spans are emitted
                    # 1:1 after SAM spans; if truncation broke the pairing, skip DINO for the sample.
                    sample_dino_slots = self._extract_dino_slot_latents(
                        input_ids[sample_idx], hidden_states[sample_idx], sample_labels
                    )
                    if len(sample_dino_slots) != len(sam_groups):
                        sample_teacher_dinos = None
                        sample_dino_slots = None
            for group_idx, (group_hidden_states, text_prompt) in enumerate(zip(sam_groups, sample_prompts, strict=True)):
                
                if len(sample_images) == 1:
                    image_idx = 0
                else:
                    _gii = self._group_image_indices.get(
                        self._normalize_precomputed_mask_file_entry(
                            sam3_precomputed_masks_file[sample_idx]
                            if sam3_precomputed_masks_file is not None and sample_idx < len(sam3_precomputed_masks_file)
                            else None
                        )
                    )
                    # Fall back to the positional guess only when the pack predates the field.
                    if _gii is not None and group_idx < len(_gii):
                        image_idx = min(int(_gii[group_idx]), len(sample_images) - 1)
                    else:
                        image_idx = min(group_idx, len(sample_images) - 1)
                image = sample_images[image_idx]
                if image_idx not in image_state_cache:
                    image_state_cache[image_idx] = self.backbones.get_sam3_image_state(image)

                slot_latent = self.build_sam_slot_latent(group_hidden_states)
                if self.enable_object_depth and self.object_depth_head is not None and sample_teacher_depths is not None:
                    # predict from the pooled object hidden (pre-adapt) -> gradient shapes the LM hidden
                    sample_pred_depths.append(
                        self.object_depth_head(slot_latent.to(self.object_depth_head.weight.dtype)).reshape(1)
                    )
                if self.enable_dino_head and self.dino_head is not None and sample_teacher_dinos is not None:
                    # predict this object's DINO descriptor (pre-adapt) so the gradient shapes the
                    # LM hidden state that injection later carries. Source latent: the object's
                    # dedicated DINO slot (Approach A) or the shared SAM slot (Approach B).
                    _dino_src = sample_dino_slots[group_idx] if sample_dino_slots is not None else slot_latent
                    sample_pred_dinos.append(
                        self.dino_head(_dino_src.to(self.dino_head.weight.dtype)).reshape(1, -1)
                    )
                pre_adapt_slot_latent = slot_latent.detach()
                slot_latent, slot_quantizer_loss, slot_quantizer_stats = self.adapt_sam_slot_latent(slot_latent)
                slot_prompt_embed = self.project_sam_slot(slot_latent)
                # Distill in hidden space: gradient reaches adapter but not projector.
                # Computing in projection space sends conflicting gradients to the projector
                # (distill vs mask prediction), which causes MSE explosion and SAMDice to stall.
                # Shape guard: non-residual VQ outputs bottleneck_dim, not hidden_size,
                # so distill MSE is undefined. Zero it out when shapes differ.
                if slot_latent.shape == pre_adapt_slot_latent.shape:
                    slot_prompt_distill_loss = F.mse_loss(slot_latent, pre_adapt_slot_latent)
                else:
                    slot_prompt_distill_loss = slot_latent.new_zeros(())
                pred_masks = decode_sam_slot(
                    image_state_cache[image_idx],
                    # One contiguous SAM group represents one ordered mask slot.
                    # Decode now consumes a single prompt embedding for that slot,
                    # so the visual-prompt shape is [1, 1, 256].
                    slot_prompt_embed.unsqueeze(1),
                )
                pred_masks = _normalize_pred_mask_tensor(pred_masks, device=slot_prompt_embed.device)
                
                # DEBUG BREAKPOINT (inactive):
                # Uncomment only if you want to stop after branch decode returns.
                # import ipdb; ipdb.set_trace()  # --- IGNORE ---

                precomputed_group = None
                if sample_precomputed_groups is not None:
                    precomputed_group = sample_precomputed_groups[group_idx]
                gt_masks = self.get_sam_gt_masks(
                    image,
                    text_prompt,
                    precomputed_group=precomputed_group,
                    device=slot_prompt_embed.device,
                )

                # Do not globally resort predictions across expanded prompt slots here.
                # The dataset may already expand prompts per mask slot
                # (for example ["furniture"] * 6 + ["woman"]), and precomputed
                # groups are aligned to that prompt-major order before this loop.
                # Re-sorting inside or across slots would silently hide ordering bugs.
                if int(pred_masks.size(0)) != int(gt_masks.size(0)):
                    raise ValueError(
                        f"Ordered SAM supervision requires equal prediction and GT counts for sample {sample_idx}, "
                        f"group {group_idx}: pred={int(pred_masks.size(0))}, gt={int(gt_masks.size(0))}."
                    )

                pred_masks_list.append(pred_masks)
                gt_masks_list.append(gt_masks)
                if os.environ.get("COMT_DUMP_SAM"):
                    import numpy as _np
                    _dp = os.environ["COMT_DUMP_SAM"]
                    _ex = []
                    if os.path.exists(_dp):
                        try: _ex = list(_np.load(_dp, allow_pickle=True)["items"])
                        except Exception: _ex = []
                    if len(_ex) < 8:
                        _ex.append({"pred": pred_masks.detach().float().sigmoid().cpu().numpy(),
                                    "gt": gt_masks.detach().float().cpu().numpy()})
                        _np.savez(_dp, items=_np.array(_ex, dtype=object))
                sam_quantizer_loss = sam_quantizer_loss + slot_quantizer_loss
                sam_prompt_distill_loss = sam_prompt_distill_loss + slot_prompt_distill_loss
                for key in sam_quantizer_stats:
                    sam_quantizer_stats[key] = sam_quantizer_stats[key] + slot_quantizer_stats[key]
                quantizer_weight += 1.0
                prompt_distill_weight += 1.0

            if self.enable_object_depth and sample_teacher_depths is not None and len(sample_pred_depths) >= 2:
                if len(sample_pred_depths) != len(sample_teacher_depths):
                    raise ValueError(
                        f"object-depth misalignment sample {sample_idx}: {len(sample_pred_depths)} preds vs "
                        f"{len(sample_teacher_depths)} teacher depths (1per_mask expects 1:1)."
                    )
                preds = torch.cat(sample_pred_depths, dim=0)  # [n]
                object_depth_loss = object_depth_loss + self._object_depth_ranking_loss(preds, sample_teacher_depths)
                object_depth_weight += 1.0

            if self.enable_dino_head and sample_teacher_dinos is not None and len(sample_pred_dinos) >= 1:
                if len(sample_pred_dinos) != int(sample_teacher_dinos.shape[0]):
                    raise ValueError(
                        f"object-dino misalignment sample {sample_idx}: {len(sample_pred_dinos)} preds vs "
                        f"{int(sample_teacher_dinos.shape[0])} teacher dinos (1per_mask expects 1:1)."
                    )
                stud = torch.cat(sample_pred_dinos, dim=0)  # [n, D] (grad)
                teach = torch.as_tensor(sample_teacher_dinos, device=stud.device, dtype=torch.float32)  # [n, D]
                dino_student_per_image.append(stud)
                dino_teacher_per_image.append(teach)
                if os.environ.get("COMT_DUMP_DINO"):
                    import numpy as _np
                    _dp = os.environ["COMT_DUMP_DINO"]
                    _ex = []
                    if os.path.exists(_dp):
                        try: _ex = list(_np.load(_dp, allow_pickle=True)["items"])
                        except Exception: _ex = []
                    if len(_ex) < 8:
                        _ex.append({"stud": stud.detach().float().cpu().numpy(),
                                    "teach": teach.detach().float().cpu().numpy()})
                        _np.savez(_dp, items=_np.array(_ex, dtype=object))

            sam_active = sam_active + 1.0

        if len(pred_masks_list) == 0:
            zero_loss = self._ddp_safe_zero_loss(zero)
            output = {
                "sam_bce_loss": zero_loss.clone(),
                "sam_dice_loss": zero_loss.clone(),
                "sam_alignment_loss": zero_loss.clone(),
                "sam_quantizer_loss": zero_loss.clone(),
                "sam_prompt_distill_loss": zero_loss.clone(),
                "sam_active": zero.clone(),
                "object_depth_loss": zero_loss.clone(),
                "object_depth_active": zero.clone(),
                "dino_loss": zero_loss.clone(),
                "dino_active": zero.clone(),
            }
            _el, _en = self.empty_span_null_loss(
                self.collect_empty_span_latents(input_ids, hidden_states, labels), zero)
            output["sam_empty_loss"] = _el
            output["sam_empty_active"] = _en
            output.update(self._zero_quantizer_stats(zero_loss))
            # Global-gist supervision is independent of SAM masks: run it even with no masks so
            # gist-only (non-grounded) samples still supervise <gdino>/<gdepth>.
            self._apply_gist_losses(output, gist_ds, gist_dt, gist_ps, gist_pt, zero, gist_recon_pads, gist_recon_maps, gist_da_pads, gist_da_tgts, gist_da_ids,
                                 gist_lvl_pads, gist_lvl_fields, gist_lvl_maps,
                                 gist_dpt_pads, gist_dpt_maps)
            self._apply_v80_field_losses(output, input_ids, hidden_states, labels, images, sam3_precomputed_masks_file, zero)
            return output

        losses = compute_sam_alignment_loss(
            pred_masks_list=pred_masks_list,
            gt_masks_list=gt_masks_list,
            bce_weight=self.bce_weight,
            dice_weight=self.dice_weight,
        )
        losses["sam_quantizer_loss"] = sam_quantizer_loss / max(1.0, quantizer_weight)
        losses["sam_prompt_distill_loss"] = sam_prompt_distill_loss / max(1.0, prompt_distill_weight)
        for key, value in sam_quantizer_stats.items():
            losses[key] = value / max(1.0, quantizer_weight)
        losses["sam_active"] = sam_active
        # Empty spans never reach the decoder -- there is no mask to predict -- so their only
        # supervision is this pull toward the null latent.
        _el, _en = self.empty_span_null_loss(
            self.collect_empty_span_latents(input_ids, hidden_states, labels), zero)
        losses["sam_empty_loss"] = _el
        losses["sam_empty_active"] = _en
        losses["object_depth_loss"] = object_depth_loss / max(1.0, object_depth_weight)
        losses["object_depth_active"] = zero + object_depth_weight
        if self.enable_dino_head and len(dino_student_per_image) > 0:
            dino_loss = self.dino_aligner.align(dino_student_per_image, dino_teacher_per_image)
            if dino_loss is None:
                dino_loss = self._ddp_safe_zero_loss(zero)
            losses["dino_loss"] = dino_loss
            losses["dino_active"] = zero + float(len(dino_student_per_image))
        else:
            losses["dino_loss"] = self._ddp_safe_zero_loss(zero)
            losses["dino_active"] = zero.clone()
        self._apply_gist_losses(losses, gist_ds, gist_dt, gist_ps, gist_pt, zero, gist_recon_pads, gist_recon_maps, gist_da_pads, gist_da_tgts, gist_da_ids,
                                 gist_lvl_pads, gist_lvl_fields, gist_lvl_maps,
                                 gist_dpt_pads, gist_dpt_maps)
        self._apply_v80_field_losses(losses, input_ids, hidden_states, labels, images, sam3_precomputed_masks_file, zero)
        return losses


__all__ = [
    "DEFAULT_IGNORE_INDEX",
    "SAM_END_TOKEN",
    "SAM_PAD_TOKEN",
    "SAM_START_TOKEN",
    "SamBranch",
    "normalize_segment_prompts",
    "sort_mask_tensor_left_to_right",
    "sort_masks_left_to_right",
]
