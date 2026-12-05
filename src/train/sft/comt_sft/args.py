"""CoMT fine-tuning arguments.

CoMTArguments was defined in llamafactory/hparams/finetuning_args.py and is moved here; the options of
retired variants were removed (src/train/sft/VENDORED.md). FinetuningArguments still inherits it. _comt_post_init holds the CoMT checks that ended
FinetuningArguments.__post_init__; __post_init__ now calls it at the same point.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CoMTArguments:

    enable_anchor_tokens: bool = False
    anchor_model_id: Optional[str] = None
    anchor_loss_weight: float = 0.0
    anchor_sam_weight: float = field(
        default=1.0,
        metadata={"help": "Relative weight for SAM anchor branch loss."},
    )
    ce_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Global multiplier applied to language-model CE loss."},
    )
    sam_empty_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "Weight on the cosine pull of every <|sam_empty|>-closed span's pooled latent "
                "toward a shared learned null vector. Those spans have no mask, so the decoder loss "
                "never reaches them; this is their only grounding signal. 0 disables it. NOTE: "
                "unrelated to `train_on_empty_anchor_tokens_only`, where \"empty\" means the pad "
                "placeholders inside any anchor span."
            )
        },
    )
    train_on_empty_anchor_tokens_only: bool = field(
        default=False,
        metadata={
            "help": (
                "If true, language-model CE ignores non-empty SAM/depth spans and only keeps "
                "empty anchor spans trainable."
            )
        },
    )
    sam_bce_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Multiplier applied to the SAM BCE alignment loss term."},
    )
    sam_dice_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Multiplier applied to the SAM Dice alignment loss term."},
    )
    enable_object_depth: bool = field(
        default=False,
        metadata={"help": "Per-object depth head on SAM slot latents: predict each object's relative depth (rank-normalized DepthAnything, pooled per SAM mask), trained with a within-image pairwise ranking loss. Localized depth supervision (no global-teacher blur)."},
    )
    object_depth_weight: float = field(
        default=0.3,
        metadata={"help": "Weight of the per-object depth ranking loss."},
    )
    object_depth_margin: float = field(
        default=0.1,
        metadata={"help": "Margin for the pairwise depth-ordering ranking loss (predicted closer−farther should exceed this)."},
    )
    object_depth_masks_dir: str = field(
        default="",  # set in the config
        metadata={"help": "Dir with precomputed per-object depth .npz (object_depths[N], same basenames as the SAM mask files)."},
    )
    enable_dino_head: bool = field(
        default=False,
        metadata={"help": "Approach B: per-object DINOv2 head on the SAM slot latent. Predicts each object's DINOv2 descriptor (mask-pooled), aligned by within-image InfoNCE (sibling negatives + MoCo queue + EMA centering -> collapse-guarded). Tests DINO on the shared SAM slot."},
    )
    anchor_dino_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the per-object DINO alignment (InfoNCE) loss. 0 disables. Applies to both the SAM-slot head (Approach B) and the dedicated DINO branch (Approach A)."},
    )
    dino_masks_dir: str = field(
        default="",  # set in the config
        metadata={"help": "Dir with precomputed per-object DINOv2 .npz (object_dino[N, D], same basenames as the SAM mask files)."},
    )
    enable_gist_head: bool = field(
        default=False,
        metadata={"help": "enable the GLOBAL-gist heads (<gdino>/<gdepth> pads) aligned to precomputed 2x2-pooled DINOv2/depth teachers."},
    )
    global_gist_dir: str = field(
        default="",  # set in the config
        metadata={"help": "Dir with precomputed global-gist .npz (gdino[4,D], gdepth[4,D]), keyed by md5(image)[:16]."},
    )
    cache_key_root: str = field(
        default="",
        metadata={"help": "Root the per-image caches (global_gist_dir, dino_field_dir, gdepth_field_dir) are keyed from: "
                          "key = md5(path of the image relative to this root)[:16], so the caches do not depend on where "
                          "the data is mounted (the released data is keyed from its top directory). Empty = md5 of the "
                          "image path string as given (the keys of the original host)."},
    )
    anchor_gist_dino_weight: float = field(
        default=0.0,
        metadata={"help": "weight of the global <gdino> InfoNCE loss. 0 disables."},
    )
    anchor_gist_depth_weight: float = field(
        default=0.0,
        metadata={"help": "weight of the global <gdepth> loss (InfoNCE or reconstruction). 0 disables."},
    )
    gdepth_head_mode: str = field(
        default="infonce",
        metadata={"help": "global-depth head: 'infonce' (default, DINO-on-depth align) | 'reconstruct' (32x32 recon) | 'da_native' (per-level cross-image InfoNCE to pooled DepthAnything levels) | 'level_recon' (per-level dense reconstruction; the setting of configs/comt_sft.yaml) | 'dpt_recon' (frozen DPT decoder) | 'dual_da_level' (da_native + level_recon)."},
    )
    # --- da_native (DepthAnything-native per-level cross-image InfoNCE; reads `gdepth_da` [4,1024] targets) ---
    gdepth_da_tau: float = field(default=0.07, metadata={"help": "da_native InfoNCE temperature."})
    gdepth_da_queue: int = field(default=4096, metadata={"help": "da_native per-level queue size (4 separate level queues)."})
    gdepth_da_exclude_same_image: bool = field(default=True, metadata={"help": "da_native: mask other occurrences of the SAME image in negatives (false-negative guard)."})
    # --- rich-target FIELD RECONSTRUCTION from the 4-token bottleneck (replaces pooled/InfoNCE targets) ---
    field_recon: bool = field(default=False, metadata={"help": "reconstruct the FULL DINOv2 patch field from the 4 dino/gdino tokens via a shallow LatentFieldDecoder. Overrides the InfoNCE dino/gdino losses when true."})
    dino_field_dir: str = field(default="", metadata={"help": "dir of per-image full DINOv2 fields (scripts/build_sft_caches.py: <key>.npz {field[gh,gw,D] fp16, grid}). Shared by dino (mask-selected) + gdino (full)."})
    field_decoder_d_model: int = field(default=256, metadata={"help": "LatentFieldDecoder width (keep small — the tokens are the bottleneck)."})
    field_decoder_layers: int = field(default=2, metadata={"help": "LatentFieldDecoder cross-attn layers (keep shallow, 1-2)."})
    dino_field_loss_weight: float = field(default=1.0, metadata={"help": "object (dino) field-recon loss weight."})
    gdino_field_loss_weight: float = field(default=1.0, metadata={"help": "global (gdino) field-recon loss weight."})
    gdepth_tokens_per_level: int = field(
        default=1,
        metadata={"help": (
            "level_recon: how many <|gdepth_pad|> tokens feed EACH DepthAnything level. 1 (default) "
            "= a rank-1 cosine response per level; 2 needs 8 gdepth pads in the data and makes "
            "each level's response a sum of two cosine fields, widening the 4-token depth channel."
        )},
    )
    gdepth_level_loss_weight: float = field(default=1.0, metadata={"help": "gdepth level-wise dense-recon loss weight (gdepth_head_mode='level_recon')."})
    gdepth_field_dir: str = field(default="", metadata={"help": "level_recon: dir of per-image DENSE per-level DepthAnything fields (scripts/build_sft_caches.py: <key>.npz {field[4,gh,gw,D] fp16, grid, levels}). Required by gdepth_head_mode='level_recon'."})
    field_loss_mode: str = field(default="gc_rc", metadata={"help": "gdino field-recon loss terms: rawcos | gc_rc (default) | gc_rc_huber | gc_rc_huber_pos | full (+featstd)."})
    dino_field_recon: bool = field(default=False, metadata={"help": "per-object DINO masked-field reconstruction — reconstruct each object's SAM-mask-selected patches of the SHARED DINO field from its 4 <|dino_pad|> hiddens."})
    gdepth_recon_mlp_hidden: int = field(default=512, metadata={"help": "recon head shared-MLP hidden dim."})
    gdepth_recon_use_conv: bool = field(default=True, metadata={"help": "recon head: 3x3 conv to smooth quadrant seams."})
    gdepth_rec_weight: float = field(default=1.0, metadata={"help": "recon: Huber weight lambda_rec."})
    gdepth_grad_weight: float = field(default=0.5, metadata={"help": "recon: gradient-matching weight lambda_grad."})
    gdepth_rank_weight: float = field(default=0.1, metadata={"help": "recon: ranking weight lambda_rank."})
    gdepth_huber_delta: float = field(default=0.1, metadata={"help": "recon: Huber delta on [0,1] depth."})
    gdepth_rank_pairs: int = field(default=1024, metadata={"help": "recon: sampled pixel pairs for ranking."})
    gdepth_rank_tau: float = field(default=0.03, metadata={"help": "recon: skip ranking pairs with |dt|<tau (ambiguous)."})
    gdepth_rank_margin: float = field(default=0.0, metadata={"help": "recon: ranking hinge margin."})
    dino_feature_dim: int = field(
        default=1024,
        metadata={"help": "DINOv2 teacher feature dim (ViT-L/14 = 1024, ViT-g/14 = 1536)."},
    )
    dino_tau: float = field(
        default=0.07,
        metadata={"help": "Temperature for the per-object DINO InfoNCE."},
    )
    dino_queue_size: int = field(
        default=4096,
        metadata={"help": "MoCo-style FIFO queue size of teacher DINO features (extra negatives for single-object images)."},
    )
    dino_center_ema: bool = field(
        default=True,
        metadata={"help": "Subtract a running EMA mean from DINO features before normalizing (whitens the shared cone direction; the depth-collapse fix's key lever)."},
    )
    dino_center_momentum: float = field(
        default=0.99,
        metadata={"help": "Momentum for the DINO EMA feature-centering mean."},
    )
    sam_mask_resolution: int = field(
        default=256,
        metadata={"help": "Dynamic-resolution training: resolution (px, square) at which SAM masks are supervised AND the SAM3 teacher image is encoded. Default 256 (legacy). Raise (e.g. 512) with high-res re-objected masks (sam3_1per_mask_hires) for sharper boundary + feature supervision."},
    )
    enable_pointer_head: bool = field(
        default=False,
        metadata={
            "help": (
                "pointer-reference head: dot-product between each <point> token's hidden "
                "state and prior SAM anchor span hiddens, CE-supervised by v49_pointer_tag_idx."
            )
        },
    )
    pointer_loss_weight: float = field(
        default=0.1,
        metadata={"help": "Weight of the pointer-reference CE loss (enable_pointer_head)."},
    )
    pointer_head_dim: int = field(
        default=256,
        metadata={"help": "Projection dim of the pointer-reference head."},
    )
    pointer_projection: bool = field(
        default=False,
        metadata={
            "help": (
                "replace the PointerHead classification with a PointerProjector that "
                "regresses each <point> hidden -> its target SAM span's MEAN pad hidden (cosine, "
                "detached teacher). Teacher-forced single <point> token, no <point_pad> carriers, "
                "no re-injection. Requires enable_pointer_head=true (gates pointer_targets)."
            )
        },
    )
    pointer_projector_hidden: int = field(
        default=0,
        metadata={"help": "Hidden width of the PointerProjector MLP (0 = model hidden_size)."},
    )
    pointer_token: str = field(
        default="<point>",
        metadata={"help": "Literal pointer token (must be in add_tokens)."},
    )
    enable_bottleneck_mask: bool = field(
        default=False,
        metadata={
            "help": (
                "hard attention-topology bottleneck: build a 4D additive mask so reasoning/answer TEXT "
                "tokens CANNOT attend to raw image tokens — only the gist (<gdino>/<gdepth>) and glimpse "
                "(sam/dino/depth pad) tokens may read the image. Grounding causal by construction. Requires "
                "SDPA/eager attention (not flash)."
            )
        },
    )
    bottleneck_gist_tokens: str = field(
        default="<|gdino_pad|>,<|gdepth_pad|>",
        metadata={"help": "Comma-separated GIST pad tokens allowed to read image tokens under the bottleneck mask."},
    )
    bottleneck_prob: float = field(
        default=1.0,
        metadata={"help": "fraction of samples (per batch, Bernoulli) that get the bottleneck mask; the rest get plain causal (full image attention). 1.0 = all samples; 0.5 = half bottlenecked / half normal."},
    )
    sam3_max_masks_per_object: int = field(
        default=8,
        metadata={
            "help": (
                "Hard upper bound of SAM3 masks retained for each grounded object. "
                "Applies to both dataset-side SAM token count normalization and SAM3 GT mask construction."
            )
        },
    )
    sam_precomputed_masks_required: bool = field(
        default=False,
        metadata={
            "help": (
                "If true, require `sam3_precomputed_masks_file` for all supervised SAM segment prompts. "
                "Missing/invalid precomputed masks will raise instead of falling back to online SAM3 GT decode."
            )
        },
    )
    sam_allow_zero_tokens: bool = field(
        default=False,
        metadata={
            "help": (
                "Allow exact SAM token count to be zero for a segment group "
                "(emit `<|sam_start|><|sam_end|>` with no `<|sam_pad|>`). "
                "Recommended with offline precomputed SAM masks."
            )
        },
    )
    sam_anchor_unit_span_per_mask: bool = field(
        default=True,
        metadata={
            "help": (
                "When enabled, each SAM mask slot is serialized as one complete SAM unit "
                "`<|sam_start|><|sam_pad|>...<|sam_end|>`, repeated per exact SAM mask count "
                "(instead of packing multiple masks inside one SAM span)."
            )
        },
    )
    sam_tokens_per_mask: int = field(
        default=4,
        metadata={
            "help": (
                "Number of `<|sam_pad|>` tokens used to represent one SAM mask when "
                "`sam_anchor_unit_span_per_mask=true`. For example, `4` serializes one mask as "
                "`<|sam_start|><|sam_pad|><|sam_pad|><|sam_pad|><|sam_pad|><|sam_end|>`."
            )
        },
    )
    sam_alignment_check: bool = field(
        default=True,
        metadata={
            "help": (
                "Enable dataset-side checker for SAM token alignment: "
                "validate SAM span count/length against segment prompts and segment positions."
            )
        },
    )
    sam_alignment_check_strict: bool = field(
        default=True,
        metadata={
            "help": "If true, SAM alignment checker raises on mismatch; otherwise only prints warnings.",
        },
    )
    sam_drop_extra_anchor_groups: bool = field(
        default=True,
        metadata={
            "help": (
                "Dataset-side sanitation: if assistant SAM group count exceeds segment-prompt count, "
                "drop extra SAM groups before tokenization."
            )
        },
    )
    sam_drop_extra_anchor_groups_warn_limit: int = field(
        default=50,
        metadata={
            "help": "Maximum number of warning lines printed for dropped extra SAM anchor groups.",
        },
    )
    sam_anchor_use_response_only: bool = field(
        default=True,
        metadata={
            "help": (
                "Use assistant-label positions only when extracting SAM token groups in training "
                "(avoids user-side `<segment>` tokens interfering with SAM supervision alignment)."
            )
        },
    )
    sam_dynamic_min_tokens: int = field(
        default=1,
        metadata={"help": "Minimum SAM token count per image when dynamic SAM tokens are enabled."},
    )
    sam_dynamic_max_tokens: int = field(
        default=32,
        metadata={
            "help": (
                "Upper bound for dynamic SAM token estimation. "
                "Used as a dataset-side estimation cap when exact per-object counts are missing."
            )
        },
    )
    sam3_teacher_bf16: bool = field(
        default=False,
        metadata={
            "help": (
                "Run the frozen SAM3 teacher in bf16 when supported. "
                "This reduces anchor-branch memory usage at the cost of possible numerical drift."
            )
        },
    )
    def _comt_post_init(self) -> None:
        r"""CoMT argument checks and normalization (called at the end of FinetuningArguments.__post_init__)."""
        if self.anchor_model_id:
            if isinstance(self.anchor_model_id, str):
                anchor_ids = [item.strip().lower() for item in self.anchor_model_id.split(",") if item.strip()]
            elif isinstance(self.anchor_model_id, (list, tuple, set)):
                anchor_ids = [str(item).strip().lower() for item in self.anchor_model_id if str(item).strip()]
            else:
                raise ValueError(
                    "`anchor_model_id` must be a comma-separated string or a list of strings."
                )
            unsupported_anchor_ids = set(anchor_ids).difference({"sam3"})
            if unsupported_anchor_ids:
                unsupported_list = ", ".join(sorted(unsupported_anchor_ids))
                raise ValueError(
                    f"Unsupported `anchor_model_id` entries: {unsupported_list}. "
                    "Only `sam3` is supported."
                )
            # Normalize to canonical comma-separated string for downstream compatibility.
            self.anchor_model_id = ",".join(anchor_ids)

        if self.sam3_max_masks_per_object < 1:
            raise ValueError("`sam3_max_masks_per_object` must be >= 1.")
        if self.ce_loss_weight < 0:
            raise ValueError("`ce_loss_weight` must be >= 0.")
        if self.sam_bce_loss_weight < 0:
            raise ValueError("`sam_bce_loss_weight` must be >= 0.")
        if self.sam_dice_loss_weight < 0:
            raise ValueError("`sam_dice_loss_weight` must be >= 0.")
        if self.sam_dynamic_min_tokens < 1:
            raise ValueError("`sam_dynamic_min_tokens` must be >= 1.")
        if self.sam_dynamic_min_tokens > self.sam3_max_masks_per_object:
            raise ValueError(
                "`sam_dynamic_min_tokens` must be <= `sam3_max_masks_per_object` to keep per-object SAM cap valid."
            )
        if self.sam_dynamic_max_tokens < self.sam_dynamic_min_tokens:
            raise ValueError("`sam_dynamic_max_tokens` must be >= `sam_dynamic_min_tokens`.")
        if self.sam_tokens_per_mask < 1:
            raise ValueError("`sam_tokens_per_mask` must be >= 1.")
        gdepth_head_modes = ("infonce", "reconstruct", "da_native", "level_recon", "dpt_recon", "dual_da_level")
        if str(self.gdepth_head_mode).strip().lower() not in gdepth_head_modes:
            raise ValueError(f"Unknown `gdepth_head_mode` {self.gdepth_head_mode!r}: expected one of {gdepth_head_modes}.")
        if bool(getattr(self, "sam_allow_zero_tokens", False)) and not bool(
            getattr(self, "sam_precomputed_masks_required", False)
        ):
            raise ValueError(
                "`sam_allow_zero_tokens=true` requires `sam_precomputed_masks_required=true` "
                "to keep SAM group alignment stable."
            )
