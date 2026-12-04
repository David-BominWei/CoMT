"""CoMT fine-tuning arguments.

CoMTArguments was defined in llamafactory/hparams/finetuning_args.py and is moved here unchanged.
FinetuningArguments still inherits it. _comt_post_init holds the CoMT checks that ended
FinetuningArguments.__post_init__; __post_init__ now calls it at the same point.
"""
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union


@dataclass
class CoMTArguments:
    new_token_grad_scale: float = 0        # embedding 的 lr = learning_rate * 5
    apply_embed_lr: bool = False

    enable_anchor_tokens: bool = False
    mask_placeholder_text_ce: bool = field(
        default=False,
        metadata={
            "help": (
                "Mask CE loss on literal dataset placeholder strings ('<segmentation>', '<depth>') in responses. "
                "For PURE runs (enable_anchor_tokens=false) these plain-text markers otherwise become junk CE "
                "targets the model learns to parrot. Runtime masking; dataset/tokenized cache unchanged."
            )
        },
    )
    anchor_model_id: Optional[str] = None
    anchor_loss_weight: float = 0.0
    anchor_sam_weight: float = field(
        default=1.0,
        metadata={"help": "Relative weight for SAM anchor branch loss."},
    )
    anchor_depth_weight: float = field(
        default=1.0,
        metadata={"help": "Relative weight for Depth anchor branch loss."},
    )
    ce_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Global multiplier applied to language-model CE loss."},
    )
    sam_empty_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "v86. Weight on the cosine pull of every <|sam_empty|>-closed span's pooled latent "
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
    sam_quantizer_mode: str = field(
        default="none",
        metadata={"help": "SAM latent quantizer mode. Choices: none, soft, vq."},
    )
    depth_quantizer_mode: str = field(
        default="none",
        metadata={"help": "Depth latent quantizer mode. Choices: none, soft, vq."},
    )
    depth_projector_minimal: bool = field(
        default=False,
        metadata={"help": "Reduce the depth projector to a single Linear(H->D) (minimal depth branch)."},
    )
    depth_alignment_mode: str = field(
        default="mse",
        metadata={"help": "Depth alignment objective. Choices: mse, cosine, contrastive (MoCo-queue InfoNCE, anti-collapse)."},
    )
    depth_contrastive_tau: float = field(
        default=0.07,
        metadata={"help": "Temperature for the depth contrastive (InfoNCE) alignment loss."},
    )
    depth_contrastive_queue_size: int = field(
        default=1024,
        metadata={"help": "FIFO teacher-feature queue size for depth contrastive negatives (MoCo-style)."},
    )
    depth_variance_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the VICReg-style variance-hinge anti-collapse term on student depth features."},
    )
    depth_center_ema: bool = field(
        default=True,
        metadata={"help": "Subtract a running EMA mean from depth features before normalizing (whitens out the shared 'cone' direction that keeps InfoNCE features anisotropic / cross-image cosine high)."},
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
        metadata={"help": "v50: enable the GLOBAL-gist heads (<gdino>/<gdepth> pads) aligned to precomputed 2x2-pooled DINOv2/depth teachers."},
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
        metadata={"help": "v50: weight of the global <gdino> InfoNCE loss. 0 disables."},
    )
    anchor_gist_depth_weight: float = field(
        default=0.0,
        metadata={"help": "v50: weight of the global <gdepth> loss (InfoNCE or v63 reconstruction). 0 disables."},
    )
    gdepth_head_mode: str = field(
        default="infonce",
        metadata={"help": "global-depth head: 'infonce' (v62 default, DINO-on-depth align) | 'reconstruct' (v63 32x32 recon) | 'da_native' (v64: per-level cross-image InfoNCE to pooled DepthAnything levels)."},
    )
    # --- v64 da_native (DepthAnything-native per-level cross-image InfoNCE; reads `gdepth_da` [4,1024] targets) ---
    gdepth_da_tau: float = field(default=0.07, metadata={"help": "v64 da_native InfoNCE temperature."})
    gdepth_da_queue: int = field(default=4096, metadata={"help": "v64 da_native per-level queue size (4 separate level queues)."})
    gdepth_da_exclude_same_image: bool = field(default=True, metadata={"help": "v64 da_native: mask other occurrences of the SAME image in negatives (false-negative guard)."})
    # --- v80: rich-target FIELD RECONSTRUCTION from the 4-token bottleneck (replaces pooled/InfoNCE targets) ---
    v80_field_recon: bool = field(default=False, metadata={"help": "v80: reconstruct the FULL DINOv2 patch field from the 4 dino/gdino tokens via a shallow LatentFieldDecoder (project_v80_design). Overrides the InfoNCE dino/gdino losses when true."})
    dino_field_dir: str = field(default="", metadata={"help": "v80: dir of per-image full DINOv2 fields (precompute_dino_field.py: <md5>.npz {field[gh,gw,D] fp16, grid}). Shared by dino (mask-selected) + gdino (full)."})
    v80_decoder_d_model: int = field(default=256, metadata={"help": "v80 LatentFieldDecoder width (keep small — the tokens are the bottleneck)."})
    v80_decoder_layers: int = field(default=2, metadata={"help": "v80 LatentFieldDecoder cross-attn layers (keep shallow, 1-2)."})
    v80_learn_queries: bool = field(default=False, metadata={"help": "v80: learn positional queries (default fixed sinusoidal — safer against decoder positional-prior shortcut, Δ4)."})
    dino_field_loss_weight: float = field(default=1.0, metadata={"help": "v80 object (dino) field-recon loss weight."})
    gdino_field_loss_weight: float = field(default=1.0, metadata={"help": "v80 global (gdino) field-recon loss weight."})
    gdepth_tokens_per_level: int = field(
        default=1,
        metadata={"help": (
            "v80_level_recon: how many <|gdepth_pad|> tokens feed EACH DepthAnything level. 1 (default) "
            "= the original rank-1 cosine response per level; 2 needs 8 gdepth pads in the data and makes "
            "each level's response a sum of two cosine fields, widening the measured 4-token depth channel."
        )},
    )
    gdepth_level_loss_weight: float = field(default=1.0, metadata={"help": "v80 gdepth level-wise dense-recon loss weight (gdepth_head_mode='v80_level_recon')."})
    gdepth_field_dir: str = field(default="", metadata={"help": "v80 level_recon: dir of per-image DENSE per-level DepthAnything fields (precompute_gdepth_field.py: <md5>.npz {field[4,gh,gw,D] fp16, grid, levels}). Required by gdepth_head_mode='v80_level_recon'."})
    v80_report_every: int = field(default=0, metadata={"help": "v80: log real/shuffled/foreign/constant token-dependence every N steps (0=off). Δ4 self-check."})
    v80_loss_mode: str = field(default="gc_rc", metadata={"help": "v80 gdino field-recon loss rung: rawcos | gc_rc(default, best residcos) | gc_rc_huber | gc_rc_huber_pos | full(+featstd). Uses the mandatory Z-norm stable path either way. COMT_V80_LOSSMODE env overrides."})
    v80_dino_field_recon: bool = field(default=False, metadata={"help": "v80 Δ2: per-object DINO masked-field reconstruction — reconstruct each object's SAM-mask-selected patches of the SHARED DINO field from its 4 <|dino_pad|> hiddens. Needs GPU smoke-test before enabling on a real run."})
    gdepth_recon_mlp_hidden: int = field(default=512, metadata={"help": "v63 recon head shared-MLP hidden dim."})
    gdepth_recon_use_conv: bool = field(default=True, metadata={"help": "v63 recon head: 3x3 conv to smooth quadrant seams."})
    gdepth_rec_weight: float = field(default=1.0, metadata={"help": "v63 recon: Huber weight lambda_rec."})
    gdepth_grad_weight: float = field(default=0.5, metadata={"help": "v63 recon: gradient-matching weight lambda_grad."})
    gdepth_rank_weight: float = field(default=0.1, metadata={"help": "v63 recon: ranking weight lambda_rank."})
    gdepth_huber_delta: float = field(default=0.1, metadata={"help": "v63 recon: Huber delta on [0,1] depth."})
    gdepth_rank_pairs: int = field(default=1024, metadata={"help": "v63 recon: sampled pixel pairs for ranking."})
    gdepth_rank_tau: float = field(default=0.03, metadata={"help": "v63 recon: skip ranking pairs with |dt|<tau (ambiguous)."})
    gdepth_rank_margin: float = field(default=0.0, metadata={"help": "v63 recon: ranking hinge margin."})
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
    enable_dino_span: bool = field(
        default=False,
        metadata={"help": "Approach A (dataset side): emit a dedicated <|dino_start|><|dino_pad|>xN<|dino_end|> span after EACH per-object SAM span (1:1 by sequence order). Requires the dino tokens in add_tokens and a fresh tokenized cache."},
    )
    dino_tokens_per_mask: int = field(
        default=4,
        metadata={"help": "Number of <|dino_pad|> latents per object's dedicated DINO span."},
    )
    dino_use_dedicated_span: bool = field(
        default=False,
        metadata={"help": "Approach A (branch side): pool the object's dedicated DINO span pads as the DINO student latent instead of reusing the SAM slot latent. Requires enable_dino_span data."},
    )
    sam_mask_resolution: int = field(
        default=256,
        metadata={"help": "Dynamic-resolution training: resolution (px, square) at which SAM masks are supervised AND the SAM3 teacher image is encoded. Default 256 (legacy). Raise (e.g. 512) with high-res re-objected masks (sam3_1per_mask_hires) for sharper boundary + feature supervision."},
    )
    sam_mask_redirect_dir: str = field(
        default="",
        metadata={"help": "Dynamic-resolution training: dir of high-res re-objected masks. When set, `sam3_1per_mask` precomputed files are loaded from here if a same-basename file exists (else the original 256 mask is used). Empty = no redirect."},
    )
    depth_center_momentum: float = field(
        default=0.99,
        metadata={"help": "EMA momentum for depth feature centering (higher = slower mean adaptation)."},
    )
    sam_quantizer_bottleneck_dim: Optional[int] = field(
        default=None,
        metadata={"help": "Optional bottleneck dimension used before SAM latent adaptation / quantization."},
    )
    depth_quantizer_bottleneck_dim: Optional[int] = field(
        default=None,
        metadata={"help": "Optional bottleneck dimension used before depth latent adaptation / quantization."},
    )
    sam_quantizer_codebook_size: int = field(
        default=128,
        metadata={"help": "Codebook size for SAM VQ latent quantization."},
    )
    depth_quantizer_codebook_size: int = field(
        default=128,
        metadata={"help": "Codebook size for depth VQ latent quantization."},
    )
    sam_quantizer_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Global multiplier applied to the SAM quantizer regularization term."},
    )
    enable_pointer_head: bool = field(
        default=False,
        metadata={
            "help": (
                "v49 pointer-reference head: dot-product between each <point> token's hidden "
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
                "v70_fixed: replace the PointerHead classification with a PointerProjector that "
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
        metadata={"help": "Literal pointer token (must be in add_tokens for v49 data)."},
    )
    enable_point_reinjection: bool = field(
        default=False,
        metadata={
            "help": (
                "v49p: re-inject the REFERENCED SAM anchor's pass-1 hidden into the <point_pad> "
                "carriers that follow each <point> opener, using the v49_pointer_tag_idx mapping. "
                "Fills point-pad positions in the image-blind v34 forward so the answer reads a "
                "grounded object feature at the exact co-reference site. Requires the expanded "
                "data format (<point> + point_pad_count x <point_pad>) and <point_pad> in add_tokens."
            )
        },
    )
    point_pad_token: str = field(
        default="<point_pad>",
        metadata={"help": "Literal point-carrier pad token (must be in add_tokens for expanded v49p data)."},
    )
    point_pad_count: int = field(
        default=3,
        metadata={"help": "Number of <point_pad> carriers emitted after each <point> opener (4-token group = 1 opener + 3 pads)."},
    )
    point_reinjection_pool: str = field(
        default="mean",
        metadata={"help": "How to pool the referenced SAM span's pad hiddens into the point carrier feature: 'mean' or 'last'."},
    )
    sam_quantizer_warmup_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Number of optimizer steps to keep SAM VQ in identity-passthrough mode before "
                "enabling quantization. Only applies when `sam_quantizer_mode=vq`."
            )
        },
    )
    sam_quantizer_non_residual: bool = field(
        default=False,
        metadata={
            "help": (
                "When True with sam_quantizer_mode=vq, removes the skip connection so information "
                "flows purely through the codebook (encode→quantize→decode). "
                "sam_projector input dim is set to sam_quantizer_bottleneck_dim instead of hidden_size."
            )
        },
    )
    sam_quantizer_num_splits: int = field(
        default=1,
        metadata={
            "help": (
                "Number of independent sub-codebooks for SAM product / split VQ.  "
                "When > 1 and sam_quantizer_mode=vq, the bottleneck_dim is divided into "
                "this many equal sub-vectors, each quantized independently, producing "
                "sam_quantizer_num_splits code indices per span.  bottleneck_dim must be "
                "divisible by this value.  Default 1 = standard single-codebook VQ."
            )
        },
    )
    sam_prompt_distill_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Global multiplier applied to the SAM prompt-space distillation term."},
    )
    enable_sam_backproj: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable SAM back-projection: after the first forward pass the <|sam_pad|> input embeddings "
                "are replaced with W_back(slot_latent) and a second forward pass produces an additional CE loss. "
                "W_back is trained by this second-pass CE; gradients are isolated from SAM branch losses via detach."
            )
        },
    )
    sam_backproj_ce_weight: float = field(
        default=1.0,
        metadata={"help": "Weight multiplier applied to the back-projection second-pass CE loss."},
    )
    enable_depth_backproj: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable depth back-projection: after the first forward pass the <|depth_pad|> input embeddings "
                "are replaced with W_back(depth_latent) and included in the second forward pass CE loss. "
                "Can be combined with enable_sam_backproj; both replacements are applied in the same second pass."
            )
        },
    )
    depth_backproj_ce_weight: float = field(
        default=1.0,
        metadata={"help": "Weight multiplier applied to the depth back-projection second-pass CE loss."},
    )
    v34_direct_hidden_inject: bool = field(
        default=False,
        metadata={
            "help": (
                "v34 mask-inject: after the first forward pass, fill the trailing <|visual_token|> carrier "
                "positions (appended by enable_visual_token_append) with the RAW hidden_states[-1] of the "
                "matching <|*_pad|> positions (1:1, in order) — no W_back / VisualTokenBridge — then run a "
                "second pass whose CE is the v34 answer loss. Keep enable_sam_backproj / enable_depth_backproj "
                "False when using this."
            )
        },
    )
    v54b_three_forward: bool = field(
        default=False,
        metadata={
            "help": (
                "v54b THREE-FORWARD KL: Forward-1 = extractor (image, blank carriers, pad hiddens + ground "
                "losses, NO answer CE); Forward-2 = TEACHER (image + FILLED carriers, mu-weighted answer CE, "
                "detached KL target); Forward-3 = STUDENT (image-blind + same filled carriers, lambda answer "
                "CE + beta KL vs teacher). Teacher & student share identical carriers so KL isolates the "
                "image's contribution. Requires v54_cross_pass_kl_weight>0 and (recommended) v34_detach_consume=False."
            )
        },
    )
    v54_cross_pass_kl_weight: float = field(
        default=0.0,
        metadata={
            "help": (
                "v54a: weight of the cross-pass KL that distills the image-VISIBLE pass-1 (teacher) into "
                "the image-BLIND v34 pass-2 (student=re-injection), over the post-anchor assistant region. "
                "Forces the re-injected carriers to reproduce the seeing-the-image distribution (grounding "
                "becomes a sufficient statistic). Teacher-gated (only when pass-1 is actually better). 0=off."
            )
        },
    )
    v54_cross_pass_kl_temperature: float = field(
        default=1.0,
        metadata={"help": "v54a: softmax temperature for the cross-pass KL (higher = softer teacher)."},
    )
    carrier_reinject_all_channels: bool = field(
        default=False,
        metadata={
            "help": (
                "v53: carrier-reinject ALL grounding channels, not just SAM. Includes gdino_pad/gdepth_pad "
                "in the 1:1 pad->carrier mapping (data must append <|visual_token|> after each "
                "<dino>/<gdino>/<gdepth> span) and DISABLES gist self-injection (gist now flows through "
                "its carriers). dino_pad is already in the mapping. Makes DINO + gist load-bearing in the "
                "image-blind inject pass, like SAM."
            )
        },
    )
    v34_detach_consume: bool = field(
        default=False,
        metadata={
            "help": (
                "v34: detach the copied pad hidden before writing it into the carrier positions. "
                "False (Arm A) = answer-CE gradient flows mask->pad->LLM, coupling predict+consume. "
                "True (Arm B) = pad trained only by the alignment loss; the carrier consumes a frozen copy "
                "(purest 'is a teacher-aligned feature alone answer-useful?' ablation)."
            )
        },
    )
    enable_iterative_reinject: bool = field(
        default=False,
        metadata={
            "help": (
                "v65 ITERATIVE re-injection (fixes v54b Forward-1 train/inference misalignment): the plain "
                "all-raw Forward-1 extracts every pad hidden with the <|visual_token|> carriers still blank, "
                "but inference (PerceptionBench pb_run.generate_reinject) fills each span's carriers before "
                "extracting the NEXT span's pads. When on (requires v54b_three_forward + v34_direct_hidden_inject), "
                "the extractor pass is rebuilt to MATCH inference: S bootstrap forwards (no_grad, image-visible) "
                "fill carrier groups in causal order, then ONE grad forward over the fully-filled context yields "
                "causally-correct pad hiddens AND doubles as the v54b TEACHER (Forward-1 and Forward-2 merge — "
                "the separate teacher forward is skipped). Only <|visual_token|> carriers are bootstrapped "
                "(matching inference); point carriers stay student-only. Single-span samples are unchanged "
                "(3 forwards, one no_grad); cost grows only with extra spans, mirroring inference."
            )
        },
    )
    iterative_reinject_max_stages: int = field(
        default=8,
        metadata={
            "help": (
                "v65: hard cap on the number of causal bootstrap stages (carrier groups) per micro-batch for "
                "enable_iterative_reinject. Samples with more grounding spans than this get their remaining "
                "carriers filled from the last bootstrapped context (a bounded approximation). Bounds worst-case "
                "forward count; the batch runs min(max_spans_in_batch, this) bootstrap forwards. Logged when hit."
            )
        },
    )
    v34_inject_ce_weight: float = field(
        default=1.0,
        metadata={"help": "Weight multiplier applied to the v34 direct-inject second-pass CE loss."},
    )
    # ── Grounding-pressure schedule (force the answer to depend on the injected visual tokens) ──
    # Dual-forward already exists: main CE (image present) + v34 inject CE (image-dropped, grounding only).
    # Co-equal, the model keeps a redundant image path and ignores the grounding (see CORRUPT test).
    # This schedule downweights the main image-CE (mu) and up-weights the inject-only CE (lambda) during a
    # PRESSURE window, forcing reliance on the grounding channel, then RELAXES mu back so high-res reading
    # recovers. Curve: warmup(mu=1) -> ramp-down -> hold(mu_min, lambda_max) -> ramp-up(relax to mu_final, lambda_floor).
    enable_ground_pressure: bool = field(
        default=False,
        metadata={"help": "Enable the grounding-pressure schedule on the main image-CE (mu) and inject CE (lambda)."},
    )
    enable_bottleneck_mask: bool = field(
        default=False,
        metadata={
            "help": (
                "v50 hard attention-topology bottleneck: build a 4D additive mask so reasoning/answer TEXT "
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
        metadata={"help": "v73: fraction of samples (per batch, Bernoulli) that get the bottleneck mask; the rest get plain causal (full image attention). 1.0 = all samples (v50 behavior); 0.5 = half bottlenecked / half normal."},
    )
    ground_pressure_warmup_steps: int = field(
        default=200, metadata={"help": "Steps of normal training (mu=1) before pressure ramp begins."},
    )
    ground_pressure_ramp_steps: int = field(
        default=300, metadata={"help": "Steps to ramp mu down (and back up on relax); also lambda ramp length."},
    )
    ground_pressure_hold_steps: int = field(
        default=600, metadata={"help": "Steps to hold peak pressure (mu_min, lambda_max) before relaxing."},
    )
    ground_pressure_mu_min: float = field(
        default=0.1, metadata={"help": "Minimum main image-CE weight at peak pressure (0 = fully image-blind CE)."},
    )
    ground_pressure_mu_final: float = field(
        default=1.0, metadata={"help": "Main image-CE weight after relax (restore high-res reading)."},
    )
    ground_pressure_lambda_max: float = field(
        default=2.0, metadata={"help": "Inject-only (v34) CE weight at peak pressure."},
    )
    ground_pressure_lambda_floor: float = field(
        default=1.0, metadata={"help": "Inject-only (v34) CE weight after relax (persistent floor to prevent decay)."},
    )
    enable_sam_code_prediction: bool = field(
        default=False,
        metadata={
            "help": (
                "Stage-2 SAM code prediction: replace every <|sam_start|>...<|sam_end|> span in the "
                "training response with discrete code tokens (no <|sam_pad|> tokens). "
                "The SAM branch is automatically disabled because it finds no pad positions. "
                "The VQ codebook cannot drift so the extracted code labels remain valid throughout training."
            )
        },
    )
    sam_codebook_size: int = field(
        default=128,
        metadata={"help": "Number of entries per sub-codebook for SAM code tokens (used for token formatting)."},
    )
    sam_code_token_prefix: str = field(
        default="scode",
        metadata={"help": "Prefix for SAM discrete code tokens, e.g. 'scode' → <|scode_000|>..<|scode_127|>."},
    )
    sam_code_tokens_per_group: int = field(
        default=4,
        metadata={"help": "Number of discrete code tokens injected per SAM span (= sam_quantizer_num_splits)."},
    )
    sam_code_field: str = field(
        default="sam_code_ids",
        metadata={"help": "Field name in the dataset JSON containing pre-extracted SAM code IDs."},
    )
    depth_quantizer_non_residual: bool = field(
        default=False,
        metadata={
            "help": (
                "When True with depth_quantizer_mode=vq, removes the skip connection so information "
                "flows purely through the codebook (encode→quantize→decode). "
                "depth_projector input dim is set to depth_quantizer_bottleneck_dim instead of hidden_size."
            )
        },
    )
    depth_quantizer_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Global multiplier applied to the depth quantizer regularization term."},
    )
    depth_quantizer_warmup_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Number of optimizer steps to keep depth VQ in identity-passthrough mode before "
                "enabling quantization. Only applies when `depth_quantizer_mode=vq`."
            )
        },
    )
    enable_visual_token_block: bool = field(
        default=False,
        metadata={"help": "Enable the v14 visual-token bridge prototype path."},
    )
    visual_token_total_budget: int = field(
        default=6,
        metadata={"help": "Total number of runtime visual-token placeholder slots reserved in the sequence."},
    )
    visual_token_depth_budget: int = field(
        default=2,
        metadata={"help": "Depth-token budget inside the visual-token block."},
    )
    visual_token_sam_budget: int = field(
        default=4,
        metadata={"help": "SAM-token budget inside the visual-token block."},
    )
    visual_token_insert_mode: str = field(
        default="runtime_replace",
        metadata={"help": "How visual tokens are inserted. Choices: runtime_replace."},
    )
    visual_token_teacher_mode: str = field(
        default="continuous",
        metadata={"help": "Teacher visual-token path. Choices: continuous."},
    )
    visual_token_student_mode: str = field(
        default="soft",
        metadata={"help": "Student visual-token path. Choices: continuous, soft."},
    )
    visual_behavior_kl_weight: float = field(
        default=0.0,
        metadata={"help": "Behavior-KL weight for the v14 visual-token prototype pipeline."},
    )
    visual_behavior_kl_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature used in the v14 behavior-KL loss."},
    )
    visual_behavior_kl_region: str = field(
        default="post_vt_assistant",
        metadata={"help": "Target region for v14 behavior KL. Choices: post_vt_assistant."},
    )
    visual_usage_bottleneck_mode: str = field(
        default="none",
        metadata={"help": "Usage bottleneck mode for the v14 visual-token prototype pipeline. Choices: none."},
    )
    enable_inline_teacher_rerun: bool = field(
        default=False,
        metadata={"help": "Enable the v14 inline teacher-rerun training path."},
    )
    inline_teacher_mode: str = field(
        default="residual_mix",
        metadata={"help": "Inline teacher construction mode. Choices: residual_mix."},
    )
    inline_teacher_mix_alpha: float = field(
        default=0.1,
        metadata={"help": "Residual/mix coefficient used by the inline teacher path."},
    )
    inline_behavior_kl_weight: float = field(
        default=0.0,
        metadata={"help": "Behavior-KL weight for the v14 inline teacher-rerun pipeline."},
    )
    inline_behavior_kl_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature used in the v14 inline behavior-KL loss."},
    )
    inline_behavior_kl_region: str = field(
        default="post_anchor_assistant",
        metadata={"help": "Target region for inline behavior KL. Choices: post_anchor_assistant."},
    )
    inline_teacher_gate_metric: str = field(
        default="masked_ce",
        metadata={"help": "Metric used to decide whether the inline teacher is better. Choices: masked_ce."},
    )
    inline_teacher_gate_margin: float = field(
        default=0.0,
        metadata={"help": "Improvement margin required before enabling inline teacher KL."},
    )
    inline_teacher_gate_level: str = field(
        default="batch",
        metadata={"help": "Granularity of inline teacher gating. Choices: batch."},
    )
    enable_inline_usage_ablation: bool = field(
        default=False,
        metadata={"help": "Enable a diagnostic inline-span usage ablation rerun during training."},
    )
    inline_usage_ablation_mode: str = field(
        default="zero_sam",
        metadata={"help": "Inline usage-ablation mode. Choices: zero_sam, zero_depth, zero_both."},
    )
    inline_usage_ablation_interval: int = field(
        default=1,
        metadata={"help": "Run the diagnostic inline usage-ablation rerun every N training steps."},
    )
    enable_visual_code_prediction: bool = field(
        default=False,
        metadata={"help": "Enable the v15 depth-first visual code prediction branch."},
    )
    visual_codebook_size: int = field(
        default=128,
        metadata={"help": "Number of discrete visual code tokens reserved for v15."},
    )
    visual_code_token_prefix: str = field(
        default="vcode",
        metadata={"help": "Prefix used when constructing visual code tokens such as `<|vcode_000|>`."},
    )
    depth_code_tokens_per_group: int = field(
        default=1,
        metadata={"help": "Number of visual code tokens emitted for one depth group in v15."},
    )
    depth_code_field: str = field(
        default="depth_code_ids",
        metadata={"help": "Dataset field used to read precomputed depth visual code ids for v15."},
    )
    visual_code_keep_anchor_pad: bool = field(
        default=True,
        metadata={"help": "Keep one `<|depth_pad|>` anchor token inside code-augmented depth spans."},
    )
    quantizer_commitment_weight: float = field(
        default=0.25,
        metadata={"help": "Commitment-loss weight used by VQ quantizers."},
    )
    quantizer_codebook_weight: float = field(
        default=1.0,
        metadata={"help": "Codebook-loss weight used by VQ quantizers."},
    )
    quantizer_entropy_weight: float = field(
        default=0.0,
        metadata={"help": "Optional entropy regularization weight used to discourage VQ code collapse."},
    )
    quantizer_use_input_norm: bool = field(
        default=False,
        metadata={
            "help": (
                "When True, applies LayerNorm to the encoder outputs before the VQ pre_proj. "
                "Removes the constant-base component from depth features that causes codebook collapse "
                "to a few codes representing the dominant mean direction."
            )
        },
    )
    quantizer_revival_threshold: float = field(
        default=0.0,
        metadata={
            "help": (
                "Dead-code revival threshold for VQ quantizers. A codebook entry whose EMA usage "
                "probability falls below (threshold / codebook_size) is reset to a random encoder "
                "output from the current batch. Set to 0 to disable. Typical value: 0.5."
            )
        },
    )
    enable_direct_reinject: bool = field(
        default=False,
        metadata={
            "help": (
                "When True, skip the back-projector MLP and inject the last hidden state at each "
                "pad position directly back as the replacement embedding for the second-pass CE. "
                "Works with enable_sam_backproj and enable_depth_backproj. No back_projectors.pt "
                "is written or needed at inference."
            )
        },
    )
    enable_visual_token_append: bool = field(
        default=False,
        metadata={
            "help": (
                "When True, append N <|visual_token|> tokens after each <|sam_end|>/<|depth_end|> "
                "instead of replacing <|sam_pad|>/<|depth_pad|> embeddings. N equals the number of "
                "pad tokens in that span (1:1 correspondence). Pad tokens keep their original learned "
                "embeddings; <|visual_token|> tokens receive the hidden states from the corresponding "
                "pad positions in the second-pass injection. Requires add_tokens to include <|visual_token|>."
            )
        },
    )
    pretrained_anchor_supervisor_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to a pretrained anchor_supervisor.bin to warm-start the anchor supervisor "
                "at the beginning of training. Weights are loaded with strict=False so keys that "
                "don't exist in the saved file (e.g. a new VQ codebook) are left randomly "
                "initialised. Useful for two-stage VQ training: stage-1 trains with a soft "
                "quantizer, stage-2 loads stage-1 weights and enables VQ on top."
            )
        },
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
    sam_dynamic_one_token_per_object: bool = field(
        default=False,
        metadata={
            "help": (
                "When enabled in dynamic SAM mode, enforce one `<|sam_pad|>` per detected object "
                "(object-level dynamic token count) instead of using per-object mask multiplicity."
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
    # ------------------------------------------------------------------ #
    # v0-rl-v80: GRPO/GSPO RL on top of a v80 SFT model (added 2026-09-13).
    # All default OFF -> a run with rl_enable=false is byte-for-byte the SFT trainer.
    # The RL step replaces the supervised text-CE term with a policy-gradient term while
    # REUSING the grounding aux losses (SAM/DINO/depth/pointer) every step via
    # CoMTTrainer._grounding_aux_loss, so grounding never drifts / gets reward-hacked away.
    # ------------------------------------------------------------------ #
    rl_enable: bool = field(
        default=False,
        metadata={"help": "Master switch for the v0-rl-v80 RL stage. False => pure SFT (unchanged)."},
    )
    rl_algo: str = field(
        default="gspo",
        metadata={"help": "Policy-gradient variant: 'gspo' (sequence-level ratio) or 'grpo' (token-level)."},
    )
    rl_group_size: int = field(
        default=8,
        metadata={"help": "G: number of sampled rollouts per prompt for group-normalized advantage."},
    )
    rl_kl_coef: float = field(
        default=0.03,
        metadata={"help": "Coefficient of the KL-to-frozen-SFT-reference penalty (anti-drift)."},
    )
    rl_clip: float = field(
        default=0.2,
        metadata={"help": "PPO/GSPO importance-ratio clip epsilon."},
    )
    rl_temperature: float = field(
        default=1.0,
        metadata={"help": "Sampling temperature during rollout generation."},
    )
    rl_top_p: float = field(
        default=1.0,
        metadata={"help": "Nucleus sampling top-p during rollout generation."},
    )
    rl_max_new_tokens: int = field(
        default=1024,
        metadata={"help": "Max new tokens per rollout sample."},
    )
    rl_global_dino_always: bool = field(
        default=True,
        metadata={
            "help": (
                "Supervise the (global) DINO field loss on EVERY RL step regardless of what the "
                "policy emits -> guarantees dense grounding signal trajectory-agnostically."
            )
        },
    )
    rl_sam_when_matchable: bool = field(
        default=True,
        metadata={
            "help": (
                "Apply ordered SAM / pointer aux losses only when the sampled trajectory's grounding "
                "spans can be matched to GT; otherwise those terms contribute a live zero (no crash)."
            )
        },
    )
    rl_reward_num_weight: float = field(
        default=1.0,
        metadata={"help": "Reward weight for numeric/counting/MCQ/bbox verifiers (task-routed)."},
    )
    rl_reward_format_weight: float = field(
        default=0.0,
        metadata={"help": "Optional small reward for well-formed grounding/answer structure."},
    )
    rl_ref_model_path: str = field(
        default="",
        metadata={"help": "Path to the frozen SFT reference for KL. Empty => snapshot the init policy."},
    )
    rl_dataset: str = field(
        default="",
        metadata={"help": "Dataset name (dataset_info.json) of verifiable RL prompts {prompt,image,answer,task}."},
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
            unsupported_anchor_ids = set(anchor_ids).difference({"sam3", "depth"})
            if unsupported_anchor_ids:
                unsupported_list = ", ".join(sorted(unsupported_anchor_ids))
                raise ValueError(
                    f"Unsupported `anchor_model_id` entries: {unsupported_list}. "
                    "Only `sam3` and `depth` are supported."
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
        if self.sam_quantizer_loss_weight < 0:
            raise ValueError("`sam_quantizer_loss_weight` must be >= 0.")
        if self.sam_prompt_distill_loss_weight < 0:
            raise ValueError("`sam_prompt_distill_loss_weight` must be >= 0.")
        if self.depth_quantizer_loss_weight < 0:
            raise ValueError("`depth_quantizer_loss_weight` must be >= 0.")
        if self.depth_quantizer_warmup_steps < 0:
            raise ValueError("`depth_quantizer_warmup_steps` must be >= 0.")
        if self.quantizer_commitment_weight < 0:
            raise ValueError("`quantizer_commitment_weight` must be >= 0.")
        if self.quantizer_codebook_weight < 0:
            raise ValueError("`quantizer_codebook_weight` must be >= 0.")
        if self.quantizer_entropy_weight < 0:
            raise ValueError("`quantizer_entropy_weight` must be >= 0.")
        if self.visual_token_total_budget < 1:
            raise ValueError("`visual_token_total_budget` must be >= 1.")
        if self.visual_token_depth_budget < 0:
            raise ValueError("`visual_token_depth_budget` must be >= 0.")
        if self.visual_token_sam_budget < 0:
            raise ValueError("`visual_token_sam_budget` must be >= 0.")
        if self.visual_token_depth_budget + self.visual_token_sam_budget > self.visual_token_total_budget:
            raise ValueError(
                "`visual_token_depth_budget + visual_token_sam_budget` must be <= `visual_token_total_budget`."
            )
        if self.visual_behavior_kl_weight < 0:
            raise ValueError("`visual_behavior_kl_weight` must be >= 0.")
        if self.visual_behavior_kl_temperature <= 0:
            raise ValueError("`visual_behavior_kl_temperature` must be > 0.")
        if self.inline_teacher_mix_alpha < 0 or self.inline_teacher_mix_alpha > 1:
            raise ValueError("`inline_teacher_mix_alpha` must be in [0, 1].")
        if self.inline_behavior_kl_weight < 0:
            raise ValueError("`inline_behavior_kl_weight` must be >= 0.")
        if self.inline_behavior_kl_temperature <= 0:
            raise ValueError("`inline_behavior_kl_temperature` must be > 0.")
        if self.inline_teacher_gate_margin < 0:
            raise ValueError("`inline_teacher_gate_margin` must be >= 0.")
        if self.inline_usage_ablation_interval < 1:
            raise ValueError("`inline_usage_ablation_interval` must be >= 1.")
        if self.visual_codebook_size < 1:
            raise ValueError("`visual_codebook_size` must be >= 1.")
        if self.depth_code_tokens_per_group < 1:
            raise ValueError("`depth_code_tokens_per_group` must be >= 1.")
        valid_quantizer_modes = {"none", "soft", "vq"}
        self.sam_quantizer_mode = str(self.sam_quantizer_mode).strip().lower()
        self.depth_quantizer_mode = str(self.depth_quantizer_mode).strip().lower()
        self.visual_token_insert_mode = str(self.visual_token_insert_mode).strip().lower()
        self.visual_token_teacher_mode = str(self.visual_token_teacher_mode).strip().lower()
        self.visual_token_student_mode = str(self.visual_token_student_mode).strip().lower()
        self.visual_behavior_kl_region = str(self.visual_behavior_kl_region).strip().lower()
        self.visual_usage_bottleneck_mode = str(self.visual_usage_bottleneck_mode).strip().lower()
        self.inline_teacher_mode = str(self.inline_teacher_mode).strip().lower()
        self.inline_behavior_kl_region = str(self.inline_behavior_kl_region).strip().lower()
        self.inline_teacher_gate_metric = str(self.inline_teacher_gate_metric).strip().lower()
        self.inline_teacher_gate_level = str(self.inline_teacher_gate_level).strip().lower()
        self.inline_usage_ablation_mode = str(self.inline_usage_ablation_mode).strip().lower()
        self.visual_code_token_prefix = str(self.visual_code_token_prefix).strip().lower()
        self.depth_code_field = str(self.depth_code_field).strip()
        if self.sam_quantizer_mode not in valid_quantizer_modes:
            raise ValueError("`sam_quantizer_mode` must be one of: none, soft, vq.")
        if self.depth_quantizer_mode not in valid_quantizer_modes:
            raise ValueError("`depth_quantizer_mode` must be one of: none, soft, vq.")
        if self.visual_token_insert_mode not in {"runtime_replace"}:
            raise ValueError("`visual_token_insert_mode` must be `runtime_replace` for now.")
        if self.visual_token_teacher_mode not in {"continuous"}:
            raise ValueError("`visual_token_teacher_mode` must be `continuous` for now.")
        if self.visual_token_student_mode not in {"continuous", "soft"}:
            raise ValueError("`visual_token_student_mode` must be one of: continuous, soft.")
        if self.visual_behavior_kl_region not in {"post_vt_assistant"}:
            raise ValueError("`visual_behavior_kl_region` must be `post_vt_assistant` for now.")
        if self.visual_usage_bottleneck_mode not in {"none"}:
            raise ValueError("`visual_usage_bottleneck_mode` must be `none` for now.")
        if self.inline_teacher_mode not in {"residual_mix"}:
            raise ValueError("`inline_teacher_mode` must be `residual_mix` for now.")
        if self.inline_behavior_kl_region not in {"post_anchor_assistant"}:
            raise ValueError("`inline_behavior_kl_region` must be `post_anchor_assistant` for now.")
        if self.inline_teacher_gate_metric not in {"masked_ce"}:
            raise ValueError("`inline_teacher_gate_metric` must be `masked_ce` for now.")
        if self.inline_teacher_gate_level not in {"batch", "sample"}:
            raise ValueError("`inline_teacher_gate_level` must be `batch` or `sample`.")
        if self.inline_usage_ablation_mode not in {"zero_sam", "zero_depth", "zero_both"}:
            raise ValueError("`inline_usage_ablation_mode` must be one of: zero_sam, zero_depth, zero_both.")
        if self.visual_code_token_prefix == "":
            raise ValueError("`visual_code_token_prefix` must be non-empty.")
        if self.depth_code_field == "":
            raise ValueError("`depth_code_field` must be non-empty.")
        if (
            self.enable_visual_code_prediction
            and (self.anchor_model_id is not None)
            and ("depth" in str(self.anchor_model_id).split(","))
            and (not self.visual_code_keep_anchor_pad)
        ):
            raise ValueError(
                "`visual_code_keep_anchor_pad` must stay true while the depth anchor branch is enabled."
            )
        if self.sam_quantizer_bottleneck_dim is not None and self.sam_quantizer_bottleneck_dim < 1:
            raise ValueError("`sam_quantizer_bottleneck_dim` must be >= 1 when provided.")
        if self.depth_quantizer_bottleneck_dim is not None and self.depth_quantizer_bottleneck_dim < 1:
            raise ValueError("`depth_quantizer_bottleneck_dim` must be >= 1 when provided.")
        if self.sam_quantizer_codebook_size < 1:
            raise ValueError("`sam_quantizer_codebook_size` must be >= 1.")
        if self.depth_quantizer_codebook_size < 1:
            raise ValueError("`depth_quantizer_codebook_size` must be >= 1.")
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
        if bool(getattr(self, "sam_allow_zero_tokens", False)) and not bool(
            getattr(self, "sam_precomputed_masks_required", False)
        ):
            raise ValueError(
                "`sam_allow_zero_tokens=true` requires `sam_precomputed_masks_required=true` "
                "to keep SAM group alignment stable."
            )
