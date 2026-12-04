"""CoMT grounding-head losses inside the verl actor update (run B), reproducing the SFT objectives.
v94 token set (2026-10-22): 16 distinct <|gdino_pad_k|>, no per-object <dino> span, <|sam_empty|> may close a SAM span.

Losses on the final post-norm hidden states of the pads of every well-formed span in a sampled response:
  gdino     0.3  the 16 <gdino> pads (unit-RMS) -> gdino_field_decoder -> full DINOv2 field, gc_rc:
                 0.5(1-cos(mean pred, mean field)) + 1.0(1 - mean cos(pred residual, field residual))
  gdepth    0.3  4 raw <gdepth> pads -> GdepthLevelRecon vs DA levels + 32x32 depth map (Huber+grad+rank)
  sam       0.4  mean <sam> pads -> sam_projector -> frozen SAM3 visual-prompt decode -> BCE + Dice vs its mask
  objdep    0.3  mean <sam> pads -> object_depth_head, within-response margin ranking (margin 0.1)
  sam_empty 0.1  mean pads of a <|sam_empty|>-closed span -> 1 - cos(., sam_empty_null) (the SFT's null-latent loss)
(the <point> pointer loss is not used: its target span is a data annotation that sampled rollouts lack)

Targets come from the grounding service (comt_rl.ground_server): per-image `target_path` npz (field, levels,
depth32) and per-response `mask_path` npz (masks / valid / dup / object_depths, k-th <sam> span <-> k-th mask; empty
spans keep their index but get no mask loss). Only grounded spans (valid and not a duplicate) get per-object losses.
Decoded-mask matching (when the npz has the service's cand_masks/cand_idx): the reward-time assignment pairs spans
with SAM3 instances by text order and confidence, so the 2nd "child" span was trained toward an arbitrary child.
Instead each span is decoded once without grad and matched one-to-one (greedy by IoU, distinct instances) to the
candidate of its own phrase that its decoded mask overlaps most; a span with best IoU < MATCH_MIN_IOU falls back to
the reward-time instance (if grounded and not taken), so a badly decoded span is still pulled toward an object. The sam / dino / objdep losses then use the matched instance (objdep: cand_depth). The heads are a small replicated fp32 module with their own AdamW; their grads are
all-reduced across ranks before each step.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS_DIR = os.environ.get("COMT_HEADS_DIR", "")   # heads dir of the policy (comt_model.heads.load_heads format); set by the launcher

CHANNELS = ("sam", "gdino", "gdepth")
# 2026-10-23 (user): the head losses train the decoders ONLY. The backbone gets no gradient from them (its visual-token
# behaviour is shaped by the RL reward, incl. the small decode-quality top-ups); COMT_AUX_BACKBONE=1 restores the old
# surrogate that carried the head-loss gradient into the LLM hidden states.
BACKBONE = os.environ.get("COMT_AUX_BACKBONE", "0") == "1"
# v2.20 (2026-11-03, SAM split): COMT_MASK_BACKBONE=1 couples ONLY the SAM mask BCE+Dice to the backbone hidden states of the
# pad tokens (through the frozen SAM3 decoder and the projector, whose parameters this term does not update), weighted
# COMT_MASK_COEF and normalised as mean over responses with a supervised span of the mean over their grounded, non-duplicate
# spans; every other head loss stays detached (BACKBONE). Gated by the reference (SAM3 instance), not by the answer.
MASK_BB = os.environ.get("COMT_MASK_BACKBONE", "0") == "1"
MASK_COEF = float(os.environ.get("COMT_MASK_COEF", "0.05"))
WEIGHTS = {"gdino": 0.3, "gdepth": 0.3, "sam": 0.4, "objdep": 0.3, "sam_empty": float(os.environ.get("COMT_AUX_EMPTY_W", "0.1")),
           "dino_obj": float(os.environ.get("COMT_AUX_DINO_OBJ_W", "0.2"))}   # v2.6: per-object DINO field from the SAM pads (= 0.5 x sam)
N_PAD = 4
N_GDINO = int(os.environ.get("COMT_N_GDINO_PADS", "16"))
MATCH_MIN_IOU = 0.1
# v2.23 (2026-11-08, mask faithfulness; user: 50% of multi-mask answers draw one object twice, 34% of spans miss their object, and
# nothing in the reward sees the DECODED masks). The actor's quality pass now gives every grounded, non-duplicate SAM span a verdict
# from its own decoded mask: "miss" when it overlaps none of the SAM3 instances of its own phrase at >= COMT_DEC_MISS_IOU (empty mask
# included), "dup" when it overlaps an earlier accepted decoded mask of the same image at >= COMT_DEC_DUP_IOU. Such spans get tok_q = -2
# at their start token (junk floor in ray_trainer, never exempt), no quality top-up, and are counted per sample (dec_dup / dec_miss /
# dec_n) for the sequence-level price comt.dec_junk_pen. Both thresholds default 0 = off: byte-identical behaviour.
DEC_DUP_IOU = float(os.environ.get("COMT_DEC_DUP_IOU", "0") or 0)
DEC_MISS_IOU = float(os.environ.get("COMT_DEC_MISS_IOU", "0") or 0)
# v2.24 (2026-11-10, semantic targets; user: the mask losses trained against SELF-matched targets -- 73% of spans matched to the instance
# their own decode already overlapped (IoU 0.85-0.94, ~no gradient), misses reached the phrase instance only through the fallback, ~7%
# got nothing). COMT_MASK_TARGET=phrase: the SAM mask targets (head `sam` loss and the v2.20 backbone mask loss) come from the span's
# OWN phrase: one SAM3 instance -> every span of that phrase gets it (misses corrected, repeated references share it); several -> the
# decoded masks only disambiguate (greedy one-to-one >= MATCH_MIN_IOU), an unmatched span takes the single remaining free instance, and
# with several (or no) free instances the span is ambiguous: COMT_MASK_AMBIG=skip (default) leaves it unsupervised, =service takes the
# reward-time instance if free. dino_obj / objdep keep the decoded-mask matching (_match). Default "decode" = byte-identical behaviour.
MASK_TGT = os.environ.get("COMT_MASK_TARGET", "decode")
MASK_AMBIG = os.environ.get("COMT_MASK_AMBIG", "skip")


def _decoded_verdict(pred, prev, mk, k, dev, miss_thr=DEC_MISS_IOU, dup_thr=DEC_DUP_IOU):
    """v2.23: 'miss' / 'dup' / None for the decoded mask `pred` (bool [256,256]) of span k. prev: accepted decoded masks of earlier
    spans in the same image; mk: the service npz (cand_masks / cand_idx). A phrase without SAM3 candidates cannot be judged (None)."""
    p = pred.flatten()
    if miss_thr > 0 and mk is not None and "cand_idx" in mk and "cand_masks" in mk and k < len(mk["cand_idx"]):
        cands = [int(j) for j in mk["cand_idx"][k] if j >= 0]
        if cands:
            cm = torch.from_numpy(mk["cand_masks"][cands]).to(dev).bool().flatten(1)
            best = ((cm & p[None]).sum(1).float() / ((cm | p[None]).sum(1).float() + 1e-6)).max()
            if float(best) < miss_thr:
                return "miss"
    if dup_thr > 0:
        for q in prev:
            qf = q.flatten()
            if float((qf & p).sum()) / (float((qf | p).sum()) + 1e-6) >= dup_thr:
                return "dup"
    return None



def phrase_targets(mk, preds, dev, skip=(), ambig=MASK_AMBIG, stats=None, min_iou=MATCH_MIN_IOU):
    """v2.24: phrase-conditioned, instance-specific SAM targets. mk: service npz (cand_masks [M,256,256], cand_idx [n,MAX_INST] = the
    SAM3 instances (confidence >= 0.5, confidence order) of the k-th span's OWN phrase, valid, dup, masks = reward-time assignment);
    preds: {k: decoded bool mask [256,256] (torch, on dev)} of the spans to place. -> {k: (instance index, decoded IoU with it or None)}.
    Spans are grouped by candidate set (= one phrase in one image): a single instance goes to every span of the group (a miss is
    corrected, a repeated reference shares it); among several the decoded masks are matched greedily one-to-one (>= min_iou), an
    unmatched span takes the single remaining free instance, and with several (or no) free instances it is ambiguous: ambig ==
    "service" takes the reward-time instance when it is free, anything else leaves the span unsupervised. stats (dict) is updated:
    spans / nocand / single / repeat / dec / free / service / ambig."""
    cm, ci, valid, dup, assigned = mk["cand_masks"], mk["cand_idx"], mk["valid"], mk["dup"], mk["masks"]
    n = min(len(ci), len(valid), len(assigned))
    st = stats if stats is not None else {}
    for key in ("spans", "nocand", "single", "repeat", "dec", "free", "service", "ambig"):
        st.setdefault(key, 0)
    if not len(cm):
        return {}
    cmt = torch.from_numpy(np.asarray(cm)).to(dev).bool().flatten(1)

    def iou(k, j):
        p = preds.get(k)
        if p is None:
            return None
        pf = p.flatten()
        return float((cmt[j] & pf).sum()) / (float((cmt[j] | pf).sum()) + 1e-6)

    groups = {}
    for k in range(n):
        if k in skip:
            continue
        st["spans"] += 1
        cands = tuple(int(j) for j in ci[k] if j >= 0)
        if not cands:
            st["nocand"] += 1
            continue
        groups.setdefault(cands, []).append(k)
    out = {}
    for cands, ks in groups.items():
        if len(cands) == 1:
            for k in ks:
                out[k] = (cands[0], iou(k, cands[0]))
            st["single"] += len(ks); st["repeat"] += len(ks) - 1
            continue
        pairs = sorted(((v, k, j) for k in ks for j in cands for v in [iou(k, j)] if v is not None), reverse=True)
        match, taken = {}, set()
        for v, k, j in pairs:
            if v < min_iou:
                break
            if k in match or j in taken:
                continue
            match[k] = (j, v); taken.add(j)
        st["dec"] += len(match)
        for k in ks:
            if k in match:
                out[k] = match[k]
                continue
            free = [j for j in cands if j not in taken]
            if len(free) == 1:
                out[k] = (free[0], iou(k, free[0])); taken.add(free[0]); st["free"] += 1
                continue
            if ambig == "service" and free and k < len(valid) and valid[k] and not dup[k]:
                a = torch.from_numpy(np.asarray(assigned[k])).to(dev).bool().flatten()
                j = next((j for j in free if bool((cmt[j] == a).all())), None)
                if j is not None:
                    out[k] = (j, iou(k, j)); taken.add(j); st["service"] += 1
                    continue
            st["ambig"] += 1
    return out


def _tid(tok, t):
    v = tok.convert_tokens_to_ids(t)
    return None if v is None or (tok.unk_token_id is not None and v == tok.unk_token_id) else v


def channel_ids(tok):
    """channel -> {start, end, seq (interior ids in order), empty (alternative closing id or None)}; same table as guard_v94."""
    ch = {"sam": {"start": _tid(tok, "<|sam_start|>"), "end": _tid(tok, "<|sam_end|>"), "seq": [_tid(tok, "<|sam_pad|>")] * N_PAD, "empty": _tid(tok, "<|sam_empty|>")},
          "gdepth": {"start": _tid(tok, "<|gdepth_start|>"), "end": _tid(tok, "<|gdepth_end|>"), "seq": [_tid(tok, "<|gdepth_pad|>")] * N_PAD, "empty": None}}
    pads = [_tid(tok, f"<|gdino_pad_{k}|>") for k in range(1, N_GDINO + 1)]
    if any(q is None for q in pads):                                    # legacy single-pad layout (v92 and older)
        pads = [_tid(tok, "<|gdino_pad|>")] * N_PAD
    ch["gdino"] = {"start": _tid(tok, "<|gdino_start|>"), "end": _tid(tok, "<|gdino_end|>"), "seq": pads, "empty": None}
    for c, d in ch.items():
        if d["start"] is None or d["end"] is None or any(q is None for q in d["seq"]):
            raise ValueError(f"actor_aux: channel {c} is missing tokens in this tokenizer")
    return ch


def _unit_rms(z):
    return z / (z.norm(dim=-1, keepdim=True) + 1e-6) * (z.size(-1) ** 0.5)


def gc_rc_loss(pred, Y, w=None):
    """pred, Y: [P, D]; w: [P] soft mask (None = full field)."""
    if w is None:
        mu, p_mu = Y.mean(0, keepdim=True), pred.mean(0, keepdim=True)
        rc = F.cosine_similarity(pred - p_mu, Y - mu, dim=-1).mean()
    else:
        wn = (w / (w.sum() + 1e-6)).unsqueeze(-1)
        mu, p_mu = (wn * Y).sum(0, keepdim=True), (wn * pred).sum(0, keepdim=True)
        rc = (w * F.cosine_similarity(pred - p_mu, Y - mu, dim=-1)).sum() / (w.sum() + 1e-6)
    gc = F.cosine_similarity(p_mu, mu, dim=-1).mean()
    return 0.5 * (1.0 - gc) + 1.0 * (1.0 - rc)


def _mask_grid(mask, g, device):
    """Instance mask [h,w] (uint8/bool) -> soft coverage on the g x g field grid, flattened [g*g]."""
    m = torch.as_tensor(np.asarray(mask), device=device).float()[None, None]
    return F.adaptive_avg_pool2d(m, (g, g)).reshape(-1)


def _split_targets(aux, field):
    """'|'-joined target npz paths (one per image) -> {image index: loaded npz} (missing / unloadable ones left out)."""
    out = {}
    for k, p in enumerate(str(field or "").split("|")):
        t = aux._load(p) if p else None
        if t is not None:
            out[k] = t
    return out


def _span_images(mk, n):
    """Per-span image index from a mask file (v2.7 span_image), zeros for older files."""
    si = mk.get("span_image") if mk is not None else None
    if si is None:
        return [0] * n
    si = [int(x) for x in np.asarray(si).tolist()]
    return si + [0] * max(0, n - len(si))


def render_panel(path, image_path, gt_mask, pred_mask, iou, depth=None, field=None, title=""):
    """PNG panel, 256-px tiles: image | SAM3 instance mask (green) | mask decoded from the span's pads (red) [| decoded depth |
    teacher depth | gdino field residual cosine]. depth = (pred 32x32, teacher 32x32); field = 37x37 cosines in [-1, 1]."""
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    S = 256
    try:
        img = Image.open(image_path).convert("RGB").resize((S, S), Image.BILINEAR)
    except Exception:
        img = Image.new("RGB", (S, S), (40, 40, 40))
    def overlay(mask, color):
        base = np.asarray(img, np.float32)
        m = np.asarray(Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255).resize((S, S), Image.NEAREST)) > 127
        base[m] = 0.45 * base[m] + 0.55 * np.array(color, np.float32)
        return Image.fromarray(base.astype(np.uint8))
    def gray(a, lo=None, hi=None):
        a = np.asarray(a, np.float32); lo = a.min() if lo is None else lo; hi = a.max() if hi is None else hi
        a = (a - lo) / (hi - lo + 1e-6)
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.NEAREST).convert("RGB")
    def heat(a):   # [-1,1] -> blue (negative) / black / orange (positive)
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        rgb = np.zeros(a.shape + (3,), np.float32)
        pos, neg = np.clip(a, 0, 1), np.clip(-a, 0, 1)
        rgb[..., 0] = 255 * pos; rgb[..., 1] = 140 * pos; rgb[..., 2] = 255 * neg
        return Image.fromarray(rgb.astype(np.uint8)).resize((S, S), Image.NEAREST)
    tiles = [("image", img), ("SAM3 instance", overlay(gt_mask, (40, 220, 90))), (f"decoded mask  IoU {iou:.2f}", overlay(pred_mask, (235, 70, 60)))]
    if depth is not None:
        dp, dt = depth
        corr = float(np.corrcoef(dp.reshape(-1), dt.reshape(-1))[0, 1]) if dp.size > 1 else float("nan")
        tiles += [(f"decoded depth  r {corr:.2f}", gray(dp)), ("teacher depth", gray(dt))]
    if field is not None:
        tiles.append((f"gdino field cos  mean {float(np.mean(field)):.2f}", heat(field)))
    W = S * len(tiles); H = S + 40
    canvas = Image.new("RGB", (W, H), (18, 18, 18)); draw = ImageDraw.Draw(canvas)
    for i, (lab, t) in enumerate(tiles):
        canvas.paste(t, (i * S, 40)); draw.text((i * S + 6, 22), lab, fill=(230, 230, 230))
    draw.text((6, 4), title[:140], fill=(255, 255, 255))
    canvas.save(path)
    return path


def _kappa(q, lo, hi):
    return min(1.0, max(0.0, (q - lo) / max(hi - lo, 1e-6)))


def mask_bce_dice(logits, gt):
    """logits, gt: [256,256]. sigmoid CE (mean) + Dice (CoMT anchor_losses, scale 1000)."""
    bce = F.binary_cross_entropy_with_logits(logits, gt)
    p = logits.sigmoid().flatten() / 1000.0
    t = gt.flatten() / 1000.0
    dice = 1 - (2 * (p * gt.flatten()).sum() + 1e-6) / (p.sum() + t.sum() + 1e-6)
    return bce + dice


def depth_rank_loss(pred, teacher, margin=0.1):
    t = pred.new_tensor(teacher)
    dp = pred.view(-1, 1) - pred.view(1, -1)
    closer = ((t.view(-1, 1) - t.view(1, -1)) > 0).float()
    return (F.relu(margin - dp) * closer).sum() / closer.sum().clamp_min(1.0)


def find_spans(ids, ch):
    """ids: 1-D LongTensor (one sequence); ch: channel_ids(). -> {channel: [(start_pos, pad_positions, is_empty)]} for
    well-formed spans (start, the exact interior sequence, then the end token or, for SAM, <|sam_empty|>), in text order."""
    out = {c: [] for c in CHANNELS}
    idl = ids.tolist()
    n = len(idl)
    for c in CHANNELS:
        d = ch[c]
        s, seq, e, m = d["start"], d["seq"], d["end"], d["empty"]
        K = len(seq)
        for i, t in enumerate(idl):
            if t == s and i + K + 1 < n and idl[i + 1:i + 1 + K] == seq:
                close = idl[i + 1 + K]
                if close == e:
                    out[c].append((i, list(range(i + 1, i + 1 + K)), False))
                elif m is not None and close == m:
                    out[c].append((i, list(range(i + 1, i + 1 + K)), True))
    return out


def unpack_packed_to_response(vals, cu_seqlens, attention_mask, response_length, fill):
    """[tok-adv] Map per-token values of a remove-padding micro-batch (vals[nnz], one entry per valid token, rows in
    order, each row = valid prompt tokens then response tokens) to a [B, response_length] tensor over the response
    positions (fill elsewhere). cu_seqlens: [B+1] packed row offsets; attention_mask: [B, prompt_len + response_length]."""
    B = int(attention_mask.shape[0]); prompt_len = int(attention_mask.shape[1]) - int(response_length)
    out = torch.full((B, int(response_length)), fill, dtype=vals.dtype)
    am = attention_mask.detach().cpu(); v = vals.detach().cpu()
    for b in range(B):
        lo, hi = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
        n_prompt = int(am[b, :prompt_len].sum()); n_resp = min(hi - lo - n_prompt, int(response_length))
        if n_resp > 0:
            out[b, :n_resp] = v[lo + n_prompt: lo + n_prompt + n_resp]
    return out


class SamDecoder:
    """Frozen SAM3 decoding a projected slot embedding as a visual prompt (anchor_backbones.py port, with grad)."""

    def __init__(self, device):
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model.geometry_encoders import Prompt
        self.Prompt = Prompt
        self.dev = torch.device(device)
        self.sam3 = build_sam3_image_model(checkpoint_path=os.path.join(os.environ.get("COMT_TEACHERS_DIR", ""), "sam3", "sam3.pt"),
                                           load_from_HF=False, device=str(self.dev)).eval()
        for q in self.sam3.parameters():
            q.requires_grad_(False)
        self.proc = Sam3Processor(self.sam3, device=str(self.dev))

    def _cast(self, v):
        if torch.is_tensor(v):
            return v.to(self.dev)        # fp32 weights + bf16 autocast (SAM3's FFN disables autocast)
        if isinstance(v, dict):
            return {k: self._cast(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(self._cast(x) for x in v)
        if hasattr(v, "__dict__") and v.__class__.__module__.startswith("sam3."):
            for k, x in vars(v).items():
                setattr(v, k, self._cast(x))
        return v

    def to(self, device):
        """the frozen SAM3 sits on CPU outside the actor update (the rollout engine needs the memory)."""
        from sam3.model.sam3_image_processor import Sam3Processor
        if torch.device(device) != self.dev:
            self.dev = torch.device(device)
            self.sam3.to(self.dev)
            self.proc = Sam3Processor(self.sam3, device=str(self.dev))
            if self.dev.type == "cpu":
                torch.cuda.empty_cache()

    @torch.no_grad()
    def image_state(self, img):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            st = self.proc.set_image(img.convert("RGB").resize((256, 256)))
        return self._cast(st)

    def decode(self, state, emb):
        """emb: [256] prompt embedding (grad) -> mask logits [256,256] of the best-scoring query."""
        m = self.sam3
        vp = emb.float().view(1, 1, -1)                                 # [T=1, P=1, C]
        fs = type(self.proc.find_stage)
        find_input = fs(img_ids=torch.zeros(1, dtype=torch.long, device=self.dev),
                        text_ids=torch.zeros(1, dtype=torch.long, device=self.dev),
                        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                        input_points=None, input_points_mask=None)
        geo = self.Prompt(box_embeddings=torch.zeros((0, 1, 4), device=self.dev),
                          box_mask=torch.zeros((1, 0), dtype=torch.bool, device=self.dev))
        bo = self._cast(dict(state["backbone_out"]))
        dummy = vp.new_zeros((1, 1, vp.size(-1)))
        bo["language_features"] = dummy
        bo["language_mask"] = torch.zeros((1, 1), dtype=torch.bool, device=self.dev)
        bo["language_embeds"] = dummy
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prompt, prompt_mask, bo = m._encode_prompt(backbone_out=bo, find_input=find_input, geometric_prompt=self._cast(geo),
                                                      visual_prompt_embed=vp, visual_prompt_mask=torch.zeros((1, 1), dtype=torch.bool, device=self.dev),
                                                      encode_text=False)
            bo, enc, _ = m._run_encoder(backbone_out=bo, find_input=find_input, prompt=prompt, prompt_mask=prompt_mask)
            bo, enc, prompt = self._cast(bo), self._cast(enc), self._cast(prompt)
            out = {"encoder_hidden_states": enc["encoder_hidden_states"], "prev_encoder_out": {"encoder_out": enc, "backbone_out": bo}}
            out, hs = m._run_decoder(memory=out["encoder_hidden_states"], pos_embed=enc["pos_embed"], src_mask=enc["padding_mask"],
                                     out=out, prompt=prompt, prompt_mask=prompt_mask, encoder_out=enc)
            m._run_segmentation_heads(out=out, backbone_out=bo, img_ids=find_input.img_ids, vis_feat_sizes=enc["vis_feat_sizes"],
                                      encoder_hidden_states=out["encoder_hidden_states"], prompt=prompt, prompt_mask=prompt_mask, hs=hs)
        pm = out["pred_masks"].float()                                  # [1, Q, h, w]
        score = out["pred_logits"].float().sigmoid().squeeze(-1)
        if out.get("presence_logit_dec") is not None:
            score = score * out["presence_logit_dec"].float().sigmoid()
        pm = pm[0, int(score[0].argmax())]
        if pm.shape[-2:] != (256, 256):
            pm = F.interpolate(pm[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0]
        return pm


class CoMTAux(nn.Module):
    def __init__(self, tokenizer, device, coef=0.1, use_sam=True, head_lr=1e-5):
        super().__init__()
        from comt_model.heads import load_heads
        self.heads = load_heads(HEADS_DIR, device=device, dtype=torch.float32).train()
        self.coef = float(coef)
        self.tok = channel_ids(tokenizer)
        self.dev = torch.device(device)
        self.sam = SamDecoder(device) if use_sam else None
        self.gpu = torch.device(device)
        self.offload()
        # only the heads used here are optimized (pointer / InfoNCE gist heads stay frozen)
        h = self.heads
        used = [h.gdino_field_decoder, h.gdepth_level_head, h.sam_projector, h.object_depth_head, h.dino_field_decoder]
        self.null = getattr(h.sam_branch, "sam_empty_null", None)      # frozen target of the empty-span latent loss
        self.params = [q for mod in used for q in mod.parameters()]
        for q in self.heads.parameters():
            q.requires_grad_(False)
        for q in self.params:
            q.requires_grad_(True)
        self.opt = torch.optim.AdamW(self.params, lr=head_lr, weight_decay=0.0)
        self._cache, self._sam_states = {}, {}
        # wandb monitor (2026-10-23): every COMT_VIZ_EVERY head updates, rank 0 renders one decode panel into $COMT_AUX_SAVE_DIR/viz
        self.updates = 0
        self._viz_every = int(os.environ.get("COMT_VIZ_EVERY", "10") or 0)
        sd = os.environ.get("COMT_AUX_SAVE_DIR", "")
        self._viz_dir = os.path.join(sd, "viz") if sd else ""
        self._viz_done = -1

    def _load(self, path):
        if not path:
            return None
        if path not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            try:
                self._cache[path] = dict(np.load(path))
            except Exception:
                self._cache[path] = None
        return self._cache[path]

    def compute(self, hidden, ids, cu_seqlens, target_paths, mask_paths, image_paths, scale=1.0):
        """hidden: [nnz,H] (grad), ids: [nnz], cu_seqlens: [B+1]; per-sample path lists; scale: the micro-batch
        loss scale. Each head loss is back-propagated at once into a detached copy of the hidden states (so at most
        one SAM3 decode graph is alive at a time) and into the heads; returns a surrogate whose gradient w.r.t.
        `hidden` equals the accumulated one, to be added to the policy loss before its backward, plus metrics."""
        h = self.heads
        hl = hidden.detach().float().requires_grad_(bool(BACKBONE))   # no grad w.r.t. the hidden states unless the backbone is coupled
        hb = hidden.detach().float().requires_grad_(True) if MASK_BB else None   # v2.20: second copy, mask loss -> backbone only
        bb_jobs, hb_grad = [], None
        jobs = []                                                      # (kind, closure -> scalar loss)
        match_stats = {"spans": 0, "matched": 0, "iou": 0.0, "changed": 0, "fallback": 0}
        tgt_stats = {"iou_sum": 0.0, "iou_n": 0, "miss": 0}                      # v2.24 phrase-target coverage (see phrase_targets)
        for b in range(len(cu_seqlens) - 1):
            lo, hi = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
            spans = find_spans(ids[lo:hi], self.tok)
            if not any(spans.values()):
                continue
            rows = lambda pos, lo=lo: [lo + p for p in pos]
            tgts = _split_targets(self, target_paths[b])          # v2.7: image k <-> k-th target file <-> k-th global block
            Yk = {k: torch.from_numpy(t["field"]).to(self.dev, torch.float32).reshape(-1, t["field"].shape[-1]) for k, t in tgts.items()}
            for j, (_, pos, _) in enumerate(spans["gdino"]):
                if j in Yk:
                    jobs.append(("gdino", lambda r=rows(pos), Y=Yk[j]: gc_rc_loss(h.gdino_field_decoder.decoder(_unit_rms(hl[r])[None])[0], Y)))
            for j, (_, pos, _) in enumerate(spans["gdepth"]):
                if j in tgts:
                    lv = torch.from_numpy(tgts[j]["levels"]).to(self.dev, torch.float32)
                    levels = [lv[q] for q in range(lv.shape[0])]
                    d32 = torch.from_numpy(tgts[j]["depth32"]).to(self.dev, torch.float32)
                    jobs.append(("gdepth", lambda r=rows(pos), L=levels, d=d32: h.gdepth_level_head.loss(hl[r], L, d)))
            sam_spans = spans["sam"]
            empties = {k for k, (_, _, e) in enumerate(sam_spans) if e}
            if self.null is not None and WEIGHTS["sam_empty"] > 0:   # empty spans: pull the pooled latent onto the learned null vector
                for k in empties:
                    jobs.append(("sam_empty", lambda r=rows(sam_spans[k][1]): 1.0 - F.cosine_similarity(hl[r].mean(0), self.null.detach().float(), dim=0)))
            mk = self._load(mask_paths[b])
            if mk is None or len(empties) == len(sam_spans):
                continue
            masks, valid, dup = mk["masks"], mk["valid"], mk["dup"]
            span_img = _span_images(mk, len(sam_spans))
            sts = self._states_for(image_paths[b], span_img, skip=empties)
            od = mk.get("object_depths")
            if sts and "cand_idx" in mk and len(mk["cand_masks"]):
                masks, ok, od = self._match(sts, span_img, hl, sam_spans, rows, mk, masks, match_stats, skip=empties)
            else:
                ok = [k for k in range(min(len(sam_spans), len(valid))) if k not in empties and valid[k] and not dup[k]]
            sam_ok, sam_masks = ok, masks          # spans and targets of the SAM mask losses (head `sam` + v2.20 backbone term)
            if MASK_TGT == "phrase" and sts and "cand_idx" in mk and len(mk["cand_masks"]):   # v2.24: phrase-conditioned targets
                with torch.no_grad():
                    preds = {k: self.sam.decode(sts[int(span_img[k])], h.sam_projector(hl[rows(sam_spans[k][1])].mean(0)[None])[0]) > 0
                             for k in range(min(len(sam_spans), len(mk["cand_idx"]))) if k not in empties and int(span_img[k]) in sts}
                mt = phrase_targets(mk, preds, self.dev, skip=empties, stats=tgt_stats)
                sam_ok = sorted(mt); sam_masks = {k: mk["cand_masks"][mt[k][0]] for k in sam_ok}
                tgt_stats["iou_sum"] += sum(v for _, v in mt.values() if v is not None)
                tgt_stats["iou_n"] += sum(1 for _, v in mt.values() if v is not None)
                tgt_stats["miss"] += sum(1 for _, v in mt.values() if v is not None and v < 0.1)
            if not ok and not sam_ok:
                continue
            srows = {k: rows(sam_spans[k][1]) for k in sorted(set(ok) | set(sam_ok))}
            if self._viz_due():
                self._maybe_render(hl, spans, rows, ok, masks, span_img, sts, image_paths[b], tgts, Yk)
            # v2.6: per-object DINO field from the same 4 SAM pads (the merged local token): masked-field reconstruction
            # through dino_field_decoder, weights = the matched instance mask on the field grid of the span's image
            if WEIGHTS["dino_obj"] > 0:
                for k in ok:
                    Y = Yk.get(int(span_img[k]))
                    if Y is None:
                        continue
                    w = _mask_grid(masks[k], int(round(Y.shape[0] ** 0.5)), self.dev)
                    if float(w.sum()) >= 1e-3:
                        jobs.append(("dino_obj", lambda r=srows[k], Y=Y, w=w: gc_rc_loss(h.dino_field_decoder.decoder(_unit_rms(hl[r])[None])[0], Y, w)))
            # object depth ranking among grounded objects of the SAME image (v2.7: depths are rank-normalised per image)
            if od is not None:
                for img_k in sorted({int(span_img[k]) for k in ok}):
                    okk = [k for k in ok if int(span_img[k]) == img_k]
                    if len(okk) >= 2:
                        jobs.append(("objdep", lambda ok=okk, sr=srows, t=[float(od[k]) for k in okk]: depth_rank_loss(
                            torch.cat([h.object_depth_head(hl[sr[k]].mean(0)[None]).view(1) for k in ok]), t)))
            # SAM mask through frozen SAM3 (image state of the span's image); v2.24: sam_ok / sam_masks (= ok / masks unless MASK_TGT=phrase)
            for k in sam_ok:
                st = sts.get(int(span_img[k]))
                if st is None:
                    continue
                gt = torch.from_numpy(np.asarray(sam_masks[k])).float().to(self.dev)
                jobs.append(("sam", lambda r=srows[k], st=st, gt=gt: mask_bce_dice(
                    self.sam.decode(st, h.sam_projector(hl[r].mean(0)[None])[0]), gt)))
                if hb is not None:   # v2.20: the same span, graded into the backbone copy of the hidden states
                    bb_jobs.append((b, lambda r=srows[k], st=st, gt=gt: mask_bce_dice(self.sam.decode(st, h.sam_projector(hb[r].mean(0)[None])[0]), gt)))
        counts = {k: sum(j[0] == k for j in jobs) for k in WEIGHTS}
        sums = {k: 0.0 for k in WEIGHTS}
        for kind, fn in jobs:
            l = fn()
            sums[kind] += float(l.detach())
            if not l.requires_grad:      # decoupled mode: a backbone-only loss (the empty-latent pull has no head parameters) is logged, not trained
                continue
            (l * (scale * self.coef * WEIGHTS[kind] / counts[kind])).backward()
        metrics = {}
        if bb_jobs:   # v2.20 backbone mask loss: mean over responses with a supervised span of the mean over their spans; grads w.r.t. hb only
            per = {}
            for b, _ in bb_jobs:
                per[b] = per.get(b, 0) + 1
            tot = 0.0
            for b, fn in bb_jobs:
                l = fn(); tot += float(l.detach())
                g, = torch.autograd.grad(l * (scale * MASK_COEF / (per[b] * len(per))), hb)
                hb_grad = g if hb_grad is None else hb_grad + g
            metrics["comt/mask_bb_loss"] = tot / len(bb_jobs); metrics["comt/mask_bb_n"] = float(len(bb_jobs)); metrics["comt/mask_bb_rows"] = float(len(per))
            metrics["comt/hgrad_mask_norm"] = float(hb_grad.norm())
        if match_stats["spans"]:
            metrics["comt/match_frac"] = match_stats["matched"] / match_stats["spans"]
            metrics["comt/match_fallback_frac"] = match_stats["fallback"] / match_stats["spans"]
            metrics["comt/match_changed_frac"] = match_stats["changed"] / max(1, match_stats["matched"])
            if match_stats["matched"]:
                metrics["comt/match_iou"] = match_stats["iou"] / match_stats["matched"]
        for k in WEIGHTS:
            if counts[k]:
                metrics[f"comt/{k}_loss"] = sums[k] / counts[k]
            metrics[f"comt/{k}_n"] = float(counts[k])
        metrics["comt/aux_backbone"] = float(bool(BACKBONE)); metrics["comt/mask_backbone"] = float(bool(MASK_BB))
        if MASK_TGT == "phrase":   # v2.24: supervised spans (n), corrective misses (decoded IoU < 0.1 with the target), coverage breakdown
            for key in ("spans", "nocand", "single", "repeat", "dec", "free", "service", "ambig", "miss"):
                metrics[f"comt/mask_tgt_{key}"] = float(tgt_stats.get(key, 0))
            n_t = sum(tgt_stats.get(key, 0) for key in ("single", "dec", "free", "service"))
            metrics["comt/mask_tgt_n"] = float(n_t)
            if tgt_stats["iou_n"]:
                metrics["comt/mask_tgt_iou"] = tgt_stats["iou_sum"] / tgt_stats["iou_n"]
        surr = None
        if hl.grad is not None:                                        # BACKBONE: every head loss reaches the LLM (old behaviour)
            surr = (hidden.float() * hl.grad).sum()
        if hb_grad is not None:                                        # v2.20: the mask loss alone reaches the LLM
            s2 = (hidden.float() * hb_grad).sum(); surr = s2 if surr is None else surr + s2
        if surr is None:                                               # decoupled (default): heads learn, the LLM loss is untouched
            return hidden.sum() * 0.0, metrics
        return surr, metrics

    @torch.no_grad()
    def quality(self, hidden, ids, cu_seqlens, target_paths, mask_paths=None, image_paths=None, tok_q=False):
        """Decode-and-verify quality (reward v2.5/v2.6 top-ups), per sample, NaN where not computable:
          gdino   residual cosine between the DINOv2 field reconstructed from the first gdino block and the teacher field
          gdepth  Pearson r between the 32x32 depth map reconstructed from the first gdepth block and the teacher map
          local   kappa_loc in [0,1]: mean over the SAM spans of 0.5 (kappa_mask + kappa_dino_obj) for object spans
                  (decoded SAM3 mask IoU with the span's instance; mask-weighted residual cosine of the per-object field)
                  and kappa_empty for <|sam_empty|> spans (cosine of the pooled latent to the null latent)
          mask_iou, dino_obj, empty   the raw means behind kappa_loc (logging)
        v2.7: target files are per image ('|'-joined), block j of a global channel is verified against image j.
        tok_q=True additionally returns tok_packed / tok_type_packed (per-token span quality, see below)."""
        from .grounding_v2 import Q_D, Q_DOBJ, Q_EMPTY, Q_G, Q_MASK
        h = self.heads
        B = len(cu_seqlens) - 1
        out = {k: torch.full((B,), float("nan")) for k in ("gdino", "gdepth", "local", "mask_iou", "dino_obj", "empty")}
        if DEC_DUP_IOU > 0 or DEC_MISS_IOU > 0:   # v2.23: shipped only when a decoded-mask rule is on
            out.update({k: torch.zeros((B,)) for k in ("dec_dup", "dec_miss", "dec_n")})
        # [tok-adv, 2026-10-24] per-token quality at the START token of every span, packed like `ids` (NaN = none):
        #   type 1 SAM span: grounded & not duplicate -> 0.5 + 0.5*kappa_mask (0.5 if the mask IoU is not computable),
        #                    ungrounded or duplicate -> -1 (junk); <|sam_empty|> spans are left NaN
        #   type 2 gdino block j: kappa_g of block j   type 3 gdepth block j: kappa_d of block j
        # Consumed by ray_trainer._comt_token_advantage (zero-mean within the prompt group); ignored unless COMT_TOK_ADV=1.
        n_tok = int(ids.shape[0])
        want_tok = bool(tok_q)
        tok_q, tok_t = torch.full((n_tok,), float("nan")), torch.zeros((n_tok,), dtype=torch.int8)
        if want_tok:                                   # opt-in: existing callers get exactly the pre-existing keys
            out["tok_packed"], out["tok_type_packed"] = tok_q, tok_t
        qg, qd = out["gdino"], out["gdepth"]
        hl = hidden.detach().float()
        mask_paths = list(mask_paths or []); image_paths = list(image_paths or [])
        for b in range(B):
            lo, hi = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
            spans = find_spans(ids[lo:hi], self.tok)
            rows = lambda pos, lo=lo: [lo + p for p in pos]
            tgts = _split_targets(self, target_paths[b]) if b < len(target_paths) else {}
            Yk = {k: torch.from_numpy(t["field"]).to(self.dev, torch.float32).reshape(-1, t["field"].shape[-1]) for k, t in tgts.items()}
            # ---- local spans ----
            sam_spans = spans["sam"]
            if sam_spans:
                kappas, ious, dobjs, emps = [], [], [], []
                mk = self._load(mask_paths[b]) if b < len(mask_paths) and mask_paths[b] else None
                kept, dec = {}, {"dup": 0, "miss": 0, "n": 0}   # v2.23: accepted decoded masks per image; verdict counts
                span_img = _span_images(mk, len(sam_spans))
                empties = {k for k, (_, _, e) in enumerate(sam_spans) if e}
                sts = self._states_for(image_paths[b] if b < len(image_paths) else "", span_img, skip=empties)
                for k, (s0, pos, is_empty) in enumerate(sam_spans):
                    r = rows(pos); p0 = lo + s0
                    if is_empty:
                        if self.null is not None:
                            e = float(F.cosine_similarity(hl[r].mean(0), self.null.detach().float(), dim=0))
                            emps.append(e); kappas.append(_kappa(e, *Q_EMPTY))
                        continue
                    if mk is None or k >= len(mk["valid"]):
                        continue
                    if not mk["valid"][k] or mk["dup"][k]:
                        tok_q[p0], tok_t[p0] = -1.0, 1               # ungrounded / duplicate spans: no quality, junk-priced
                        continue
                    tok_q[p0], tok_t[p0] = 0.5, 1
                    parts = []
                    st = sts.get(int(span_img[k])); Y = Yk.get(int(span_img[k]))
                    if st is not None:
                        pred = self.sam.decode(st, h.sam_projector(hl[r].mean(0)[None])[0]) > 0
                        if DEC_DUP_IOU > 0 or DEC_MISS_IOU > 0:   # v2.23: decoded-mask verdict
                            dec["n"] += 1
                            v = _decoded_verdict(pred, kept.get(int(span_img[k]), []), mk, k, self.dev)
                            if v is not None:
                                dec[v] += 1
                                tok_q[p0] = -2.0            # junk, never exempt; no quality top-up for this span
                                continue
                            kept.setdefault(int(span_img[k]), []).append(pred)
                        gtm = torch.from_numpy(mk["masks"][k]).to(self.dev).bool()
                        iou = float((pred & gtm).sum() / ((pred | gtm).sum() + 1e-6))
                        ious.append(iou); parts.append(_kappa(iou, *Q_MASK))
                        tok_q[p0] = 0.5 + 0.5 * _kappa(iou, *Q_MASK)
                    if Y is not None:
                        w = _mask_grid(mk["masks"][k], int(round(Y.shape[0] ** 0.5)), self.dev)
                        if float(w.sum()) >= 1e-3:
                            pred_f = h.dino_field_decoder.decoder(_unit_rms(hl[r])[None])[0]
                            wn = (w / (w.sum() + 1e-6)).unsqueeze(-1)
                            mu, p_mu = (wn * Y).sum(0, keepdim=True), (wn * pred_f).sum(0, keepdim=True)
                            rc = F.cosine_similarity(pred_f - p_mu, Y - mu, dim=-1)
                            d = float((w * rc).sum() / (w.sum() + 1e-6))
                            dobjs.append(d); parts.append(_kappa(d, *Q_DOBJ))
                    if parts:
                        kappas.append(sum(parts) / len(parts))
                if kappas:
                    out["local"][b] = sum(kappas) / len(kappas)
                if ious:
                    out["mask_iou"][b] = sum(ious) / len(ious)
                if dobjs:
                    out["dino_obj"][b] = sum(dobjs) / len(dobjs)
                if emps:
                    out["empty"][b] = sum(emps) / len(emps)
                if "dec_n" in out:   # v2.23
                    out["dec_dup"][b], out["dec_miss"][b], out["dec_n"][b] = float(dec["dup"]), float(dec["miss"]), float(dec["n"])
            # ---- global blocks: block j <-> image j; the sample's value is the mean over the verifiable blocks ----
            vg = []
            for j, (s0, pos, _) in enumerate(spans["gdino"]):
                Y = Yk.get(j)
                if Y is None:
                    continue
                pred = h.gdino_field_decoder.decoder(_unit_rms(hl[rows(pos)])[None])[0]
                vg.append(F.cosine_similarity(pred - pred.mean(0, keepdim=True), Y - Y.mean(0, keepdim=True), dim=-1).mean().item())
                tok_q[lo + s0], tok_t[lo + s0] = _kappa(vg[-1], *Q_G), 2
            if vg:
                qg[b] = sum(vg) / len(vg)
            vd = []
            for j, (s0, pos, _) in enumerate(spans["gdepth"]):
                t = tgts.get(j)
                if t is None:
                    continue
                lv = torch.from_numpy(t["levels"]).to(self.dev, torch.float32)
                levels = [lv[q] for q in range(lv.shape[0])]
                d32 = torch.from_numpy(t["depth32"]).to(self.dev, torch.float32).reshape(-1)
                pred = h.gdepth_level_head.dense(hl[rows(pos)], levels).reshape(-1)
                pc, tc = pred - pred.mean(), d32 - d32.mean()
                vd.append(((pc * tc).sum() / (pc.norm() * tc.norm() + 1e-6)).item())
                tok_q[lo + s0], tok_t[lo + s0] = _kappa(vd[-1], *Q_D), 3
            if vd:
                qd[b] = sum(vd) / len(vd)
        return out

    def _sam_state(self, path):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        if path not in self._sam_states:
            try:
                img = Image.open(path).convert("RGB")
                if max(img.size) > 4096:            # v3mi has images up to 176 MP; SAM3 works at 1024 px anyway
                    img.thumbnail((4096, 4096), Image.LANCZOS)
                st = self.sam.image_state(img)
            except Exception:
                st = None
            if len(self._sam_states) >= 8:
                self._sam_states.clear()
            self._sam_states[path] = st
        return self._sam_states[path]

    @torch.no_grad()
    def _states_for(self, image_field, span_img, skip=()):
        """{image index: SAM3 image state} for the images referenced by the (non-skipped) spans; image_field is the
        '|'-joined image paths of the sample. Empty when SAM3 is off."""
        if self.sam is None or not image_field:
            return {}
        paths = str(image_field).split("|")
        out = {}
        for k, ki in enumerate(span_img):
            ki = int(ki)
            if k in skip or ki < 0 or ki >= len(paths) or ki in out or not paths[ki]:
                continue
            out[ki] = self._sam_state(paths[ki])
        return {k: v for k, v in out.items() if v is not None}

    def _match(self, sts, span_img, hl, sam_spans, rows, mk, assigned, stats, skip=()):
        """-> masks [n,256,256] (matched instance per span), ok (matched span ids), od (matched instance depths).
        sts: {image index: SAM3 state}; span_img[k]: the image each span was grounded in (v2.7, 0 for old files).
        skip: span indices that get no instance (the <|sam_empty|>-closed spans)."""
        cm, ci = mk["cand_masks"], mk["cand_idx"]
        cd = mk.get("cand_depth")
        n = min(len(sam_spans), len(ci))
        cmt = torch.from_numpy(cm).to(self.dev).bool().flatten(1)                     # [M, 256*256]
        pairs = []
        for k in range(n):
            cands = [int(j) for j in ci[k] if j >= 0]
            st = sts.get(int(span_img[k]))
            if not cands or k in skip or st is None:
                continue
            stats["spans"] += 1
            pred = self.sam.decode(st, self.heads.sam_projector(hl[rows(sam_spans[k][1])].mean(0)[None])[0]) > 0
            p = pred.flatten()[None]
            inter = (cmt[cands] & p).sum(1).float()
            iou = inter / ((cmt[cands] | p).sum(1).float() + 1e-6)
            pairs += [(float(iou[t]), k, cands[t]) for t in range(len(cands))]
        pairs.sort(reverse=True)
        match, taken = {}, []
        for iou, k, j in pairs:
            if iou < MATCH_MIN_IOU:
                break
            if k in match or any(j == t or float((cmt[j] & cmt[t]).sum() / ((cmt[j] | cmt[t]).sum() + 1e-6)) >= 0.5 for t in taken):
                continue
            match[k] = (j, iou); taken.append(j)
        valid, dup = mk["valid"], mk["dup"]
        for k in range(n):   # fallback: the reward-time instance, i.e. the same candidate index it was assigned
            if k in match or k in skip or not (k < len(valid) and valid[k] and not dup[k]):
                continue
            a = torch.from_numpy(assigned[k]).to(self.dev).bool().flatten()
            j = next((int(j) for j in ci[k] if j >= 0 and bool((cmt[int(j)] == a).all())), None)
            if j is None or any(j == t or float((cmt[j] & cmt[t]).sum() / ((cmt[j] | cmt[t]).sum() + 1e-6)) >= 0.5 for t in taken):
                continue
            match[k] = (j, None); taken.append(j); stats["fallback"] += 1
        masks = np.zeros((max(n, 1), 256, 256), np.uint8)
        od = np.zeros(max(n, 1), np.float32)
        for k, (j, iou) in match.items():
            masks[k] = cm[j]
            od[k] = float(cd[j]) if cd is not None and j < len(cd) else 0.0
            if iou is None:
                continue
            stats["matched"] += 1; stats["iou"] += iou
            a = assigned[k] if k < len(assigned) else None
            if a is None or not a.any() or float(((a > 0) & (cm[j] > 0)).sum() / (((a > 0) | (cm[j] > 0)).sum() + 1e-6)) < 0.5:
                stats["changed"] += 1
        return masks, sorted(match), (od if cd is not None else None)

    def offload(self):
        if self.sam is not None:
            self.sam.to("cpu")
        self._sam_states = {}

    def onload(self):
        if self.sam is not None:
            self.sam.to(self.gpu)

    def step(self, grad_clip=1.0):
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            ws = dist.get_world_size()
            for q in self.params:
                if q.grad is None:
                    q.grad = torch.zeros_like(q)
                dist.all_reduce(q.grad)
                q.grad.div_(ws)
        gn = torch.nn.utils.clip_grad_norm_(self.params, grad_clip)
        self.updates += 1
        if not torch.isfinite(gn):   # skip, like the actor's own non-finite guard
            self.opt.zero_grad(set_to_none=True)
            return float(gn)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return float(gn)

    def _viz_due(self):
        if not self._viz_dir or self._viz_every <= 0 or self._viz_done == self.updates or self.updates % self._viz_every != 0:
            return False
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return False
        except Exception:
            pass
        return True

    @torch.no_grad()
    def _maybe_render(self, hl, spans, rows, ok, masks, span_img, sts, image_field, tgts, Yk):
        """Render the decode panel for this sample if one is due: first grounded span with a SAM3 state, plus the first depth
        block and gdino block that have a teacher target. Never raises."""
        try:
            h = self.heads
            k = next((k for k in ok if sts.get(int(span_img[k])) is not None), None)
            if k is None:
                return
            paths = str(image_field or "").split("|"); ki = int(span_img[k])
            st = sts[ki]
            pred = (self.sam.decode(st, h.sam_projector(hl[rows(spans["sam"][k][1])].mean(0)[None])[0]) > 0).cpu().numpy()
            gt = np.asarray(masks[k]) > 0
            iou = float((pred & gt).sum() / ((pred | gt).sum() + 1e-6))
            depth = None
            for j, (_, pos, _) in enumerate(spans["gdepth"]):
                if j in tgts:
                    lv = torch.from_numpy(tgts[j]["levels"]).to(self.dev, torch.float32)
                    dp = h.gdepth_level_head.dense(hl[rows(pos)], [lv[q] for q in range(lv.shape[0])]).cpu().numpy()
                    depth = (dp, np.asarray(tgts[j]["depth32"], np.float32)); break
            field = None
            for j, (_, pos, _) in enumerate(spans["gdino"]):
                if j in Yk:
                    Y = Yk[j]; pr = h.gdino_field_decoder.decoder(_unit_rms(hl[rows(pos)])[None])[0]
                    rc = F.cosine_similarity(pr - pr.mean(0, keepdim=True), Y - Y.mean(0, keepdim=True), dim=-1)
                    g = int(round(Y.shape[0] ** 0.5)); field = rc.reshape(g, g).cpu().numpy(); break
            os.makedirs(self._viz_dir, exist_ok=True)
            out = os.path.join(self._viz_dir, f"update{self.updates:05d}.png")
            render_panel(out, paths[ki] if ki < len(paths) else "", gt, pred, iou, depth=depth, field=field,
                         title=f"update {self.updates} | span {k} img {ki} | mask IoU {iou:.2f}")
            self._viz_done = self.updates
        except Exception as exc:
            print(f"[comt_viz] skipped: {exc}", flush=True)
            self._viz_done = self.updates

    def state_dict_heads(self):
        return {k: v.detach().cpu() for k, v in self.heads.state_dict().items()}
