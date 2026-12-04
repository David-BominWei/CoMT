"""Grounding reward v2.1: reward grounding QUALITY, not quantity.

v1 paid +0.10 * min(#distinct SAM3-findable objects, 3)/3; RL learned to ground large, salient, easy objects (people,
floors, fridges) instead of the asked-about ones (share of object spans on the counted target fell 0.19 -> 0.07), and
CV-Bench counting dropped. v2.1:

  extraction (one gpt-4o-mini call per response): the question's explicit target entities, and per <sam> span its
      phrase, whether it is an instance of an explicit target, and a soft relevance score p in [0,1]
      (how useful the object is as visual evidence for answering; NOT used as a gate)
  per grounded span k (instance-aware SAM3 assignment as in v1):
      s_k  spatial specificity: 1 for mask area <= 10% of the image, linear to 0 at >= 50%
      h_k  detectability normalization: 1 - 0.2 * SAM3 confidence (range 0.8-1.0: no strong pull to uncertain detections)
  loc  = (1/N) sum_k s_k h_k (0.5 + 0.5 p_k)     localization quality of every grounded object, softly downweighted
                                                 (never zeroed) for low-relevance spans
  tgt  = explicit-target instance coverage       per question target t SAM3 can find (N_t instances, <= 10):
                                                 min(1, #grounded spans matching an instance of t / N_t), averaged;
                                                 0 when no explicit target is findable (no bonus, no penalty)
  rel  = (1/N) sum_k p_k                         soft relevance bonus (grounded spans only)
  red  = 1/(M(M-1)) sum_{i!=j} IoU(M_i, M_j)     mean pairwise IoU over the M distinct grounded masks (0 if M < 2);
                                                 a small mask inside a big one has low IoU -> little penalty
  reward = correct * [W_GDINO*gdino + (non-math: W_GDEPTH*gdepth + W_LOC*loc + W_TGT*tgt + W_REL*rel)]
           - W_RED*red - W_DUP*n_dup - W_UNGROUNDED*n_ungrounded
  (N = number of <sam> spans; same-instance duplicates keep the explicit W_DUP penalty and are excluded from red;
   positive part paid only for a correct answer, penalties always; nothing depends on grounding order)
"""
import json
import re

import numpy as np

from .grounding import MATH_LIKE_DOMAINS, W_DUP, W_GDEPTH, W_GDINO, W_UNGROUNDED, DUP_IOU, span_counts
from .phrases import SPAN_RE, mark_spans, sam_empty_flags
from .teachers import mask_iou

W_LOC, W_TGT, W_REL, W_RED = 0.05, 0.06, 0.04, 0.05
W_BASE, K_BASE = 0.04, 2.0   # (v2.2, superseded by the v2.3 exploration bonus)
LAM_Q, LAM_E, LAM_T = 0.06, 0.04, 0.06   # v2.3: object quality, bounded exploration bonus, explicit-target coverage
REL_MIN = 0.5                            # an object counts as "relevant" for the exploration bonus if Rel >= REL_MIN
W_EXTRA_GLOBAL = 0.02        # per gdino/gdepth span beyond one per image (v2.2)
# v2.5 (2026-10-23, user's organisation): R_ground = R_gdino + c (R_depth + R_local) - R_penalize.
#   R_gdino = LAM_G * g_gdino * [RHO_MIN + (1-RHO_MIN) c kappa_g]   presence floor on every finished response (thesis anchor); the
#            reconstruction top-up only when the answer is correct (user 2026-10-23 05:05)
#   R_depth = LAM_D * g_gdepth * [RHO_MIN + (1-RHO_MIN) kappa_d]   natural-image domains only, gated by correctness
#   kappa = clip((q - q_lo)/(q_hi - q_lo), 0, 1) is the decode-and-verify quality of the block (actor heads vs the teacher:
#   gdino = residual cosine of the reconstructed DINOv2 field, depth = Pearson r of the reconstructed 32x32 depth map).
#   reward_v2 pays the emission floor (RHO_MIN part); the trainer adds the quality top-up after the old-log-prob pass
#   (ray_trainer._comt_quality_topup), because the judge sees text only.
LAM_G = 0.10
LAM_D = 0.10
RHO_MIN = 0.8                # user 2026-10-23 02:35: decode quality is a small top-up (20%); presence/relation to the question is the bulk
Q_G = (0.0, 0.8)             # residual-cosine thresholds: floor-only at <= 0, full gdino top-up at >= 0.8; the top-up is paid for CORRECT answers only (user 05:05)
Q_D = (0.5, 0.9)             # depth-map Pearson r thresholds
# v2.6 (2026-10-23, local tokens = SAM object spans, <|sam_empty|> absence claims, <point> markers):
#   R_local = LAM_L * s * [RHO_MIN + (1-RHO_MIN) kappa_loc],  s = 0.5 (Q + C)   (natural domains, gated by correctness)
#     Q = mean specificity*detectability*relevance over grounded objects; C = count-aware coverage of the question's
#     targets: a counted target needs E = min(GT count, COUNT_CAP) distinct grounded instances when the answer is right,
#     any other target one; a target SAM3 cannot find counts as covered by a correct <|sam_empty|> claim.
#     kappa_loc (trainer top-up, from the actor's decode): object spans 0.5 (kappa_mask + kappa_dino_obj), empty spans
#     kappa_empty; kappa_mask = decoded-mask IoU with the span's instance (Q_MASK), kappa_dino_obj = mask-weighted residual
#     cosine of the per-object DINOv2 field (Q_DOBJ), kappa_empty = cosine of the pooled latent to the null latent (Q_EMPTY).
#   R_pen = LAM_J * min(J, J_CAP),  J = ungrounded + duplicates + EMPTY_BAD_UNITS * false absence claims + points beyond
#     point_free + global blocks beyond one per image.
LAM_L = 0.15
LAM_J = 0.05                 # user 2026-10-23 03:15: the junk price must be able to exceed the grounding credit (anti-hacking):
J_CAP = 10                   # up to -0.50 vs at most +0.35 credit; a response that sprays spans ends below a span-free one
EMPTY_BAD_UNITS = 1          # v2.9: a false absence claim and a hallucinated object span are the same kind of error (merged into X)
LAM_PT = 0.02                # v2.10: credit for a <point> that re-mentions a grounded QUESTION-TARGET object (natural, under c), at most PT_CAP
PT_CAP = 1
Q_MASK = (0.2, 0.8)          # decoded-mask IoU (ck300 median 0.25 -> 0.08; room to improve)
Q_DOBJ = (0.0, 0.8)          # per-object residual cosine, same scale as Q_G
Q_EMPTY = (0.5, 0.9)
EMPTY_LOW_CONF = 0.3         # v2.8/2.9: the service's low-confidence pass; evidence per span = found (>= 0.5) / unsure (0.3 only) / none
# v2.9 (2026-10-23 04:10, user): one evidence rule for every SAM span. Object span: found -> grounded (credit) or duplicate
#   (junk); unsure -> neutral; none -> contradicted (junk). Absence span: found -> contradicted (junk); unsure -> neutral;
#   none -> confirmed (covers its target). X = contradicted claims of both kinds, one unit each. Duplicates are never forgiven
#   (re-mention an object with <point>). Pointers: +LAM_PT per pointer resolved to a grounded object (<= PT_CAP), one junk
#   unit per pointer resolved to nothing. J = X + D + wrong pointers + extra global blocks. Span tokens after </think> are
#   a FORMAT failure (judge), not junk.
H_RANGE = 0.2          # detectability normalization h in [0.8, 1.0]: removes the easy-object edge without favoring uncertain detections
AREA_LO, AREA_HI = 0.10, 0.50
MAX_INST = 10
# v2.12 (2026-10-30, user: restart from cumulative step 150): three opt-in rules, reward_v2 kwargs that default OFF so the
# v2.11 numbers are byte-identical unless the launcher sets BIND_GLOBAL / DUP_FREE / EMPTY_NOPHRASE.
#   bind_global   a gdino / gdepth block counts toward g_gdino / g_gdepth only when it is BOUND to a distinct image: the first
#                 block of a kind binds to image 0 unless an image cue ("Image 2", "second image", "right image") sits in the
#                 IMG_CUE_WINDOW chars before it; every later block needs a cue naming an image no earlier block of that kind
#                 used; a gdepth block without a cue inherits the image of the nearest bound gdino block before it (the SFT
#                 template "Image k at a glance: [G] Depth layout: [D]"). Unbound blocks are junk (n_extra). For n_img == 1
#                 this is exactly the v2.11 count. Why: the decay run copied the gdino block into the depth-prefix slot of
#                 2-image prompts (268 of 280 rows by step 300) because min(n_gdino, n_img)/n_img paid a 2nd block anywhere.
#   dup_free=k    the first k duplicate-instance spans of a response are neutral instead of junk. A span is a "duplicate"
#                 only when SAM3's instance pool for its phrase is exhausted, which is also what happens when the model counts
#                 more objects than SAM3 found (per-image counting narration at steps 1-30: 2.5 dups per row vs 0.4).
#   empty_nophrase  a <|sam_empty|> claim whose span the extractor could not name is junk (steps 281-300: 42 of 47 empties
#                 were phrase-less, i.e. unverifiable and free).
IMG_CUE_RE = re.compile(r"(?:(first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:image|picture|photo|frame))"
                        r"|(?:(?:image|picture|photo|frame|img)\s*#?\s*([1-4]))"
                        r"|(?:(left|right)\s+(?:image|picture|photo|frame))", re.I)
IMG_ORD = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "left": 0, "right": 1}
IMG_CUE_WINDOW = 80
# v2.13 (2026-10-30, hallucination analysis): three more opt-in rules (reward_v2 kwargs, default OFF).
#   zero_gt_contra  single-image counting prompt whose ground truth is 0: an object span linked to a question target is a
#                   contradiction whatever SAM3 says (SAM3 segments the nearest look-alike: "dark blue step" for 0 steps,
#                   "cat figurine" for 0 cats; it grounded 83% of the fabricated spans on PerceptionBench's hallucination
#                   items). The span loses grounded/dup status (no credit) and is priced as ungrounded (one junk unit).
#                   A text-only rule ("the question's own phrase finds nothing") misfires on 23% of legitimate spans
#                   (abstract targets: "region 1", "person2"), so the ground truth is the only safe authority.
#   first_span_miss=k  k extra junk units when the FIRST object span of the response is contradicted (nothing even at low
#                   confidence): at steps 281-300 the surviving ungrounded spans were the SFT opening span after the depth
#                   block naming unsegmentable things (text, UI, posters); a 0.05 miss stays below the span's expected credit.
#   lam_abs         + lam_abs * c * [a NAMED absence claim on a question target is confirmed] (natural domains): the
#                   counterpart of empty_nophrase, so a verifiable absence claim earns more than an unverifiable one.

PROMPT = """A vision-language model answered a question about an image. In its reasoning, each marker [OBJ1], \
[OBJ2], ... is where it grounded ONE specific object or region of the image.

Question:
\"\"\"
{question}
\"\"\"

Reasoning:
\"\"\"
{text}
\"\"\"

Return JSON with:
- "targets": the physical objects/entities the question explicitly names or asks about, as short noun phrases usable \
as segmentation prompts (e.g. ["hat"] for "How many hats are there?", ["red car", "tree"] for "Is the red car left of \
the tree?"). Use [] if the question names no physical object.
- "spans": one entry per marker, {{"k": <marker number>, "phrase": <the object it refers to as a 1-4 word noun phrase, \
or null if it refers to no specific object>, "category": <the object's plain category as a 1-2 word common noun that \
works alone as a segmentation prompt, e.g. "visor" for "dark visor with a white logo", "child" for "child in a blue life \
jacket", "table" for "round white piece of furniture"; null if phrase is null>, "target": <the entry of "targets" this object is an instance of, or null>, \
"where": <where the reasoning places this object in the image, as one of "top-left", "top", "top-right", "left", \
"center", "right", "bottom-left", "bottom", "bottom-right"; null if the reasoning gives no location for it>, \
"relevance": <number in [0,1]: how useful this object is as visual evidence for answering the question; objects not \
named in the question can still be highly relevant (e.g. a reference object for a spatial relation, a label the answer \
depends on); plain scene background that does not bear on the answer is low>}}.

JSON only."""


def build_prompt(question, text, max_chars=6000):
    marked, n = mark_spans(text)
    if n == 0:
        return None, 0
    if len(marked) > max_chars:
        first = marked.find("[OBJ1]")
        marked = marked[max(0, first - 1500): max(0, first - 1500) + max_chars]
    return PROMPT.format(question=(question or "")[:1500], text=marked), n


def parse_answer(ans, n):
    """-> targets[list[str]], spans[list of {phrase, target, p}] (length n)."""
    spans = [{"phrase": None, "category": None, "target": None, "p": 0.0, "where": None} for _ in range(n)]
    targets = []
    m = re.search(r"\{.*\}", ans or "", re.S)
    if not m:
        return targets, spans
    try:
        d = json.loads(m.group(0))
    except Exception:
        return targets, spans
    targets = [t.strip()[:60] for t in d.get("targets") or [] if isinstance(t, str) and t.strip()][:4]
    for e in d.get("spans") or []:
        try:
            k = int(e.get("k")) - 1
        except Exception:
            continue
        if not 0 <= k < n:
            continue
        ph = e.get("phrase")
        tg = e.get("target") if isinstance(e.get("target"), str) and e.get("target") in targets else None
        try:
            p = float(np.clip(float(e.get("relevance", 0.0)), 0.0, 1.0))
        except Exception:
            p = 0.0
        spans[k] = {"phrase": ph.strip()[:60] if isinstance(ph, str) and ph.strip() and ph.strip().lower() not in ("null", "none") else None,
                    "category": (e["category"].strip()[:30] if isinstance(e.get("category"), str) and e["category"].strip()
                                 and e["category"].strip().lower() not in ("null", "none") else None),
                    "target": tg, "p": p,
                    "where": e["where"].strip().lower() if isinstance(e.get("where"), str) and e["where"].strip().lower() in WHERE else None}
    return targets, spans



# ---- v2.4: count-aware instance coverage and <point> references ------------------------------------------------------
# The v92 / B9 policies ground one instance and mark the rest with <point> (whose SFT meaning is "re-mention an object
# grounded by an earlier <sam> span"); the v2.3 extractor never saw points (mark_spans deletes them) and the
# coverage term was correct-only and tiny. v2.4 shows the extractor the points as [PTj] and asks, per target, whether
# the question concerns every instance (counting, "each", "all", comparing numbers) or one specific referent.
COUNT_CAP = 6        # the RL guard allows 20 spans: 2 global + a <sam>/<dino> pair per object leaves room for ~9
PT_RE = re.compile(r"<point>.*?<point_end>", re.S)

PROMPT_V24 = PROMPT[:PROMPT.index("Return JSON with:")].replace(
    "is where it grounded ONE specific object or region of the image.",
    "is where it grounded ONE specific object or region of the image (a segmentation of that object). Each marker "
    "[PT1], [PT2], ... is a pointer: it should re-mention an object already grounded by an earlier [OBJ] marker.") + \
    PROMPT[PROMPT.index("Return JSON with:"):].replace("\n\nJSON only.", """
- "count_targets": the entries of "targets" for which answering needs EVERY instance in the image (counting, "how many", \
"each", "all", comparing the number of two kinds of objects); [] when each target is one specific referent ("the red car").
- "points": one entry per pointer marker, {{"j": <pointer number>, "ref": <the number k of the [OBJk] marker whose object \
it re-mentions, or null if it marks an object that no [OBJ] marker grounded>}}.

JSON only.""")


def mark_v24(text):
    """sam spans -> [OBJk], <point>..<point_end> -> [PTj], other span tokens dropped. -> (marked, n_obj, n_pt)"""
    n = [0, 0]

    def obj(_):
        n[0] += 1
        return f"[OBJ{n[0]}]"

    def pt(_):
        n[1] += 1
        return f"[PT{n[1]}]"

    t = SPAN_RE["sam"].sub(obj, text)
    for c in ("dino", "gdino", "gdepth"):
        t = SPAN_RE[c].sub("", t)
    return PT_RE.sub(pt, t), n[0], n[1]


def build_prompt_v24(question, text, max_chars=6000):
    marked, n, n_pt = mark_v24(text)
    if n + n_pt == 0:
        return None, 0, 0
    if len(marked) > max_chars:
        first = min(i for i in (marked.find("[OBJ1]"), marked.find("[PT1]")) if i >= 0)
        marked = marked[max(0, first - 1500): max(0, first - 1500) + max_chars]
    return PROMPT_V24.format(question=(question or "")[:1500], text=marked), n, n_pt


def parse_answer_v24(ans, n, n_pt):
    """-> targets, spans (as parse_answer), extra {count_targets, pt_new, n_pt}; pt_new = pointers that re-mention no
    grounded object (ref null / out of range). An extractor failure gives pt_new 0 (no penalty)."""
    targets, spans = parse_answer(ans, n)
    extra = {"count_targets": [], "pt_new": 0, "n_pt": n_pt}
    m = re.search(r"\{.*\}", ans or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except Exception:
        d = None
    if not isinstance(d, dict):
        return targets, spans, extra
    extra["count_targets"] = [t for t in d.get("count_targets") or [] if isinstance(t, str) and t.strip()[:60] in targets]
    refs = {}
    for e in d.get("points") or []:
        try:
            j = int(e.get("j"))
        except Exception:
            continue
        if 1 <= j <= n_pt:
            r = e.get("ref")
            try:
                refs[j] = int(r) if r is not None and 1 <= int(r) <= n else None
            except Exception:
                refs[j] = None
    extra["pt_new"] = sum(1 for j in refs.values() if j is None)
    extra["pt_refs"] = [refs.get(j) for j in range(1, n_pt + 1)]    # v2.9: per pointer, the 1-based [OBJk] it re-mentions, or None
    return targets, spans, extra


def coverage_v24(feats, masks, target_insts, count_targets):
    """Count-aware coverage, averaged over the question's targets SAM3 can find: a count target needs
    E = min(N, COUNT_CAP) of its N instances grounded, any other target one. -> (cov, expected {target: E})"""
    covs, expect = [], {}
    for t, insts in target_insts.items():
        if not insts:
            continue
        E = min(len(insts), COUNT_CAP) if t in count_targets else 1
        expect[t] = E
        hit = set()
        for f, m in zip(feats or [], masks or []):
            if m is None or not f["grounded"] or f["target"] != t:
                continue
            for j, im in enumerate(insts):
                if j not in hit and mask_iou(m, im) >= DUP_IOU:
                    hit.add(j); break
        covs.append(min(len(hit), E) / E)
    return (float(np.mean(covs)) if covs else 0.0), expect

# coarse location words from the extractor -> (x, y) target in [0,1]; None = that axis is unconstrained
WHERE = {"top-left": (1 / 6, 1 / 6), "top": (None, 1 / 6), "top-right": (5 / 6, 1 / 6), "left": (1 / 6, None),
         "center": (0.5, 0.5), "right": (5 / 6, None), "bottom-left": (1 / 6, 5 / 6), "bottom": (None, 5 / 6),
         "bottom-right": (5 / 6, 5 / 6)}


def _where_dist(mask, where):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 9.0
    tx, ty = WHERE[where]
    cx, cy = (xs.mean() + 0.5) / mask.shape[1], (ys.mean() + 0.5) / mask.shape[0]
    return (0.0 if tx is None else (cx - tx) ** 2) + (0.0 if ty is None else (cy - ty) ** 2)


def assign_scored(phrases, candidates, wheres=None):
    """Instance-aware assignment over scored candidates [(mask, score)] -> masks, scores, dup flags (text order).
    Spans whose text gives a location (wheres[k], see WHERE) are assigned first, each to the free candidate whose
    centroid is nearest that location; the remaining spans then take the free candidates in SAM3 confidence order
    (v1 behaviour). Before this, every span took candidates in confidence order, so the 2nd "child" span got SAM3's
    2nd most confident child whatever child the text described."""
    n = len(phrases)
    wheres = list(wheres or []) + [None] * n
    assigned, masks, scores, dup = [], [None] * n, [0.0] * n, [False] * n
    order = [k for k in range(n) if wheres[k] in WHERE] + [k for k in range(n) if wheres[k] not in WHERE]
    for k in order:
        ph, cands = phrases[k], candidates[k]
        if not ph or not cands:
            continue
        free = [(m, s) for m, s in cands if all(mask_iou(m, a) < DUP_IOU for a in assigned)]
        if wheres[k] in WHERE and len(free) > 1:
            free.sort(key=lambda c: _where_dist(c[0], wheres[k]))
        if free:
            assigned.append(free[0][0]); masks[k] = free[0][0]; scores[k] = float(free[0][1])
        else:
            masks[k] = cands[0][0]; scores[k] = float(cands[0][1]); dup[k] = True
    return masks, scores, dup


def span_features(spans, masks, scores, dup, target_insts):
    """Per-span features + target coverage + redundancy. target_insts: {target: [instance masks]} from SAM3."""
    feats, good = [], []
    for sp, m, sc, d in zip(spans, masks, scores, dup):
        f = {"grounded": m is not None and not d, "dup": bool(d), "target": sp.get("target"), "p": float(sp.get("p", 0.0)),
             "area": 0.0, "s": 0.0, "h": 0.0}
        if f["grounded"]:
            area = float((m > 0).mean())
            f["area"] = area
            f["s"] = float(np.clip((AREA_HI - area) / (AREA_HI - AREA_LO), 0.0, 1.0))
            f["h"] = 1.0 - H_RANGE * float(np.clip(sc, 0.0, 1.0))
            good.append(m)
        feats.append(f)
    # explicit-target instance coverage (bonus): only targets SAM3 can find
    covs = []
    for t, insts in target_insts.items():
        if not insts:
            continue
        hit = set()
        for f, m in zip(feats, masks):
            if not f["grounded"] or f["target"] != t:
                continue
            for j, im in enumerate(insts):
                if j not in hit and mask_iou(m, im) >= DUP_IOU:
                    hit.add(j); break
        covs.append(min(1.0, len(hit) / len(insts)))
    tgt = float(np.mean(covs)) if covs else 0.0
    # redundancy: mean pairwise IoU over distinct grounded masks
    M = len(good)
    red = float(np.mean([mask_iou(good[i], good[j]) for i in range(M) for j in range(M) if i != j])) if M >= 2 else 0.0
    return feats, tgt, red


def spans_after_think(text):
    """Number of CoMT span / point tokens after the last </think> (v2.9: a format failure in the judge; 0 if no </think>)."""
    from .repair import SPAN_TOK
    i = (text or "").rfind("</think>")
    return 0 if i < 0 else len(SPAN_TOK.findall(text[i:]))


# v2.16 (2026-10-31, user): zero_gt_contra must not fire on CONDITIONAL counts ("how many apples on the desk", "blue umbrellas",
# "trains after one is removed"): the object may legitimately exist and be grounded while the conditional count is 0. A span is a
# contradiction only when the whole question is a plain "how many <noun phrase> (are there / in the image / can be seen)?".
_PLAIN_Q = re.compile(r"^\s*(?:please\s+)?(?:count\s+)?how many\s+(?P<np>[a-z][a-z\-' ]{0,40}?)"
                      r"\s*(?:(?:are|is)\s+(?:there|visible|present|shown|depicted)?\s*(?:in|on)?\s*(?:the|this)?\s*"
                      r"(?:image|picture|photo|photograph|scene|figure)?|can (?:you|we) (?:see|count|find)|can be (?:seen|counted|found)"
                      r"|do you see|are visible|in total|total|altogether)?\s*[?.]?\s*$", re.I)
_COND_WORDS = re.compile(r"\b(on|in|at|near|next|behind|under|underneath|with|without|wearing|holding|carrying|that|which|who|whose|"
                         r"inside|outside|above|below|beside|beneath|between|around|by|left|right|front|top|sitting|standing|lying|"
                         r"parked|hanging|facing|have|has|had|do|does|did|can|could|would|should|will|be|been|being|appear|appears|"
                         r"seem|seems|look|looks|made|contain|contains|show|shows|seen|visible|not|aren't|isn't|only|other|different|"
                         r"same|partially|fully|after|before|if|now|still|remaining|left|red|blue|green|yellow|black|white|brown|orange|"
                         r"pink|purple|gray|grey|wooden|metal|plastic|glass|small|large|big|little|tall|short|open|closed|empty|full|"
                         r"striped|round|square)\b", re.I)


def is_plain_count_question(q):
    """True only for an unconditional count of a noun phrase ("How many dogs are in the image?"); any relation, attribute,
    operation or multi-sentence prompt is False, so an unknown/empty question is False (the rule is then skipped)."""
    m = _PLAIN_Q.match(q or "")
    if not m:
        return False
    np_ = m.group("np").strip()
    return 0 < len(np_.split()) <= 4 and not _COND_WORDS.search(np_)


def _gt_count(gt):
    """Integer answer of a counting question, else None."""
    try:
        s = str(gt).strip().rstrip(".")
        if s.isdigit():
            return int(s)
    except Exception:
        pass
    return None


def image_cue(text, lo, hi, n_img):
    """v2.12: the LAST image cue in text[lo:hi] as a 0-based image index < n_img, else None."""
    cue = None
    for m in IMG_CUE_RE.finditer(text[lo:hi]):
        cue = IMG_ORD[m.group(1).lower()] if m.group(1) else (int(m.group(2)) - 1 if m.group(2) else IMG_ORD[m.group(3).lower()])
    return cue if cue is not None and 0 <= cue < n_img else None


def global_binding(text, n_img, window=IMG_CUE_WINDOW):
    """v2.12: which image every gdino / gdepth block is bound to (rule in the IMG_CUE_RE note). -> {"gdino": [image index or
    None per block, text order], "gdepth": [...], "n_bound_gdino", "n_bound_gdepth", "n_unbound"}. For n_img == 1 the counts
    equal the v2.11 ones (first block of each kind bound, every other block unbound)."""
    n_img = max(1, int(n_img or 1))
    gd_pos = [m.start() for m in SPAN_RE["gdino"].finditer(text)]
    gdino_img, used = [], set()
    for b, pos in enumerate(gd_pos):
        cue = image_cue(text, max(0, pos - window), pos, n_img)
        if cue is None and b == 0:
            cue = 0
        if cue is None or cue in used:
            gdino_img.append(None)
        else:
            used.add(cue); gdino_img.append(cue)
    bound_gd = [(p, k) for p, k in zip(gd_pos, gdino_img) if k is not None]
    dp_pos = [m.start() for m in SPAN_RE["gdepth"].finditer(text)]
    gdepth_img, used_d = [], set()
    for b, pos in enumerate(dp_pos):
        cue = image_cue(text, max(0, pos - window), pos, n_img)
        if cue is None:
            prev = [k for p, k in bound_gd if p < pos]
            cue = prev[-1] if prev else (0 if b == 0 else None)
        if cue is None or cue in used_d:
            gdepth_img.append(None)
        else:
            used_d.add(cue); gdepth_img.append(cue)
    return {"gdino": gdino_img, "gdepth": gdepth_img, "n_bound_gdino": len(used), "n_bound_gdepth": len(used_d),
            "n_unbound": sum(k is None for k in gdino_img) + sum(k is None for k in gdepth_img)}


def local_coverage(feats, empty_ok_targets, count_n=None, count_cap=COUNT_CAP, target_n=None):
    """Count-aware coverage C in [0,1]. feats: object spans (grounded spans hold distinct instances by construction);
    empty_ok_targets: targets of confirmed <|sam_empty|> claims. count_n: the ground-truth count of a counting question
    when the answer is right (the target with most grounded spans is the counted one and needs min(count_n, count_cap)
    instances); None otherwise. target_n (v2.10): {question target: instances SAM3 finds in the image(s)}; when given, C
    averages over EVERY findable question target (a findable target the response never grounds scores 0, so grounding only
    the easy one no longer pays), plus the targets the response confirms absent; unfindable targets it says nothing about
    are left out. Without target_n (older service) only the targets seen in the response count. -> (C, expected {target: E})"""
    grounded = {}
    for f in feats:
        t = f.get("target")
        if t is not None:
            grounded.setdefault(t, 0)
            grounded[t] += int(bool(f["grounded"]))
    for t in empty_ok_targets:
        grounded.setdefault(t, 0)
    for t, n in (target_n or {}).items():
        if n and n > 0:
            grounded.setdefault(t, 0)
    if not grounded:
        return 0.0, {}
    expect = {t: 1 for t in grounded}
    if count_n is not None and count_n >= 1:
        counted = max(grounded, key=lambda t: grounded[t])
        expect[counted] = max(1, min(int(count_n), int(count_cap)))
    covs = []
    for t, E in expect.items():
        if grounded[t] == 0 and t in empty_ok_targets:
            covs.append(1.0)
        else:
            covs.append(min(1.0, grounded[t] / E))
    return float(np.mean(covs)), expect


def features_multi(spans, masks, scores, dup, span_image, tinst_per_img):
    """v2.7 multi-image: span_features when the spans were grounded against several images. Per-span features as in
    span_features (each feat also gets "image" = the span's image index, -1 if none); explicit-target coverage is
    accumulated per image (the instances of image k are only compared with the spans assigned to k); redundancy is the
    mean over images of the per-image pairwise IoU. tinst_per_img: {k: {target: [instance masks]}}."""
    feats, _, _ = span_features(spans, masks, scores, dup, {})
    for f, k in zip(feats, span_image):
        f["image"] = int(k)
    hits, tot = {}, {}
    for k, tinst in tinst_per_img.items():
        for t, insts in tinst.items():
            if not insts:
                continue
            tot[t] = tot.get(t, 0) + len(insts)
            hit = set()
            for f, m, ki in zip(feats, masks, span_image):
                if int(ki) != int(k) or not f["grounded"] or f["target"] != t:
                    continue
                for j, im in enumerate(insts):
                    if j not in hit and mask_iou(m, im) >= DUP_IOU:
                        hit.add(j); break
            hits[t] = hits.get(t, 0) + len(hit)
    covs = [min(1.0, hits.get(t, 0) / tot[t]) for t in tot]
    tgt = float(np.mean(covs)) if covs else 0.0
    reds = []
    for k in tinst_per_img:
        good = [m for f, m, ki in zip(feats, masks, span_image) if f["grounded"] and int(ki) == int(k)]
        M = len(good)
        if M >= 2:
            reds.append(float(np.mean([mask_iou(good[a], good[b]) for a in range(M) for b in range(M) if a != b])))
    return feats, tgt, (float(np.mean(reds)) if reds else 0.0)


# v2.17 (2026-10-31, hacking audit of COMTV96_v216_from_s150 steps 41-56): the blind cap (v2.14) is meant for SAM3's real blind
# spots (radiology, pathology, natural photos with small or unusual objects). On rendered diagrams, charts, tables, UI
# screenshots, game boards and synthetic math figures a span that grounds nothing is decoration, and forgiving it let the
# "I find [S]" template ride the correctness advantage for free: SAM presence on stem rose 21% -> 46% in 50 steps while 39% of
# those spans were blind-forgiven. Of the forgiven spans, CoSyn diagrams 48, osatlas 22, wemath 21, game_QA 11 (vqarad 51 and
# pathvqa 23 were the intended cases). blind_source_ok(data_source) is False for the rendered/synthetic sources; the judge passes
# it as blind_ok when reward_kwargs.comt_grounding.blind_sources is true (launcher BLIND_SOURCES=1). Default: unchanged.
BLIND_EXCLUDE_RE = re.compile(r"^(CoSyn_|wemath|geo|mmk12|raven|ai2d|tqa$|visualwebinstruct|reachqa|infographic|evochart|ecd_vqa|"
                              r"chartqa|arxivqa|osatlas|groundui|game_QA|magma_|visual_jigsaw|iconqa)", re.I)


def blind_source_ok(data_source):
    """True when the row's data_source is one where SAM3 can genuinely miss a real object (the blind cap may apply)."""
    return not (data_source and BLIND_EXCLUDE_RE.search(str(data_source)))


def reward_v2(text, domain, res, format_ok, correct, n_img=1, lam_e=LAM_E, explore_always=False, lam_d=LAM_D,
              explore_cap=1, explore_step=0.5, lam_p=0.0, point_free=2, point_cap=3, lam_c=0.0, lam_pn=0.0, pn_cap=3,
              lam_empty=0.0, lam_empty_bad=0.0, empty_cap=1, empty_bad_cap=3, lam_g=LAM_G, rho_min=RHO_MIN,
              lam_l=LAM_L, lam_j=LAM_J, j_cap=J_CAP, gt=None, bind_global=False, dup_free=0, empty_nophrase=False,
              zero_gt_contra=False, first_span_miss=0, lam_abs=0.0, blind_cap=0, gdino_per_image=False,
              question=None, zero_gt_plain_only=False, blind_ok=True, pt_junk_cap=0, blind_any_answer=False,
              sam_split=False, use_cap=3, split_keep_global=False):
    """Grounding reward v2.6.
    v2.22 (2026-11-04, user: restore the global SAM positive rewards; default OFF): split_keep_global=True with sam_split=True
        keeps s_local = 0.5 (quality + coverage) in the global reward exactly as before the split (lam_l, rho_min, the
        correctness gate c, the natural-domain gate, the count-anchored coverage and its caps unchanged), so A_global carries
        the SAM positive terms again; everything else of the split stays: the duplicate price is out of J and priced at the
        token level (use_neg_idx), use_pos_idx / use_neg_idx are reported, and the trainer still sets
        adv(<|sam_start|>) = alpha * A_global + beta * A_use. Without sam_split the flag has no effect.
    v2.20 (2026-11-03, SAM split; default OFF): sam_split=True takes the SAM quality/coverage score out of the global reward
        (s_local = 0, so r_local keeps only the pointer credit and r_abs) and the duplicate price out of J; both move to the
        trainer's <|sam_start|> advantage (comt.sam_split) and to the backbone mask loss (COMT_MASK_BACKBONE). info gains
        use_pos_idx (full-span ordinals of the grounded, non-duplicate, question-relevant object spans, one per expected
        instance of a target (count_n for the counted target of a correct counting answer), one per distinct phrase otherwise,
        at most use_cap, natural domains, whatever the answer), use_neg_idx (the priced duplicate instances), n_use_pos, n_use_neg.
    v2.19 (2026-11-01, reward/advantage ablation stage 3; all default OFF): pt_junk_cap=k prices at most k pointers-to-nothing
        per response in J (the trainer's tok_pt_pen prices each pointer at its own <point> token instead); blind_any_answer drops
        the correctness gate of the blind cap (SAM3 proposing nothing on the image is not the model's fabrication whatever the
        answer; blind_ok and the K == 0 / no-duplicate / no-contradiction conditions still apply). info gains n_pt_wrong_priced,
        pt_wrong_idx (0-based text-order ordinals of the junk pointers, comma-joined) and tgt_span_idx (full-span ordinals of the
        grounded question-target object spans) for the trainer's token-level hooks. res: service result {feats, tgt, red, ...}; n_img: images in the prompt. -> (reward, info)
    v2.6 (2026-10-23): local part rebuilt as R_local = lam_l * s * rho_min (floor; the trainer adds the kappa_loc top-up)
        with s = 0.5 (Q + C) (see the LAM_L block above) and one junk price R_pen = lam_j * min(J, j_cap). `gt` is the
        ground-truth answer (count anchoring of C). The v2.3/v2.4 knobs lam_e, explore_always, explore_cap, explore_step,
        lam_p, lam_c, lam_pn, pn_cap, lam_empty, lam_empty_bad, empty_cap, empty_bad_cap are accepted and IGNORED.
    v2.5 (2026-10-23): R = R_gdino + c (R_depth + R_local) - R_penalize (see the LAM_G block above). R_gdino and R_depth
        here are the emission floors lam_g*rho_min*g_gdino and lam_d*rho_min*g_gdepth; the trainer adds the quality
        top-ups. Every local credit (quality, target coverage, exploration, count coverage, correct absence claims) is
        gated by the answer's correctness; every penalty is paid whatever the answer. info carries the four groups
        (r_gdino, r_depth, r_local, r_pen) and the presence fractions (g_gdino, g_gdepth) for the trainer.
    lam_empty / lam_empty_bad (v94, 2026-10-22): a SAM span closed by <|sam_empty|> claims the named object is absent. The
        service still names it (extractor phrase) and searches it (SAM3). Found (grounded or a duplicate instance) = a false
        absence claim: -lam_empty_bad each (at most empty_bad_cap), paid whatever the answer. Not found, and the phrase is one
        of the question's explicit targets = a correct absence claim (the hallucination-benchmark case): +lam_empty, at most
        empty_cap per response, non-math only, whatever the answer. Empty spans earn no quality/explore credit and are not
        "ungrounded" spans.
    v2.17 (2026-10-31): blind_ok (default True) gates the blind cap; the judge sets it from blind_source_ok(data_source) when
        blind_sources is on, so rendered diagrams/charts/UI/game/synthetic-math rows never get unverifiable spans forgiven.
    v2.12 (2026-10-30): bind_global / dup_free / empty_nophrase, all default OFF (see the IMG_CUE_RE note): bound-only global
        presence, the first dup_free duplicates neutral, phrase-less absence claims junk. info adds n_img, n_bound_gdino,
        n_bound_gdepth, n_unbound_global, n_dup_pen, n_empty_nophrase (also written with the flags off, for the monitor).
    lam_e / explore_always (V92b): exploration-bonus weight, and pay it in full whatever the answer (default: half when wrong)
    lam_d (V92c): depth exploration bonus lam_d * min(n_gdepth, n_img)/n_img on non-math questions, paid whatever the
        answer (the instruct line had stopped sampling <gdepth> at all, so the correct-only W_GDEPTH credit never fired)
    explore_cap / explore_step (B10): the exploration bonus counts distinct relevant objects up to explore_cap,
        lam_e * (1 + explore_step * (min(n_rel, explore_cap) - 1)); explore_cap=1 is the v2.3 bonus (paid once).
        B9 learned to ground one object and replace the rest with free <point> markers (rl-880 -> rl-920).
    lam_p (B10): -lam_p per <point> marker beyond point_free, counting at most point_cap of them (points earn nothing,
        so without a cost they substitute for <sam> spans, which carry the ungrounded/dup/overlap penalties)
    lam_c (v2.4): + lam_c * count-aware target coverage (res["cov"], coverage_v24), non-math, paid whatever the answer:
        every instance (up to COUNT_CAP) of a target the question counts / quantifies over, one of any other target
    lam_pn (v2.4): - lam_pn per <point> the extractor finds re-mentions no grounded object (res["pt_new"], at most
        pn_cap counted), non-math; pointers back to a grounded object stay free

    Object spans (non-math questions); V = valid objects (grounded, not a duplicate instance), K = |V|:
      R_quality = LAM_Q * (1/K) sum_{o in V} Q(o) Rel(o)        Q = specificity s * detectability norm h, Rel = LLM relevance
      R_explore = LAM_E * 1[exists o in V with Rel(o) >= REL_MIN] * (0.5 + 0.5*correct)     bounded, tied to answering
      R_target  = LAM_T * coverage of the question's explicit targets (instances SAM3 finds)
    Global spans: W_GDINO * min(n_gdino, n_img)/n_img (+ W_GDEPTH likewise, non-math); spans beyond one per image are
    redundant (-W_EXTRA_GLOBAL each).
    Penalties (always): -W_RED * mean pairwise IoU over V, -W_DUP per duplicate instance, -W_UNGROUNDED per span with no
    findable object.  R_quality, R_target and the global credits are paid only for a correct answer."""
    sc = span_counts(text)
    feats = res.get("feats") or []
    n_img = max(1, int(n_img or 1))
    n_sam = sc["sam"]
    # v2.9: a span whose phrase names one of the question's targets IS that target, even when the extractor left the span's
    # target field empty (seen on absence claims: phrase "dog", target None, question target "dog")
    _norm = lambda w: re.sub(r"\s+", " ", str(w).strip().lower()).rstrip("s")
    tnorm = {_norm(t): t for t in (res.get("targets") or []) if t}
    for k, f in enumerate(feats):
        if f.get("target") is None and k < len(res.get("phrases") or []) and (res["phrases"][k] or ""):
            ph = _norm(res["phrases"][k])
            hit = tnorm.get(ph) or next((t for n_, t in tnorm.items() if n_ and (n_ in ph.split() or ph.endswith(" " + n_))), None)
            if hit is not None:
                f["target"] = hit
    # v94: spans closed by <|sam_empty|> are absence claims, scored separately (k-th flag <-> k-th span <-> k-th feat)
    empties = {k for k, e in enumerate(sam_empty_flags(text)) if e}
    phrases = res.get("phrases") or []
    found = lambda k: k < len(feats) and bool(feats[k]["grounded"] or feats[k]["dup"])          # SAM3 at its normal confidence
    low = res.get("low_found") or res.get("empty_low_found") or []                                # low-confidence pass (service)
    low_found = lambda k: k < len(low) and bool(low[k])
    n_empty = len(empties)
    n_empty_bad = sum(1 for k in empties if found(k))                                              # false claim: SAM3 confident it is there
    # v2.9: object spans SAM3 finds only at low confidence are "unsure": neither grounded nor contradicted
    n_unsure = sum(1 for k in range(min(len(feats), n_sam)) if k not in empties and not found(k) and low_found(k))
    # v2.9: pointers (v2.4 extraction): resolved to a grounded object span = credit, resolved to nothing / a non-grounded span = junk
    pt_refs = res.get("pt_refs")
    n_pt_ok = n_pt_wrong = 0
    pt_wrong_idx = []   # v2.19: text-order ordinals of the pointers priced as junk (the trainer prices their <point> tokens)
    if pt_refs:
        for j, ref in enumerate(pt_refs):
            k = (int(ref) - 1) if ref is not None else -1
            if 0 <= k < len(feats) and k not in empties and feats[k]["grounded"]:
                if feats[k].get("target") is not None:      # v2.10: credit only for re-mentioning a grounded QUESTION target
                    n_pt_ok += 1
            else:
                n_pt_wrong += 1; pt_wrong_idx.append(j)
    n_pt_wrong_priced = min(n_pt_wrong, int(pt_junk_cap)) if pt_junk_cap else n_pt_wrong   # v2.19: PT_JUNK_CAP
    confirmed = lambda k: k < len(feats) and k < len(phrases) and phrases[k] and not found(k) and not low_found(k)   # absent even at low conf
    n_empty_ok = sum(1 for k in empties if confirmed(k))
    n_empty_unc = sum(1 for k in empties if k < len(feats) and k < len(phrases) and phrases[k] and not found(k) and low_found(k))   # SAM3 unsure: neutral
    n_empty_ok_tgt = sum(1 for k in empties if confirmed(k) and feats[k]["target"] is not None)
    empty_ok_targets = {feats[k]["target"] for k in empties if confirmed(k) and feats[k]["target"] is not None}
    obj_idx = [k for k in range(len(feats)) if k not in empties]   # v2.19: full-span ordinal of every object feat (tgt_span_idx)
    feats = [f for k, f in enumerate(feats) if k not in empties]
    n_sam_obj = n_sam - n_empty
    n_zero_contra = 0   # v2.13: ground-truth-0 counting prompt -> a span on a question target is a contradiction
    if (zero_gt_contra and n_img == 1 and domain == "counting_grounding_search" and _gt_count(gt) == 0
            and (not zero_gt_plain_only or is_plain_count_question(question))):   # v2.16: plain counts only
        for f in feats:
            if f.get("target") is not None and (f["grounded"] or f["dup"]):
                f["grounded"], f["dup"] = False, False
                n_zero_contra += 1
    valid = [f for f in feats if f["grounded"]]
    K = len(valid)
    tgt_span_idx = [obj_idx[m] for m, f in enumerate(feats) if m < len(obj_idx) and f["grounded"] and f.get("target") is not None]   # v2.19
    n_dup = sum(f["dup"] for f in feats)
    n_dup_pen = max(0, n_dup - int(dup_free or 0))                                   # v2.12: the first dup_free duplicates are neutral
    n_empty_nophrase = (sum(1 for k in empties if k >= len(phrases) or not phrases[k])  # v2.12: unverifiable absence claims
                        if (empty_nophrase and res.get("phrases") is not None) else 0)
    n_ungrounded = max(0, n_sam_obj - K - n_dup - n_unsure)   # v2.9: contradicted object claims only (nothing even at low confidence)
    # v2.14 (2026-10-30, rollout audit): 80% of ungrounded spans come from images where SAM3 finds NOTHING, neither for any
    # span phrase nor for any question target (radiology, pathology, diagrams, clip-art). On a CORRECT answer that is SAM3's
    # blind spot, not a fabrication: up to blind_cap such spans are unverifiable (no credit, no penalty); the excess stays junk.
    # Wrong answers, partially grounded responses and gt-0 contradictions keep the full penalty, so it cannot be farmed.
    n_blind = 0
    if blind_cap and blind_ok and (correct or blind_any_answer) and n_ungrounded and K == 0 and n_dup == 0 and n_zero_contra == 0:   # v2.17 blind_ok; v2.19 blind_any_answer
        tn = res.get("target_n")
        if not tn or all(not v for v in tn.values()):
            n_blind = min(n_ungrounded, int(blind_cap))
            n_ungrounded -= n_blind
    first_miss = 0   # v2.13: extra junk when the response's first object span is contradicted
    if first_span_miss and feats and not n_blind:
        j0 = next((k for k in range(n_sam) if k not in empties), None)
        if not feats[0]["grounded"] and not feats[0]["dup"] and not (j0 is not None and low_found(j0)):
            first_miss = int(first_span_miss)
    quality = float(np.mean([f["s"] * f["h"] * f["p"] for f in valid])) if K else 0.0
    n_rel = sum(f["p"] >= REL_MIN for f in valid)
    explore = 1.0 + explore_step * (min(n_rel, explore_cap) - 1) if n_rel else 0.0
    n_point = text.count("<point>")
    point_pen = lam_p * min(max(0, n_point - point_free), point_cap) if domain not in MATH_LIKE_DOMAINS else 0.0
    cov, pt_new = float(res.get("cov", 0.0)), int(res.get("pt_new", 0))
    if domain not in MATH_LIKE_DOMAINS:
        point_pen += lam_pn * min(pt_new, pn_cap)
    tgt = float(res.get("tgt", 0.0)) if n_sam_obj else 0.0
    red = float(res.get("red", 0.0))
    if bind_global:                                   # v2.12: only blocks bound to distinct images count; the rest are junk
        gb = global_binding(text, n_img)
        n_bound_gdino, n_bound_gdepth = gb["n_bound_gdino"], gb["n_bound_gdepth"]
        n_extra = gb["n_unbound"]
    else:
        n_bound_gdino, n_bound_gdepth = min(sc["gdino"], n_img), min(sc["gdepth"], n_img)
        n_extra = max(0, sc["gdino"] - n_img) + max(0, sc["gdepth"] - n_img)
    g_gdino, g_gdepth = n_bound_gdino / n_img, n_bound_gdepth / n_img
    info = {"n_gdino": sc["gdino"], "n_gdepth": sc["gdepth"], "n_sam": n_sam, "n_dino": sc["dino"],
            "n_grounded": K, "n_rel": n_rel, "n_point": n_point, "n_pt_new": pt_new, "n_dup": n_dup, "n_ungrounded": n_ungrounded, "n_extra_global": n_extra,
            "g_quality": quality, "g_explore": explore, "g_cov": cov, "g_tgt": tgt, "g_red": red,
            "g_loc": quality, "g_rel": float(np.mean([f["p"] for f in valid])) if K else 0.0,
            "g_target_frac": (sum(f["target"] is not None for f in feats) / n_sam_obj) if n_sam_obj else 0.0,
            "n_empty": n_empty, "n_empty_ok": n_empty_ok, "n_empty_bad": n_empty_bad, "n_empty_unc": n_empty_unc,
            "n_unsure": n_unsure, "n_contra": n_ungrounded + n_empty_bad, "n_pt_ok": n_pt_ok, "n_pt_wrong": n_pt_wrong,
            "n_pt_wrong_priced": n_pt_wrong_priced, "pt_wrong_idx": ",".join(map(str, pt_wrong_idx)), "tgt_span_idx": ",".join(map(str, tgt_span_idx)),   # v2.19
            "g_mean_area": float(np.mean([f["area"] for f in valid])) if K else 0.0,
            "g_gdino": g_gdino, "g_gdepth": g_gdepth,
            "n_img": n_img, "n_bound_gdino": n_bound_gdino, "n_bound_gdepth": n_bound_gdepth, "n_unbound_global": n_extra,
            "n_dup_pen": n_dup_pen, "n_empty_nophrase": n_empty_nophrase,   # v2.12
            "n_zero_contra": n_zero_contra, "first_miss": first_miss, "r_abs": 0.0,   # v2.13
            "n_blind": n_blind,   # v2.14
            "use_pos_idx": "", "use_neg_idx": "", "n_use_pos": 0.0, "n_use_neg": 0.0,   # v2.20 SAM split (filled below)
            "r_gdino": 0.0, "r_depth": 0.0, "r_local": 0.0, "r_pen": 0.0, "s_local": 0.0, "n_junk": 0.0,
            "grounding_reward": 0.0}
    natural = domain not in MATH_LIKE_DOMAINS
    c = float(bool(correct))
    # (4) junk, one price whatever the answer AND whatever the format (v2.10: breaking the format must not dodge it):
    #     contradicted claims X, duplicate instances, pointers that re-mention nothing grounded, global blocks beyond one per image
    J = (n_ungrounded + EMPTY_BAD_UNITS * n_empty_bad) + (0 if sam_split else n_dup_pen) + n_pt_wrong_priced + n_extra + n_empty_nophrase + first_miss   # v2.12/2.13; v2.19 pointer cap; v2.20 dup -> token level
    r_pen = lam_j * min(J, j_cap)
    if not format_ok:            # v2.11: format_ok now means "finished cleanly" (no forced stop / legacy token); the judge scores
        info.update({"r_pen": r_pen, "n_junk": float(J), "grounding_reward": -r_pen})   # those -1.5 itself, this branch is a guard
        return -r_pen, info
    count_n = _gt_count(gt) if (correct and domain == "counting_grounding_search") else None
    # v2.11 (user): coverage over the targets the response itself localises; which objects to ground is the model's call
    # (SAM3 finds walls and skies too, so forcing every findable target would reward decorative spans). The span rate
    # per response is monitored instead (comt/frac_resp_with_object, comt/spans_sam_per_resp).
    C, _expect = local_coverage(feats, empty_ok_targets, count_n)
    info["g_cov"] = C
    # (1) global gdino block: the thesis anchor, paid whatever the answer (emission floor; quality top-up in the trainer)
    # v2.15 (2026-10-30): gdino_per_image pays the floor once per bound image (2 images, 2 blocks -> 2x) instead of the
    # per-image average, so a per-image scene read on a multi-image prompt is worth its extra length; single image unchanged
    r_gdino = lam_g * rho_min * (float(min(n_bound_gdino, n_img)) if gdino_per_image else g_gdino)
    # (2) global depth block: natural images only, gated by correctness (floor; quality top-up in the trainer)
    r_depth = lam_d * rho_min * g_gdepth if natural else 0.0
    # (3) local tokens (SAM object spans, <|sam_empty|> absence claims, <point> markers): one evidence score, gated by
    #     correctness, natural images only; floor here, decode-quality top-up (kappa_loc) in the trainer
    s_local = 0.5 * (quality + C) if (natural and (not sam_split or split_keep_global)) else 0.0   # v2.20: quality/coverage leave the global reward; v2.22: kept with split_keep_global
    if sam_split:   # v2.20 local emission signal (text-order full-span ordinals for the trainer's <|sam_start|> hook)
        use_pos, use_neg, seen = [], [], {}
        if natural:
            for m, f in enumerate(feats):
                if m >= len(obj_idx) or not f["grounded"] or f["dup"]:
                    continue
                k = obj_idx[m]
                if f.get("target") is None and f.get("p", 0.0) < REL_MIN:
                    continue   # grounded but not question-relevant: no local signal either way (the model's call)
                key = ("t", f["target"]) if f.get("target") is not None else ("p", _norm(phrases[k]) if k < len(phrases) and phrases[k] else f"#{k}")
                allow = int(_expect.get(f["target"], 1)) if f.get("target") is not None else 1
                if seen.get(key, 0) >= allow or len(use_pos) >= int(use_cap):
                    continue
                seen[key] = seen.get(key, 0) + 1; use_pos.append(k)
        dups = [obj_idx[m] for m, f in enumerate(feats) if m < len(obj_idx) and f["dup"]]
        use_neg = dups[len(dups) - n_dup_pen:] if n_dup_pen else []   # the first dup_free duplicates stay neutral, as in J
        info.update({"use_pos_idx": ",".join(map(str, use_pos)), "use_neg_idx": ",".join(map(str, use_neg)),
                     "n_use_pos": float(len(use_pos)), "n_use_neg": float(len(use_neg))})
    r_abs = lam_abs * min(n_empty_ok_tgt, 1) if natural else 0.0   # v2.13: named, confirmed absence claim on a target
    r_local = lam_l * rho_min * s_local + (LAM_PT * min(n_pt_ok, PT_CAP) if natural else 0.0) + r_abs
    r = r_gdino + c * (r_depth + r_local) - r_pen
    info.update({"r_gdino": r_gdino, "r_depth": c * r_depth, "r_local": c * r_local, "r_pen": r_pen, "r_abs": c * r_abs,
                 "s_local": c * s_local, "n_junk": float(J), "grounding_reward": r})
    return r, info
