"""Grounding analysis of CoMT rollouts: span parsing, instance-aware object masks, grounding reward.

Grounding reward (added to the Vero task reward, only when the response format is valid):
  * "math-like" questions (domains stem, chart_ocr): only the global scene read is rewarded
        + W_GDINO if >= 1 <gdino> span
  * all other questions (counting/grounding/search, spatial/action, knowledge/recognition, ...):
        + W_GDINO if >= 1 <gdino>,  + W_GDEPTH if >= 1 <gdepth>,
        + W_LOCAL * min(#distinct grounded objects, K_LOCAL) / K_LOCAL
  * penalties (all question types):
        - W_DUP per <sam> span that re-grounds an already-grounded object (mask IoU >= DUP_IOU)
        - W_UNGROUNDED per <sam> span with no object phrase or no SAM3 mask
Instance-aware assignment: each <sam> span (in text order) gets the best-scoring SAM3 instance for its phrase that
does not overlap (IoU < DUP_IOU) an object already assigned to an earlier span. If every candidate overlaps, the span
takes the best candidate and is counted as a duplicate (re-grounding the same object, or claiming an object that
SAM3 cannot find as a separate instance, e.g. a 3rd zebra when there are 2).
"""
import re

import numpy as np

from .phrases import SPAN_RE
from .teachers import mask_iou

MATH_LIKE_DOMAINS = {"stem", "chart_ocr"}
W_GDINO, W_GDEPTH, W_LOCAL, K_LOCAL = 0.05, 0.05, 0.10, 3
W_DUP, W_UNGROUNDED = 0.05, 0.02
DUP_IOU = 0.5


def span_counts(text):
    return {c: len(r.findall(text)) for c, r in SPAN_RE.items()}


def assign_masks(phrases, candidates):
    """phrases[k], candidates[k] (list of masks) for the k-th <sam> span -> (masks[k] or None, is_dup[k])."""
    assigned, masks, dup = [], [], []
    for ph, cands in zip(phrases, candidates):
        if not ph or not cands:
            masks.append(None); dup.append(False)
            continue
        free = next((c for c in cands if all(mask_iou(c, a) < DUP_IOU for a in assigned)), None)
        if free is not None:
            assigned.append(free); masks.append(free); dup.append(False)
        else:
            masks.append(cands[0]); dup.append(True)
    return masks, dup


def grounding_reward(text, domain, phrases, masks, dup, format_ok):
    sc = span_counts(text)
    n_sam = sc["sam"]
    info = {"n_gdino": sc["gdino"], "n_gdepth": sc["gdepth"], "n_sam": n_sam, "n_dino": sc["dino"],
            "n_grounded": sum(m is not None and not d for m, d in zip(masks, dup)),
            "n_dup": int(sum(dup)), "n_ungrounded": sum(m is None for m in masks)}
    if not format_ok:
        return 0.0, info
    r = W_GDINO * (sc["gdino"] > 0)
    if domain not in MATH_LIKE_DOMAINS:
        r += W_GDEPTH * (sc["gdepth"] > 0)
        r += W_LOCAL * min(info["n_grounded"], K_LOCAL) / K_LOCAL
    r -= W_DUP * info["n_dup"] + W_UNGROUNDED * info["n_ungrounded"]
    info["grounding_reward"] = r
    return r, info


def reward_from_flags(text, domain, grounded, dup, format_ok):
    """Same reward as grounding_reward(), from the service's per-<sam>-span flags (grounded[k], dup[k])."""
    sc = span_counts(text)
    n_dup = int(sum(dup))
    n_grounded = int(sum(grounded))
    n_ungrounded = max(0, sc["sam"] - n_grounded - n_dup)   # no phrase, no mask, or not analysed
    info = {"n_gdino": sc["gdino"], "n_gdepth": sc["gdepth"], "n_sam": sc["sam"], "n_dino": sc["dino"],
            "n_grounded": n_grounded, "n_dup": n_dup, "n_ungrounded": n_ungrounded, "grounding_reward": 0.0}
    if not format_ok:
        return 0.0, info
    r = W_GDINO * (sc["gdino"] > 0)
    if domain not in MATH_LIKE_DOMAINS:
        r += W_GDEPTH * (sc["gdepth"] > 0)
        r += W_LOCAL * min(n_grounded, K_LOCAL) / K_LOCAL
    r -= W_DUP * n_dup + W_UNGROUNDED * n_ungrounded
    info["grounding_reward"] = r
    return r, info
