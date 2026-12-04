"""Per-span object phrase extraction for CoMT local grounding spans.

A CoMT rollout grounds objects with `<|sam_start|>pad x4<|sam_end|>` (v94: or `<|sam_start|>pad x4<|sam_empty|>` when the
model looked for an object and found none; v92 and older also emit a `<|dino_*|>` span per object). The object is named in the surrounding text ("Searching for a zebra, I find [SAM][DINO], a zebra lying
..."). We replace each sam span by a marker [OBJk] and ask a text LLM for the referenced object as a short noun phrase
(SAM3 text prompt), or null when the span refers to no specific object ("Surveying the scene: [SAM]").
"""
import json
import re

# v94 token set (2026-10-22): gdino pads are <|gdino_pad_1..16|>, and a SAM span may close on <|sam_empty|> instead of
# <|sam_end|> ("looked, found nothing"); the legacy single-pad / <|dino_*|> layouts still match for the v92/v93 models.
SPAN_RE = {c: re.compile(re.escape(f"<|{c}_start|>") + r"(?:" + re.escape(f"<|{c}_pad") + r"(?:_\d+)?\|>)+" + re.escape(f"<|{c}_end|>"))
           for c in ("dino", "gdino", "gdepth")}
SPAN_RE["sam"] = re.compile(r"<\|sam_start\|>(?:<\|sam_pad\|>)+(?P<close><\|sam_end\|>|<\|sam_empty\|>)")
SAM_EMPTY = "<|sam_empty|>"


def sam_empty_flags(text):
    """One flag per SAM span in text order (the order the grounding service and the actor use): True = empty span."""
    return [m.group("close") == SAM_EMPTY for m in SPAN_RE["sam"].finditer(text)]

PROMPT = """Below is a model's reasoning about an image. Each local grounding marker [OBJ1], [OBJ2], ... is where the \
model grounded ONE specific object or region in the image.

For each marker, give the object it refers to as a short noun phrase usable as a segmentation prompt \
(1-4 words, e.g. "zebra", "red car", "tennis racket", "left giraffe", "y-axis label"). Use the surrounding text: \
the object searched for before the marker and the description right after it. Use null if the marker does not refer \
to a specific object (e.g. "Surveying the scene: [OBJ1]" or a whole-image overview).

Reasoning:
\"\"\"
{text}
\"\"\"

Answer with JSON only, one key per marker, e.g. {{"OBJ1": "zebra", "OBJ2": null}}."""


def mark_spans(text):
    """Replace sam spans with [OBJk] markers; drop other span tokens. Returns (marked_text, n_sam)."""
    n = 0

    def sub(_):
        nonlocal n
        n += 1
        return f"[OBJ{n}]"

    t = SPAN_RE["sam"].sub(sub, text)
    for c in ("dino", "gdino", "gdepth"):
        t = SPAN_RE[c].sub("", t)
    t = t.replace("<point><point_end>", "")
    return t, n


def build_prompt(text, max_chars=6000):
    marked, n = mark_spans(text)
    if n == 0:
        return None, 0
    if len(marked) > max_chars:  # keep the part with the markers
        first = marked.find("[OBJ1]")
        marked = marked[max(0, first - 1500): max(0, first - 1500) + max_chars]
    return PROMPT.format(text=marked), n


def parse_answer(ans, n):
    m = re.search(r"\{.*\}", ans, re.S)
    out = [None] * n
    if not m:
        return out
    try:
        d = json.loads(m.group(0))
    except Exception:
        return out
    for k in range(n):
        v = d.get(f"OBJ{k + 1}")
        if isinstance(v, str) and v.strip() and v.strip().lower() not in ("null", "none", "n/a"):
            out[k] = v.strip()[:60]
    return out
