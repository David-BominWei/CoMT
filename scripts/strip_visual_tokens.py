"""The no-visual-token twin of the SFT data, for the "pure" ablation (same recipe without the CoMT tokens and losses).

Same rows, questions and answers; only the assistant text changes, and only where a visual token sits:
  * "<lead>: <|gdino_start|>..<|gdino_end|>" / "<lead>: <|gdepth_start|>..<|gdepth_end|>": the lead-in phrase
    ("Scene context", "Near-to-far", "Image 1 at a glance", ...) goes with its block
  * a bare <|gdepth_start|>..<|gdepth_end|> / <|gdino_start|>..<|gdino_end|> block
  * the empty SAM probe <|sam_start|><|sam_pad|>x4<|sam_empty|> (absence rows)
  * "<sam>, " object placeholders (with the comma that follows them)
  * "<point><point_end>" pointer markers (with the space before them)
The grounding-only fields (SAM3 prompts, mask file) are nulled so no head supervision can attach. Every other byte
is kept. The output is byte-for-byte the data of the paper's notok ablation (comt_v95_depthall_notok).

    python scripts/strip_visual_tokens.py <COMT_SFT_DATA>/comt_v95_depthall.json <COMT_SFT_DATA>/comt_v95_depthall_notok.json
"""
import argparse
import json
import re

LEAD_GLOBAL = re.compile(r"(?:(?<=^)|(?<=[\s.]))[A-Z][\w ,'/-]{0,40}:[ \t]*<\|(g(?:dino|depth))_start\|>.*?<\|\1_end\|>[ \t]*", re.S)
SAM_EMPTY = re.compile(r"<\|sam_start\|>(?:<\|sam_pad\|>)*<\|sam_empty\|>[ \t]*")
ANY_SPAN = re.compile(r"<\|(?P<k>\w+?)_start\|>.*?<\|(?P=k)_end\|>[ \t]*", re.S)
OBJ = re.compile(r"<sam>[ \t]*(?:<\|dino_start\|>.*?<\|dino_end\|>)?(?:[ \t]*,)?[ \t]*", re.S)
POINT = re.compile(r"[ \t]*<point>[ \t]*<point_end>")
LEFT = re.compile(r"<\|\w+\|>|<sam>|<point(?:_end|_pad)?>")
GROUND_FIELDS = ["sam3_prompts", "sam3_segmentation_prompts", "sam3_exact_tokens_per_seg", "sam3_precomputed_masks_file"]


def strip(s: str) -> str:
    for pat in (LEAD_GLOBAL, SAM_EMPTY, ANY_SPAN, OBJ, POINT):
        s = pat.sub("", s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    data = json.load(open(a.src))
    changed = 0
    for r in data:
        for t in r["conversations"]:
            if t["from"] == "gpt":
                new = strip(t["value"])
                changed += new != t["value"]
                t["value"] = new
        for f in GROUND_FIELDS:
            if f in r:
                r[f] = None
    left = sum(bool(LEFT.search(t["value"])) for r in data for t in r["conversations"])
    assert left == 0, f"{left} turns still contain visual tokens"
    json.dump(data, open(a.dst, "w"), ensure_ascii=False)
    print(f"{a.dst}: {len(data)} rows, {changed} assistant turns changed, no visual token left")


if __name__ == "__main__":
    main()
