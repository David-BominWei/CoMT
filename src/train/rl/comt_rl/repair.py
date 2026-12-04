"""Format repair for CoMT rollouts -> Vero format, keeping the model's reasoning and grounding spans untouched.

CoMT-v80 under the Vero prompt usually reasons correctly but ends in its own answer shell ("Final answer: 2",
\\boxed{} after </answer>, "boxed{87}" without a backslash, no <answer> block). The warm-up teaches the Vero shell by
rewriting only the final answer section:

    <think> ...model reasoning with spans, unchanged... </think>
    <answer>
    ...model's own answer text (stray boxes/'Final answer' lines removed)... \\boxed{X}
    </answer>
"""
import re

SPAN_TOK = re.compile(r"<\|(sam|dino|gdino|gdepth)_(start|pad(?:_\d+)?|end|empty)\|>|<point(_end)?>")
BOXED = re.compile(r"\\?boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
FINAL = re.compile(r"(?:final answer|answer is|answer)\s*[:：]?\s*\$?\s*([^\n$]+)", re.I)


def extract_final_answer(after_think):
    m = BOXED.findall(after_think)
    if m:
        return m[-1].strip()
    m = FINAL.findall(after_think)
    if m:
        return m[-1].strip().rstrip(".").strip()
    return None


def repair(text, already_valid=False):
    """Return a Vero-format version of a rollout (unchanged if already_valid), or None if no final answer is found."""
    if already_valid:
        return text
    t = text.strip()
    if "</think>" not in t:
        return None
    think, after = t.split("</think>", 1)
    if SPAN_TOK.search(after):  # grounding belongs to the reasoning; don't rewrite answers that contain spans
        return None
    think = think.replace("<think>", "").strip()
    if not think:
        return None
    ans = extract_final_answer(after)
    if not ans:
        return None
    m = re.search(r"<answer>(.*?)(?:</answer>|$)", after, re.S)
    body = m.group(1) if m else after
    body = BOXED.sub("", body)
    body = re.sub(r"(?im)^(\s*)(?:final answer|answer)\s*[:：]\s*", r"\1", body)   # drop the label, keep the sentence
    body = re.sub(r"</?answer>", "", body)
    body = re.sub(r"[ \t]+\n", "\n", body).strip().rstrip("$").strip()
    body = (body + "\n" if body else "") + f"\\boxed{{{ans}}}"
    return f"<think>\n{think}\n</think>\n<answer>\n{body}\n</answer>"
