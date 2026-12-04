"""Re-judge CharXiv predictions with tolerant JSON parsing of the judge reply (VLMEvalKit uses strict json.loads,
which fails when the judge echoes LaTeX like \\( or \\boxed into its JSON, silently scoring 0). The judge sees
the full prediction as in VLMEvalKit; --boxed-only (judge sees only the last \\boxed{}) was tested and rejected:
it makes the judge too strict on terse answers (e.g. "orange" vs "the orange curve").
Same judge (gpt-4o-mini, temperature 0) and same grading_query as VLMEvalKit's CharXiv evaluator.

  python rescore_charxiv.py <model> [descriptive|reasoning] [--only-zero]   # writes *_rescored.xlsx + prints acc
"""
import argparse, glob, json, os, re, sys
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
_VLMEVAL = os.environ.get("COMT_VLMEVALKIT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "VLMEvalKit"))
sys.path.insert(0, _VLMEVAL)
from dotenv import load_dotenv
load_dotenv(os.path.join(_VLMEVAL, ".env"))   # OPENAI_API_KEY from the environment works too
from vlmeval.dataset.utils import build_judge

def last_boxed(s):
    s = str(s); i = s.rfind("\\boxed{")
    if i < 0: return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1].strip() if depth == 0 else None

def parse_judge(resp):
    t = str(resp).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)                       # code fences
    for cand in (t, re.sub(r'\\(?![\\/"bfnrtu])', r"\\\\", t)):          # repair invalid escapes like \( \m
        try:
            d = json.loads(cand)
            if isinstance(d, dict) and "score" in d: return d
        except Exception: pass
    m = re.search(r'"score"\s*:\s*([01])', t)
    if m:
        e = re.search(r'"extracted_answer"\s*:\s*"?(.*?)"?\s*,\s*"score"', t, re.S)
        return {"extracted_answer": e.group(1) if e else "", "score": int(m.group(1))}
    return {"extracted_answer": "Failed to parse response", "score": 0}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("mode", nargs="?", default="descriptive")
    ap.add_argument("--only-zero", action="store_true", help="re-judge only items originally scored 0")
    ap.add_argument("--boxed-only", action="store_true", help="give the judge only the last \\boxed{} content")
    a = ap.parse_args()
    f = sorted(glob.glob(f"{os.environ.get('EVAL_OUT_ROOT', os.path.join(os.path.abspath(os.environ.get('COMT_EVAL_DIR', 'eval_outputs')), 'outputs_lite'))}/{a.model}/*/{a.model}_CharXiv_{a.mode}_val_gpt-4o-mini-2024-07-18.xlsx"))[-1]
    d = pd.read_excel(f)
    judge = build_judge(model="gpt-4o-mini", nproc=16, retry=4, timeout=120)
    def one(i):
        r = d.iloc[i]
        if a.only_zero and r.score == 1: return r.score, r.extracted_answer
        pred = (last_boxed(r.prediction) if a.boxed_only else None) or str(r.prediction)
        out = parse_judge(judge.generate(r.grading_query.replace("{PREDICTION}", pred), temperature=0, max_tokens=256, seed=42, top_p=1))
        return int(out.get("score", 0)), out.get("extracted_answer", "")
    with ThreadPoolExecutor(16) as ex: res = list(ex.map(one, range(len(d))))
    d["score_orig"] = d["score"]; d["score"] = [s for s, _ in res]; d["extracted_answer"] = [e for _, e in res]
    out = f.replace(".xlsx", "_rescored_boxed.xlsx" if a.boxed_only else "_rescored.xlsx"); d.to_excel(out, index=False)
    print(f"{a.model} CharXiv-{a.mode}: original {d.score_orig.mean()*100:.1f} -> rescored {d.score.mean()*100:.1f} "
          f"(flipped 0->1: {((d.score_orig==0)&(d.score==1)).sum()}, 1->0: {((d.score_orig==1)&(d.score==0)).sum()})  -> {os.path.basename(out)}")

if __name__ == "__main__": main()
