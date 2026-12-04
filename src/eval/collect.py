"""Collect lite-eval overall scores for every evaluated model into one table (markdown + CSV).

  EVAL_OUT_ROOT=<COMT_EVAL_DIR>/outputs_full python src/eval/collect.py   # prints the table, writes <root>/lite_summary.csv

Reads VLMEvalKit's per-dataset result files (*_acc.csv / *_score.csv) under outputs_lite/<model>/<run>/.
Scores are percentages; "-" = not evaluated yet.
"""

import csv
import json
import glob
import os
import re

ROOT = os.environ.get("EVAL_OUT_ROOT", os.path.join(os.path.abspath(os.environ.get("COMT_EVAL_DIR", "eval_outputs")), "outputs_lite"))   # outputs_full for full-dataset runs
DATASETS = ["MMMU_DEV_VAL", "MathVista_MINI", "CharXiv_reasoning_val", "CharXiv_descriptive_val",
            "PerceptionBench", "CV-Bench-2D", "CV-Bench-3D", "BLINK", "MMVP", "RealWorldQA",
            "VStarBench", "HRBench4K", "MME-RealWorld"]
FULL = os.path.basename(ROOT).endswith("full")
if FULL:   # full runs use the official MME-RealWorld Lite split, plus the four sets the paper table adds
    DATASETS = [d if d != "MME-RealWorld" else "MME-RealWorld-Lite" for d in DATASETS]
    DATASETS += ["MMStar", "HRBench8K", "MMT-Bench_VAL", "HallusionBench"]
SHORT = {"MMMU_DEV_VAL": "MMMU", "MathVista_MINI": "MathVista", "CharXiv_reasoning_val": "CharXiv-R",
         "CharXiv_descriptive_val": "CharXiv-D", "PerceptionBench": "PercepBench", "CV-Bench-2D": "CVB-2D",
         "CV-Bench-3D": "CVB-3D", "VStarBench": "V*", "HRBench4K": "HRBench4K", "MME-RealWorld": "MME-RW", "MME-RealWorld-Lite": "MME-RW-Lite",
         "HRBench8K": "HRBench8K", "MMT-Bench_VAL": "MMT-B", "HallusionBench": "HallusionB"}
MODEL_ORDER = ["base_native", "base_veroprompt"]


def overall_from_csv(path, prefer_row=None):
    """prefer_row: when the csv has one data row per split, take the row whose first cell is this
    name instead of whichever happens to be first. VLMEvalKit does NOT write the splits in a fixed
    order -- MMMU_DEV_VAL_acc.csv came out "dev, validation" for qwen3vl4b_instruct and
    comtB9_step200 but "validation, dev" for comtV92_step200 -- so taking rows[1] silently mixes
    the 150-item dev split with the 900-item validation split from one model to the next. It went
    unnoticed because comtV92_step200 happened to score 63.33 on both."""
    rows = list(csv.reader(open(path, encoding="utf-8")))
    if not rows:
        return None
    header = [h.strip() for h in rows[0]]
    for key in ("Overall", "overall", "Average", "acc"):
        if key in header and len(rows) > 1:  # wide format: an Overall column, one row per split
            idx = 1
            if prefer_row:
                for i, r in enumerate(rows[1:], 1):
                    if r and r[0].strip().lower() == prefer_row:
                        idx = i
                        break
            try:
                return float(rows[idx][header.index(key)])
            except ValueError:
                pass
    for r in rows[1:]:  # long format: a row named Overall, take the acc / last numeric column
        if r and r[0].strip().lower() in ("overall", "average"):
            col = header.index("acc") if "acc" in header else len(r) - 1
            try:
                return float(r[col])
            except ValueError:
                return None
    return None


def overall_from_json(model, dataset):
    """MME-RealWorld writes *_rating.json {"Overall": x}; PerceptionBench writes *_scores.json {"overall": x}."""
    files = sorted(glob.glob(f"{ROOT}/{model}/*/{model}_{dataset}_*rating.json") +
                   glob.glob(f"{ROOT}/{model}/*/{model}_{dataset}_*scores.json"), key=os.path.getmtime)
    for f in reversed(files):
        d = json.load(open(f))
        for key in ("Overall", "overall"):
            if isinstance(d.get(key), (int, float)):
                return float(d[key])
    return None


def rescored_charxiv(model, dataset):
    """Use rescore_charxiv.py output (tolerant judge-JSON parsing) when present: VLMEvalKit's strict json.loads
    silently scores 0 when the judge echoes LaTeX into its JSON, which penalizes Vero-format (\\boxed) answers."""
    if not dataset.startswith("CharXiv"):
        return None
    files = sorted(glob.glob(f"{ROOT}/{model}/*/{model}_{dataset}_gpt-4o-mini-2024-07-18_rescored.xlsx"))
    if not files:
        return None
    import pandas as pd
    return float(pd.read_excel(files[-1])["score"].mean())


def score(model, dataset):
    v = rescored_charxiv(model, dataset)
    if v is not None:
        return v * 100
    v = overall_from_json(model, dataset)
    if v is not None:
        return v * 100 if v <= 1.0 else v
    pats = [f"{ROOT}/{model}/*/{model}_{dataset}_*acc.csv", f"{ROOT}/{model}/*/{model}_{dataset}_acc.csv",
            f"{ROOT}/{model}/*/{model}_{dataset}_*score.csv", f"{ROOT}/{model}/*/{model}_{dataset}_score.csv"]
    files = sorted({f for p in pats for f in glob.glob(p)}, key=os.path.getmtime)
    # avoid prefix collisions (CharXiv_reasoning_val vs ..., CV-Bench-2D vs -3D are distinct names already)
    files = [f for f in files if re.search(rf"_{re.escape(dataset)}(_|\.)", os.path.basename(f))]
    if not files:
        return None
    # MMMU_DEV_VAL emits one row per split: "dev" (150 items) and "validation" (900 items). Full runs read
    # "validation" (the split papers report); lite runs read "dev". MMMU_ROW overrides the choice.
    _row = os.environ.get("MMMU_ROW", "validation" if FULL else "dev")   # full runs: the split papers report
    v = overall_from_csv(files[-1], prefer_row=_row if dataset.startswith("MMMU") else None)
    if v is None:
        return None
    return v * 100 if v <= 1.0 else v


def model_sort_key(m):
    if m in MODEL_ORDER:
        return (0, MODEL_ORDER.index(m), 0)
    tag, _, step = m.partition("_step")
    return (1, tag, int(step) if step.isdigit() else 0)


def main():
    models = sorted([d for d in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{d}") and d not in ("logs", "configs")], key=model_sort_key)
    table = {m: {d: score(m, d) for d in DATASETS} for m in models}
    cols = [SHORT.get(d, d) for d in DATASETS]
    print("| model | " + " | ".join(cols) + " | avg (done) |")
    print("|" + "---|" * (len(cols) + 2))
    for m in models:
        vals = [table[m][d] for d in DATASETS]
        done = [v for v in vals if v is not None]
        avg = f"{sum(done) / len(done):.1f} ({len(done)})" if done else "-"
        print(f"| {m} | " + " | ".join("-" if v is None else f"{v:.1f}" for v in vals) + f" | {avg} |")
    with open(f"{ROOT}/lite_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + DATASETS)
        for m in models:
            w.writerow([m] + ["" if table[m][d] is None else f"{table[m][d]:.2f}" for d in DATASETS])


if __name__ == "__main__":
    main()
