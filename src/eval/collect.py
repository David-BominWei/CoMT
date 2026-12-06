"""Collect the overall score of every evaluated model and benchmark into one table (markdown + CSV).

  python src/eval/collect.py --mode full      # <COMT_EVAL_DIR>/outputs_full, the paper's 16 benchmarks
  python src/eval/collect.py --mode lite      # <COMT_EVAL_DIR>/outputs_lite (MMMU dev split, 12 benchmarks)
  [--root <dir>] [--run <run dir name>]

Every number is read from one explicitly named file, row and column (SPEC below), and anything ambiguous is an error:
a missing split or metric, a file with several rows where one is expected, several runs of a model holding results for
the same benchmark (pick one with --run), or a CharXiv rescored file older than the judge results it was made from.
Writes <root>/summary.csv (scores, in percent) and <root>/summary_sources.csv (run, file, split and metric per score).
"""

import argparse
import csv
import glob
import json
import os
import sys

JUDGE = "gpt-4o-mini-2024-07-18"

# benchmark -> (file suffix after <model>_<benchmark> (a glob where VLMEvalKit writes the judge name either way), row
#                selector, metric, scale to percent: 100 where VLMEvalKit writes a fraction, 1 where it writes a percent)
#   row selector: {column: value} that must match exactly one row; None = the file must have exactly one data row.
#   For .json files the metric is the top-level key.
MCQ = ("_acc.csv", None, "Overall", 100)
SPEC = {
    "MMMU_DEV_VAL": ("_acc.csv", {"split": "validation"}, "Overall", 100),
    "MathVista_MINI": ("_gpt-4o-mini*_score.csv", {"Task&Skill": "Overall"}, "acc", 1),
    "CharXiv_reasoning_val": (f"_{JUDGE}_acc.csv", None, "Overall", 100),
    "CharXiv_descriptive_val": (f"_{JUDGE}_acc.csv", None, "Overall", 100),
    "MMStar": MCQ,
    "PerceptionBench": ("_gpt-4o-mini*_scores.json", None, "overall", 100),
    "CV-Bench-2D": MCQ,
    "CV-Bench-3D": MCQ,
    "BLINK": MCQ,
    "RealWorldQA": MCQ,
    "VStarBench": MCQ,
    "HRBench4K": ("_acc.csv", {"cycle": "Average", "type": "all"}, "accuracy", 100),
    "HRBench8K": ("_acc.csv", {"cycle": "Average", "type": "all"}, "accuracy", 100),
    "MME-RealWorld-Lite": ("_rating.json", None, "Overall", 100),
    "MMT-Bench_VAL": ("_acc.csv", {"split": "VAL"}, "Overall", 100),   # VLMEvalKit writes a VAL and an ALL row
    "HallusionBench": ("_score.csv", {"split": "Overall"}, "Avg", 1),  # VLMEvalKit's primary metric: mean of aAcc, fAcc, qAcc
}
LITE_SPEC = {**{d: SPEC[d] for d in ("MathVista_MINI", "CharXiv_reasoning_val", "CharXiv_descriptive_val", "PerceptionBench",
                                     "CV-Bench-2D", "CV-Bench-3D", "BLINK", "RealWorldQA", "VStarBench", "HRBench4K")},
             "MMMU_DEV_VAL": ("_acc.csv", {"split": "dev"}, "Overall", 100),
             "MME-RealWorld": ("_rating.json", None, "Overall", 100)}
SHORT = {"MMMU_DEV_VAL": "MMMU", "MathVista_MINI": "MathVista", "CharXiv_reasoning_val": "CharXiv-R",
         "CharXiv_descriptive_val": "CharXiv-D", "PerceptionBench": "PercepBench", "CV-Bench-2D": "CVB-2D",
         "CV-Bench-3D": "CVB-3D", "VStarBench": "V*", "MME-RealWorld": "MME-RW", "MME-RealWorld-Lite": "MME-RW-Lite",
         "MMT-Bench_VAL": "MMT-B", "HallusionBench": "HallusionB"}


class CollectError(Exception):
    pass


def read_csv(path, row_sel, metric):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and metric not in rows[0]:
        raise CollectError(f"{path}: no column {metric!r} (columns: {list(rows[0])})")
    if row_sel is None:
        if len(rows) != 1:
            raise CollectError(f"{path}: expected one data row, found {len(rows)}")
        hit = rows
    else:
        hit = [r for r in rows if all(str(r.get(k, "")).strip() == v for k, v in row_sel.items())]
        if len(hit) != 1:
            raise CollectError(f"{path}: {len(hit)} rows match {row_sel}")
    return float(hit[0][metric])


def read_json(path, metric):
    d = json.load(open(path))
    if not isinstance(d.get(metric), (int, float)):
        raise CollectError(f"{path}: no numeric top-level {metric!r}")
    return float(d[metric])


def charxiv_rescored(judged_xlsx):
    """The rescore_charxiv.py output for this judge file, when present and made from its current version."""
    rescored = judged_xlsx[:-len(".xlsx")] + "_rescored.xlsx"
    if not os.path.exists(rescored):
        return None
    if os.path.getmtime(rescored) < os.path.getmtime(judged_xlsx):
        raise CollectError(f"{rescored} is older than {judged_xlsx}; run rescore_charxiv.py again or delete it")
    import pandas as pd
    return float(pd.read_excel(rescored)["score"].mean()), rescored


def score(root, model, dataset, spec, run=None):
    """-> (score in percent, source record) or None when the benchmark has no result for this model."""
    suffix, row_sel, metric, scale = spec
    pattern = f"{root}/{model}/{run or '*'}/{model}_{dataset}{suffix}"
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    if len(files) > 1:
        runs = [os.path.basename(os.path.dirname(f)) for f in files]
        raise CollectError(f"{model} / {dataset}: results in several runs {runs}; choose one with --run")
    path, note = files[0], ""
    if dataset.startswith("CharXiv"):
        judged = path.replace(f"_{JUDGE}_acc.csv", f"_{JUDGE}.xlsx")
        res = charxiv_rescored(judged) if os.path.exists(judged) else None
        if res is not None:
            v, path = res
            note = "failed judge calls re-judged"
            return v * 100, dict(run=os.path.basename(os.path.dirname(path)), file=os.path.basename(path),
                                 split="", metric="mean score", note=note)
    v = read_json(path, metric) if suffix.endswith(".json") else read_csv(path, row_sel, metric)
    v = v * scale
    if not 0.0 <= v <= 100.0:
        raise CollectError(f"{path}: {metric} = {v / scale} gives {v} percent; check the scale in SPEC")
    split = "" if row_sel is None else ", ".join(f"{k}={val}" for k, val in row_sel.items())
    return v, dict(run=os.path.basename(os.path.dirname(path)), file=os.path.basename(path), split=split, metric=metric,
                   note=note)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["full", "lite"], required=True)
    ap.add_argument("--root", help="evaluation output root (default <COMT_EVAL_DIR>/outputs_<mode>)")
    ap.add_argument("--run", help="run directory name to read for every model (when a model has several runs)")
    a = ap.parse_args()
    root = a.root or os.path.join(os.path.abspath(os.environ.get("COMT_EVAL_DIR", "eval_outputs")), f"outputs_{a.mode}")
    spec = SPEC if a.mode == "full" else LITE_SPEC
    datasets = list(spec)
    models = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and d not in ("logs", "configs"))
    table, sources, errors = {}, [], []
    for m in models:
        table[m] = {}
        for d in datasets:
            try:
                res = score(root, m, d, spec[d], a.run)
            except (CollectError, ValueError, KeyError) as exc:
                errors.append(f"{m} / {d}: {exc}")
                res = None
            table[m][d] = None if res is None else res[0]
            if res is not None:
                sources.append(dict(model=m, benchmark=d, score=f"{res[0]:.2f}", **res[1]))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(1)
    cols = [SHORT.get(d, d) for d in datasets]
    print("| model | " + " | ".join(cols) + " | avg |")
    print("|" + "---|" * (len(cols) + 2))
    for m in models:
        vals = [table[m][d] for d in datasets]
        avg = f"{sum(vals) / len(vals):.1f}" if all(v is not None for v in vals) else "-"
        print(f"| {m} | " + " | ".join("-" if v is None else f"{v:.1f}" for v in vals) + f" | {avg} |")
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + datasets)
        for m in models:
            w.writerow([m] + ["" if table[m][d] is None else f"{table[m][d]:.2f}" for d in datasets])
    with open(os.path.join(root, "summary_sources.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "benchmark", "score", "run", "file", "split", "metric", "note"])
        w.writeheader()
        w.writerows(sources)


if __name__ == "__main__":
    main()
