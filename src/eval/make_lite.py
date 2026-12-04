"""Build "lite" versions of VLMEvalKit benchmarks: ~300 samples each, split equally across subtasks.

For each dataset we pick groups (a group is one question; for HRBench4K it is the 4 option-rotations of a
question, which are scored together) and spread the budget equally over the subtask column, capping each
subtask at what it has and redistributing the remainder (water-filling). Small datasets are kept whole.

Output: lite_indices/{dataset}.json  = {"indices": [...], "per_stratum": {...}, "spec": {...}}
The eval launcher filters dataset.data to these indices, so VLMEvalKit's official prompts/scoring are unchanged.
"""

import argparse
import json
import os
import random
from collections import defaultdict

os.environ.setdefault("LMUData", os.path.join(os.path.abspath(os.environ.get("COMT_EVAL_DIR", "eval_outputs")), "LMUData"))
from vlmeval.dataset import build_dataset  # noqa: E402

# dataset -> (stratum column or None, target #rows, row filter, group key)
SPECS = {
    "MMMU_DEV_VAL": dict(stratum="l2-category", target=300, filter=lambda d: d["split"] == "validation"),
    "MathVista_MINI": dict(stratum="task", target=300),
    "CharXiv_reasoning_val": dict(stratum="inst_category", target=300),
    "CharXiv_descriptive_val": dict(stratum="qid", target=300),
    "PerceptionBench": dict(stratum="error_category", target=300),
    "CV-Bench-2D": dict(stratum="category", target=300),
    "CV-Bench-3D": dict(stratum="category", target=300),
    "BLINK": dict(stratum="category", target=300),
    "MMVP": dict(stratum=None, target=None),  # 300 rows, scored as image pairs: keep whole
    "RealWorldQA": dict(stratum=None, target=300),
    "VStarBench": dict(stratum=None, target=None),  # 191 rows: keep whole
    # 4 consecutive rows = one question with rotated options (cycle_category 0-3), scored together
    "HRBench4K": dict(stratum="category", target=296, group=lambda d: d["index"] // 4, group_size=4),
    "MME-RealWorld": dict(stratum="category", target=300),  # 9 task categories (5 perception + 4 reasoning)
}


def water_fill(avail: dict, budget: int) -> dict:
    alloc = dict.fromkeys(avail, 0)
    open_keys = {k for k in avail if avail[k] > 0}
    remaining = budget
    while remaining > 0 and open_keys:
        share = max(remaining // len(open_keys), 1)
        for k in sorted(open_keys, key=str):
            take = min(share, avail[k] - alloc[k], remaining)
            alloc[k] += take
            remaining -= take
        open_keys = {k for k in open_keys if alloc[k] < avail[k]}
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(SPECS))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "lite_indices"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for name in args.datasets:
        spec = SPECS[name]
        data = build_dataset(name).data
        if "filter" in spec:
            data = data[spec["filter"](data)]
        gkey = spec["group"](data) if "group" in spec else data["index"]
        gsize = spec.get("group_size", 1)
        data = data.assign(_g=gkey.values)

        groups = data.groupby("_g", sort=True)
        strata = defaultdict(list)  # stratum -> [group ids]
        for g, rows in groups:
            s = rows[spec["stratum"]].iloc[0] if spec["stratum"] else "all"
            strata[str(s)].append(g)

        rng = random.Random(f"{args.seed}-{name}")
        if spec["target"] is None:
            chosen = {s: gs for s, gs in strata.items()}
        else:
            alloc = water_fill({s: len(gs) for s, gs in strata.items()}, spec["target"] // gsize)
            chosen = {s: sorted(rng.sample(gs, alloc[s])) for s, gs in strata.items()}

        keep = {g for gs in chosen.values() for g in gs}
        # keep native index type (int for most datasets, str for e.g. BLINK)
        indices = sorted(i.item() if hasattr(i, "item") else i for i in data.loc[data["_g"].isin(keep), "index"])
        per_stratum = {s: len(gs) * gsize for s, gs in sorted(chosen.items())}
        with open(os.path.join(args.out, f"{name}.json"), "w") as f:
            json.dump({"dataset": name, "n": len(indices), "full_n": int(len(data)), "per_stratum": per_stratum,
                       "stratum": spec["stratum"], "seed": args.seed, "indices": indices}, f, indent=1)
        print(f"{name:26s} {len(indices):4d} / {len(data):5d}  " +
              ", ".join(f"{k}:{v}" for k, v in list(per_stratum.items())[:14]), flush=True)


if __name__ == "__main__":
    main()
