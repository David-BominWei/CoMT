"""Materialise the released training data (HF dataset Deiweiwei/CoMT-training-data) into the directories the
launchers read.

  python scripts/prepare_data.py sft <COMT_SFT_DATA>     comt_sft.json, images/, sam_masks/, global_gist/
  python scripts/prepare_data.py rl  <COMT_DATA_DIR>     vero_subset_nojudge_{multi_image_,}{train,val_small}.verl.jsonl, images/

The SFT per-image caches are keyed by md5(path relative to COMT_SFT_DATA)[:16]; the two dense field caches
(depth_field, dino_field) are not in the release and are built from the images (src/train/sft/README.md).
The `multi_image` files are the RL data of CoMT: the original Vero subset plus the multi-image rows CoMT adds
(extra_info.multi_image) to raise the share of multi-image prompts. The files without `multi_image` in the name are the
original Vero subset, which trains the teacher. Needs `datasets` (pip install datasets).
"""
import argparse
import hashlib
import json
import os

import numpy as np
from datasets import Image, Sequence, load_dataset

REPO = "Deiweiwei/CoMT-training-data"
REVISION = "8fe8996b4752c5c4a8dc838f76964dc6a717c0ab"   # the dataset commit the released model was trained on


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def raw_images(ds):
    """Decode nothing: the stored bytes are the original image files."""
    return ds.cast_column("images", Sequence(Image(decode=False)))


def prepare_sft(out, repo, revision=None):
    ds = raw_images(load_dataset(repo, "sft", split="train", revision=revision))
    rows, written = [], set()
    for sub in ("sam3_1per_mask_depth", "sam3_1per_mask_dino"):
        os.makedirs(os.path.join(out, "sam_masks", sub), exist_ok=True)
    gist_dir = os.path.join(out, "global_gist")
    os.makedirs(gist_dir, exist_ok=True)
    # the dataset column that holds the pointer targets ends in `pointer_tag_idx` (it carries a prefix in the release)
    (pointer_column,) = [c for c in ds.column_names if c.endswith("pointer_tag_idx")]
    n = 0
    for r in ds:
        for i, (rel, img) in enumerate(zip(r["image_relpaths"], r["images"])):
            if rel not in written:
                write(os.path.join(out, rel), img["bytes"])
                written.add(rel)
                if r["gdino"] is not None and r["gdino"][i] is not None:  # per-image global targets
                    key = hashlib.md5(rel.encode()).hexdigest()[:16]
                    np.savez_compressed(os.path.join(gist_dir, f"{key}.npz"), gdino=np.asarray(r["gdino"][i], np.float32),
                                        gdepth_map=np.asarray(r["gdepth_map"][i], np.float32), image=np.array(rel))
                    n += 1
        row = {"id": r["id"], "image": r["image_relpaths"], "conversations": r["conversations"], "category": r["category"]}
        if r["tool_usage_label"] is not None:
            row["tool_usage_label"] = r["tool_usage_label"]
        for k in ("sam3_prompts", "sam3_segmentation_prompts", "sam3_exact_tokens_per_seg"):
            if r[k] is not None:
                row[k] = r[k]
        if r[pointer_column] is not None:
            row["pointer_tag_idx"] = r[pointer_column]
        if r["sam3_masks"] is not None:
            rel = f"sam_masks/{r['id']}.npz"
            write(os.path.join(out, rel), r["sam3_masks"])
            row["sam3_precomputed_masks_file"] = rel
            if r["object_depths"] is not None:
                np.savez(os.path.join(out, "sam_masks", "sam3_1per_mask_depth", f"{r['id']}.npz"),
                         object_depths=np.asarray(r["object_depths"], np.float32))
            if r["object_dino"] is not None:
                np.savez(os.path.join(out, "sam_masks", "sam3_1per_mask_dino", f"{r['id']}.npz"),
                         object_dino=np.asarray(r["object_dino"], np.float32))
        rows.append(row)
    with open(os.path.join(out, "comt_sft.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f"{out}: {len(rows)} rows, {len(written)} images, {n} global gists")


def verify_original_ids(records, reference_path):
    """Compare against a JSONL of the original Vero subset; multi_image is a provenance flag, not an image count."""
    from collections import Counter

    with open(reference_path, encoding="utf-8") as f:
        original = [json.loads(line) for line in f if line.strip()]
    def counts(rows):
        # Preserve ID types and multiplicities; duplicate IDs must not disappear in a set comparison.
        return Counter(json.dumps(row["id"], sort_keys=True) for row in rows)
    actual, expected = counts(records), counts(original)
    if actual != expected:
        missing, extra = expected - actual, actual - expected
        raise ValueError(
            f"ID mismatch against {reference_path}: "
            f"{sum(missing.values())} missing, {sum(extra.values())} extra; "
            f"examples missing={list(missing)[:5]}, extra={list(extra)[:5]}. "
            "Check the provenance of extra_info.multi_image before using this teacher data."
        )
    print(f"IDs verified against {reference_path}: {len(records)} rows")


def prepare_rl(out, repo, verify_original_from=None, revision=None):
    for split, name in (("train", "train"), ("val", "val_small")):
        ds = raw_images(load_dataset(repo, "rl", split=split, revision=revision))
        multi, original = [], []
        for r in ds:
            for rel, img in zip(r["image_relpaths"], r["images"]):
                p = os.path.join(out, rel)
                if not os.path.exists(p):
                    write(p, img["bytes"])
            # Vero's extra_info (the id repeated, nulls kept) plus the multi-image fields on multi-image rows only
            e = {"id": r["id"], **{k: r["extra_info"][k] for k in ("split", "index", "question", "answer", "reward_type", "tolerance")}}
            if r["extra_info"]["multi_image"]:
                e.update({k: r["extra_info"][k] for k in ("multi_image", "n_images", "template", "source_ids", "target_image_index")})
            rec = {"id": r["id"], "data_source": r["data_source"], "prompt": r["prompt"], "images": r["image_relpaths"],
                   "ability": r["ability"], "reward_model": r["reward_model"], "extra_info": e}
            multi.append(rec)
            if not e.get("multi_image"):   # multi_image marks the rows CoMT added
                original.append(rec)
        if verify_original_from:
            reference = os.path.join(verify_original_from, f"vero_subset_nojudge_{name}.verl.jsonl")
            verify_original_ids(original, reference)
        for tag, recs in (("multi_image_", multi), ("", original)):
            with open(os.path.join(out, f"vero_subset_nojudge_{tag}{name}.verl.jsonl"), "w") as f:
                for rec in recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{out}: {split} {len(multi)} rows with the multi-image rows, {len(original)} rows of the original subset")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["sft", "rl"])
    ap.add_argument("out")
    ap.add_argument("--repo", default=REPO, help="dataset repo id or a local path with the same configs")
    ap.add_argument("--revision", default=REVISION,
                    help="dataset commit to load (default: the one the released model used; 'main' for the latest)")
    ap.add_argument("--verify-original-from", metavar="ORIGINAL_RL_DIR",
                    help="RL only: require the ID multisets of the generated original-subset files (train, validation) "
                         "to match the files of the same names in this directory")
    a = ap.parse_args()
    if a.verify_original_from and a.part != "rl":
        ap.error("--verify-original-from is only supported for rl")
    os.makedirs(a.out, exist_ok=True)
    revision = a.revision if a.repo == REPO else None   # a local path has no revisions
    if a.part == "sft":
        prepare_sft(a.out, a.repo, revision)
    else:
        prepare_rl(a.out, a.repo, a.verify_original_from, revision)


if __name__ == "__main__":
    main()

