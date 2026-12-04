"""Check that every file the CoMT SFT warm-up reads is present for every row of the data.

  python scripts/check_sft_caches.py <COMT_SFT_DATA> [dataset json, default comt_v95_depthall.json]

Exits with status 1 and lists what is missing. A missing file would otherwise turn its loss term into 0 for that
image. The two dense field caches are built by scripts/build_sft_caches.py.
"""
import hashlib
import json
import os
import sys


def key(rel):
    return hashlib.md5(rel.encode()).hexdigest()[:16]


def ok(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def main():
    root = os.path.abspath(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "comt_v95_depthall.json"
    rows = json.load(open(os.path.join(root, name)))
    images = sorted({im for r in rows for im in (r["image"] if isinstance(r["image"], list) else [r["image"]])})
    masks = sorted({r["sam3_precomputed_masks_file"] for r in rows if r.get("sam3_precomputed_masks_file")})

    checks = {  # cache -> the files it must hold
        "images": [os.path.join(root, im) for im in images],
        "sam_masks": [os.path.join(root, m) for m in masks],
        "sam_masks/sam3_1per_mask_depth": [os.path.join(root, "sam_masks/sam3_1per_mask_depth", os.path.basename(m)) for m in masks],
        "sam_masks/sam3_1per_mask_dino": [os.path.join(root, "sam_masks/sam3_1per_mask_dino", os.path.basename(m)) for m in masks],
        "v95_global_gist": [os.path.join(root, "v95_global_gist", key(im) + ".npz") for im in images],
        "v95_depth_field": [os.path.join(root, "v95_depth_field", key(im) + ".npz") for im in images],
        "v80_dino_field": [os.path.join(root, "v80_dino_field", key(im) + ".npz") for im in images],
    }
    bad = False
    for cache, files in checks.items():
        missing = [f for f in files if not ok(f)]
        print(f"{cache:34s} {len(files) - len(missing):6d} / {len(files):6d}" + ("" if not missing else f"   MISSING {len(missing)}"))
        for f in missing[:5]:
            print(f"    {os.path.relpath(f, root)}")
        bad |= bool(missing)
    if bad:
        print("Some training files are missing or empty. Run scripts/prepare_data.py sft and scripts/build_sft_caches.py "
              "(see docs/Data.md).", file=sys.stderr)
        sys.exit(1)
    print(f"all files present for {len(rows)} rows and {len(images)} images")


if __name__ == "__main__":
    main()
