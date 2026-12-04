"""Check that every file the CoMT SFT warm-up reads is present and readable for the rows that use it.

  python scripts/check_sft_caches.py <COMT_SFT_DATA> [dataset json, default comt_v95_depthall.json]

A file is required where the trace uses it, with the same rules as the scripts that write it:
  images, v80_dino_field             every image
  v95_global_gist                    images of rows with a global block (<|gdino_start|> or <|gdepth_start|>)
  v95_depth_field                    images of rows with a depth block (<|gdepth_start|>), as in build_sft_caches.py
  sam_masks and the per-object       rows with a SAM mask file (sam3_precomputed_masks_file)
  depth / DINOv2 targets
Every .npz is opened and must hold its arrays, so truncated or damaged files are caught too.
Exits with status 1 and lists what is missing or unreadable. A missing file would otherwise turn its loss term into 0
for that image. The two dense field caches are built by scripts/build_sft_caches.py.
"""
import hashlib
import json
import os
import sys
import zipfile

import numpy as np


def key(rel):
    return hashlib.md5(rel.encode()).hexdigest()[:16]


def problem(path, arrays):
    """None if the file is fine, else a short reason. arrays: names an .npz must hold."""
    if not os.path.isfile(path):
        return "missing"
    if os.path.getsize(path) == 0:
        return "empty"
    if path.endswith(".npz"):
        try:
            with zipfile.ZipFile(path) as z:
                names = {n[:-4] for n in z.namelist() if n.endswith(".npy")}
                lost = [a for a in arrays if a not in names]
                if lost:
                    return "no " + ", ".join(lost)
                # Reading members checks decompression and CRC, not just the ZIP directory.
                damaged = z.testzip()
                if damaged:
                    return "damaged member " + damaged
            with np.load(path, allow_pickle=False) as data:
                for name in arrays or sorted(names):
                    # np.load is lazy: indexing forces the array payload to be decoded.
                    value = data[name]
                    if not isinstance(value, np.ndarray):
                        return "invalid numpy array " + name
                    del value
        except (zipfile.BadZipFile, OSError, ValueError, EOFError, RuntimeError) as exc:
            return "unreadable: " + str(exc)
    return None


def main():
    root = os.path.abspath(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "comt_v95_depthall.json"
    rows = json.load(open(os.path.join(root, name)))

    need_global, need_depth, masks = {}, {}, set()
    for r in rows:
        text = "".join(c["value"] for c in r["conversations"])
        dep = "<|gdepth_start|>" in text
        glob = dep or "<|gdino_start|>" in text
        for im in r["image"] if isinstance(r["image"], list) else [r["image"]]:
            need_global[im] = need_global.get(im, False) or glob
            need_depth[im] = need_depth.get(im, False) or dep
        if r.get("sam3_precomputed_masks_file"):
            masks.add(r["sam3_precomputed_masks_file"])
    images, masks = sorted(need_global), sorted(masks)

    J = os.path.join
    checks = {  # cache -> ([files], arrays each .npz must hold)
        "images": ([J(root, im) for im in images], ()),
        "v80_dino_field": ([J(root, "v80_dino_field", key(im) + ".npz") for im in images], ("field", "grid")),
        "v95_global_gist": ([J(root, "v95_global_gist", key(im) + ".npz") for im in images if need_global[im]],
                            ("gdino", "gdepth_map")),
        "v95_depth_field": ([J(root, "v95_depth_field", key(im) + ".npz") for im in images if need_depth[im]],
                            ("field", "grid", "levels")),
        "sam_masks": ([J(root, m) for m in masks], ()),
        "sam_masks/sam3_1per_mask_depth": ([J(root, "sam_masks/sam3_1per_mask_depth", os.path.basename(m)) for m in masks],
                                           ("object_depths",)),
        "sam_masks/sam3_1per_mask_dino": ([J(root, "sam_masks/sam3_1per_mask_dino", os.path.basename(m)) for m in masks],
                                          ("object_dino",)),
    }
    bad = False
    for cache, (files, arrays) in checks.items():
        found = [(f, problem(f, arrays)) for f in files]
        found = [(f, p) for f, p in found if p]
        print(f"{cache:34s} {len(files) - len(found):6d} / {len(files):6d}" + ("" if not found else f"   BAD {len(found)}"))
        for f, p in found[:5]:
            print(f"    {os.path.relpath(f, root)}  ({p})")
        bad |= bool(found)
    if bad:
        print("Some training files are missing or unreadable. Run scripts/prepare_data.py sft and "
              "scripts/build_sft_caches.py (see docs/Data.md).", file=sys.stderr)
        sys.exit(1)
    print(f"all files present for {len(rows)} rows and {len(images)} images")


if __name__ == "__main__":
    main()

