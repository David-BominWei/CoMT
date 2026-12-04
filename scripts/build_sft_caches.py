"""Build the two dense per-image teacher caches of the SFT warm-up that are not in the data release:

  <COMT_SFT_DATA>/v80_dino_field/<key>.npz    DINOv2 patch field, field[37,37,1024] fp16 + grid    every image
  <COMT_SFT_DATA>/v95_depth_field/<key>.npz   Depth Anything V2 levels [4,11,17,23], field[4,37,37,1024] fp16 + grid + levels
                                              images whose trace has a depth span (<|gdepth_start|>)
with key = md5(path of the image relative to COMT_SFT_DATA)[:16], the key rule of the released data
(cache_key_root in the launcher). Deterministic functions of the images and the frozen experts (comt_model.teachers),
so the result equals the caches of the original run. About 13 GB (DINO) + 98 GB (depth) for the 10,834 images,
~20 min per cache on one RTX A6000; files already present are skipped, so it can be split over GPUs with --shard.

  COMT_TEACHERS_DIR=<expert weights> CUDA_VISIBLE_DEVICES=0 python scripts/build_sft_caches.py <COMT_SFT_DATA> [--shard 0/4]
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image

from comt_model.teachers import DA_LEVELS, CoMTTeachers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="COMT_SFT_DATA (holds comt_v95_depthall.json and images/)")
    ap.add_argument("--json", default="comt_v95_depthall.json")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th image starting at i")
    ap.add_argument("--only", choices=["dino", "depth"], help="build one cache only")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many images (testing)")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    root = os.path.abspath(a.data_dir)
    rows = json.load(open(os.path.join(root, a.json)))
    need_depth = {}
    for r in rows:
        dep = any("<|gdepth_start|>" in c["value"] for c in r["conversations"])
        for p in r["image"]:
            need_depth[p] = need_depth.get(p, False) or dep
    images = sorted(need_depth)[i::n]
    if a.limit:
        images = images[: a.limit]
    dino_dir, depth_dir = os.path.join(root, "v80_dino_field"), os.path.join(root, "v95_depth_field")
    os.makedirs(dino_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    load = tuple(x for x in ("dino", "depth") if a.only in (None, x))
    T = CoMTTeachers("cuda", load=load)
    done = {"dino": 0, "depth": 0, "skip": 0}
    t0 = time.time()
    for k, p in enumerate(images):
        key = hashlib.md5(p.encode()).hexdigest()[:16]
        todo = []
        if "dino" in load and not os.path.exists(os.path.join(dino_dir, key + ".npz")):
            todo.append("dino")
        if "depth" in load and need_depth[p] and not os.path.exists(os.path.join(depth_dir, key + ".npz")):
            todo.append("depth")
        if not todo:
            done["skip"] += 1
            continue
        img = Image.open(os.path.join(root, p)).convert("RGB")
        if "dino" in todo:
            fld = T.dino_field(img)
            np.savez_compressed(os.path.join(dino_dir, key + ".npz"), field=fld, grid=np.array(fld.shape[:2], np.int32))
            done["dino"] += 1
        if "depth" in todo:
            fld = T.depth_levels(img)
            np.savez(os.path.join(depth_dir, key + ".npz"), field=fld, grid=np.array(fld.shape[1:3], np.int32),
                     levels=np.array(DA_LEVELS, np.int32))
            done["depth"] += 1
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(images)} {done} {time.time() - t0:.0f}s", flush=True)
    print(f"done {done} in {time.time() - t0:.0f}s: {dino_dir}, {depth_dir}")


if __name__ == "__main__":
    main()
