# sft

Stage 1, the SFT warm-up: LLaMA-Factory plus our `comt_sft` package (`stage: comt`).

- Launcher: `scripts/train_comt_stage1_warmup.sh`; the no-token ablation: `scripts/train_pure_stage1_warmup.sh`
  (same config with the token, head and bottleneck switches off, data stripped by `scripts/strip_visual_tokens.py`).
- Config: `configs/comt_sft.yaml`.
- What is vendored and what we changed: `VENDORED.md`.

## Data

`COMT_SFT_DATA` is written from the released data (HF dataset `Deiweiwei/CoMT-training-data`, config `sft`;
the per-image global targets are its `gdino` / `gdepth_map` columns) by `python scripts/prepare_data.py sft <COMT_SFT_DATA>`:

```
comt_sft.json                 12,800 rows; image and sam3_precomputed_masks_file paths relative to this directory
images/                       10,834 images
sam_masks/<id>.npz            SAM3 masks; sam3_1per_mask_depth/<id>.npz and sam3_1per_mask_dino/<id>.npz hold the
                              per-object depth and DINOv2 targets (keyed by the mask file's basename)
global_gist/<key>.npz         per-image global targets (gdino[4,1024], gdepth_map[32,32])
depth_field/<key>.npz         per-image dense Depth Anything levels, field[4,37,37,1024] fp16  (not released, 98 GB)
dino_field/<key>.npz          per-image DINOv2 patch field, field[gh,gw,1024] fp16 + grid     (not released, 27 GB)
```

The per-image caches are keyed by `md5(path of the image relative to COMT_SFT_DATA)[:16]`; the launcher passes
`media_dir=$COMT_SFT_DATA` (relative paths in the json resolve from there) and `cache_key_root=$COMT_SFT_DATA`
(`SamBranch._cache_key`). With `cache_key_root` unset the key is the md5 of the path string as given, which is how the
original host's caches were keyed. The two field caches are deterministic functions of the images and the frozen
experts (Depth-Anything-V2-Large levels 4/11/17/23 at 518 px, L2-normalised per patch; dinov2-with-registers-large):
`COMT_TEACHERS_DIR=<weights> python scripts/build_sft_caches.py <COMT_SFT_DATA>` builds both (one GPU, about 40 min, can be
sharded). The launcher checks that every image, mask and cache file the data uses is present and readable before it starts
(`scripts/check_sft_caches.py`) and stops with a list of what is missing or damaged (global gists and per-object
targets may be absent for some files; see [docs/Data.md](../../../docs/Data.md)).
