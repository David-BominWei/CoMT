# Data

The training data is released as one Hugging Face dataset:
[Deiweiwei/CoMT-training-data](https://huggingface.co/datasets/Deiweiwei/CoMT-training-data). It has two configs.

| config | used by | content | download |
|---|---|---|---|
| `sft` | SFT warm-up | 12,800 multimodal reasoning traces on 10,834 images, with SAM 3 masks, per-object depth and DINOv2 targets, and per-image global targets (DINOv2 gist and a 32x32 depth map in the `gdino` and `gdepth_map` columns) | 2.5 GB |
| `rl` | RL teacher and CoMT RL | the Vero-600k subset without LLM-judged answers, single- and multi-image prompts (56,290 train and 912 validation rows) | 33 GB |

`scripts/prepare_data.py` writes the directories the launchers read. It needs `datasets` and runs in any environment.
It loads the dataset at the commit the released model was trained on (`8fe8996`); pass `--revision main` for the
latest version.

```bash
python scripts/prepare_data.py sft data/sft    # COMT_SFT_DATA
python scripts/prepare_data.py rl  data/rl     # COMT_DATA_DIR
```

## SFT data (`COMT_SFT_DATA`)

```
comt_sft.json                 12,800 rows; image and mask paths are relative to this directory
images/                       10,834 images
sam_masks/<id>.npz            SAM 3 masks of the instance tokens
sam_masks/sam3_1per_mask_depth/<id>.npz   per-object depth targets
sam_masks/sam3_1per_mask_dino/<id>.npz    per-object DINOv2 targets
global_gist/<key>.npz         per-image global targets (gdino [4,1024], gdepth_map [32,32])
depth_field/<key>.npz         dense Depth Anything V2 features, built locally (98 GB)
dino_field/<key>.npz          dense DINOv2 patch features, built locally (13 to 27 GB)
```

The two dense field caches are not in the release because of their size. They are deterministic functions of the
images and the frozen experts, so `scripts/build_sft_caches.py` rebuilds them exactly. It runs on one GPU in about 40 minutes and can be split over several GPUs with `--shard i/n`.

```bash
COMT_TEACHERS_DIR=weights CUDA_VISIBLE_DEVICES=0 python scripts/build_sft_caches.py data/sft
```

The SFT launcher checks before it starts that every image, mask and cache file the data uses is present and readable
(`scripts/check_sft_caches.py`), and stops with a list of what is missing or damaged. Global gists and per-object
depth / DINOv2 targets are optional per file: the released data has none for some images and masks, and training skips
that loss term there. The checker counts them; `--strict` requires them.

The per-image caches are named `md5(image path relative to COMT_SFT_DATA)[:16]`. The launcher passes
`cache_key_root=$COMT_SFT_DATA` so that the names match.

## RL data (`COMT_DATA_DIR`)

```
vero_subset_nojudge_multi_image_{train,val_small}.verl.jsonl   CoMT RL (single- and multi-image prompts)
vero_subset_nojudge_{train,val_small}.verl.jsonl               text-only RL teacher (the original Vero subset, without the multi-image rows CoMT adds)
images/
```

The prompts come from [Vero-600k](https://huggingface.co/datasets/zlab-princeton/Vero-600k). Rows whose answers need an
LLM judge are left out. Image paths in the jsonl files are relative to `COMT_DATA_DIR`.

The reconstruction of the original subset treats `extra_info.multi_image` as the marker for rows added by CoMT,
**not** as a test of how many images a row contains. It leaves the existing selection unchanged. To verify this provenance against the
original teacher training files, supply their directory:

```bash
python scripts/prepare_data.py rl data/rl --verify-original-from /absolute/path/to/original_rl
```

The directory must hold the original files under the names `vero_subset_nojudge_train.verl.jsonl` and
`vero_subset_nojudge_val_small.verl.jsonl` (rename them if they carry another name). Before writing each split, the script compares its ID multiset
(including duplicate counts) with the original and stops on a mismatch. This verifies sample membership, not
prompt/image content or sampling weights. Without the original files this correspondence remains unverified.

The RL grounding reward extracts noun phrases from each rollout with gpt-4o-mini. Set `OPENAI_API_KEY`, or point
`COMT_ENV_FILE` at a `.env` file that holds it.

Next: [train](Train.md).

