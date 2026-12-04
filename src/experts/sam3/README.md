# sam3 (vendored)

- Upstream: https://github.com/facebookresearch/sam3
- Upstream commit: `2345a4ad109ac29c569da749c91d84f10dc08c40` (2026-09-18, "Evict streamed SAM3 frame outputs").
  This is the revision that the RL environment ran.
- Local patch: `patches/sam3-2345a4a-rl-env.patch` is applied. It is the same patch as in the RL environment on the training host.
- License: SAM License (see `LICENSE`). Redistribution is allowed under that license, and the license must ship with the code.
  Publications that use SAM3 must acknowledge it.
- Only the `sam3/` package and its packaging files are vendored. Upstream examples, notebooks, tests
  (including `sam3/perflib/tests/`), scripts and docs are not included.

## Local changes

`patches/sam3-2345a4a-rl-env.patch`, applied to this copy:

- `sam3/model/decoder.py`: the decoder FFN casts `tgt` to the weight dtype. The FFN runs with autocast off, so a bf16 teacher needs this cast.
- `sam3/model_builder.py`: the BPE vocab path uses `importlib.resources` instead of `pkg_resources`. `pkg_resources` was removed in setuptools >= 82.

Both are dtype / packaging fixes. The model and its weights are unchanged.

## SFT vs RL

The SFT environment ran upstream `f6e51f5` with `patches/sam3-f6e51f5-sft-env.patch`. That patch has the same FFN cast.
It also has two rewrites that are mathematically equivalent: `need_weights=False` in the decoder attention (SDPA fast path)
and the dot-product score written as an elementwise product and sum.
The SFT patch is kept here as a record only. It is not applied to this copy.

The two revisions were checked on the training host with the same `sam3.pt` under bf16 autocast (3 images x 8 prompts).
45 of 46 detections match. Mask IoU is 0.995 on average and 0.973 at minimum. Scores differ by 0.002 on average.
The RL code gives one extra borderline detection at score 0.31 (threshold 0.3).
The two revisions are equivalent to bf16 noise for the image model. The SAM 3.1 changes between them are in the video pipeline.

## Install

```bash
pip install -e src/experts/sam3
```

Upstream does not declare two packages that the image model imports: install `einops` and `pycocotools` as well.

The import name stays `sam3`:

```python
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
```

## Weights

- Hugging Face `facebook/sam3` (gated: request access on the Hub first), revision `3c879f39826c281e95690f02c7821c4de09afae7`, file `sam3.pt`
  (sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`).
- Load with `build_sam3_image_model(checkpoint_path=<path to sam3.pt>, load_from_HF=False)`.
- `scripts/download_weights.sh` downloads that revision and checks the sha256.
