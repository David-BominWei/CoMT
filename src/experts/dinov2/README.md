# dinov2

DINOv2 is loaded through `transformers`, so no model code is vendored here.

- Model: `facebook/dinov2-with-registers-large`, Hugging Face revision `e4c89a4e05589de9b3e188688a303d0f3c04d0f3`
  (`model.safetensors` sha256 `edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b`); `scripts/download_weights.sh`
  fetches the snapshot into `COMT_TEACHERS_DIR/dinov2-with-registers-large/`, which the code loads from.
- Used for: the DINO field and gist caches for SFT, and the RL probes (37 x 37 x 1024 patch field, 518 px bicubic input, ImageNet normalisation).
- Loading must pin the revision, so an upstream update on the Hub cannot change the weights:

```python
from transformers import AutoModel
dino = AutoModel.from_pretrained(f"{COMT_TEACHERS_DIR}/dinov2-with-registers-large")
```

- The model code comes from the pinned `transformers` version in `requirements/`.
- `facebook/dinov2-large` (no registers, revision `47b73eef`) is a legacy option in the precompute scripts. CoMT does not use it.

