# depth_anything_v2 (vendored)

- Upstream: https://github.com/DepthAnything/Depth-Anything-V2
- Upstream commit: `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf` (2026-03-24).
  The `depth_anything_v2/` code is byte-identical in every upstream commit since `2cbc36a` (2024-06-14), so any of them gives the same files.
- License: Apache-2.0 (code, see `LICENSE`). The Depth-Anything-V2-Large weights are CC-BY-NC-4.0 and are not in this repo.
- This copy is the code that the v96 SFT heads and the RL teachers module ran.

## Local changes

One file differs from upstream:

- `dinov2_layers/attention.py`: `Attention.forward` uses `torch.nn.functional.scaled_dot_product_attention`
  instead of the explicit `softmax(q @ k^T) @ v`. It is mathematically equivalent. It is not guaranteed to be bit-identical.
  We keep it because the caches and checkpoints were produced with it.

Only the `depth_anything_v2/` package is vendored. Upstream `app.py`, `run*.py` and `metric_depth/` are not included.

## Import

The package keeps its upstream name. It is installed from the repo root (`pip install -e .[experts]`, which also
pulls `opencv-python-headless` and `torchvision`):

```python
from depth_anything_v2.dpt import DepthAnythingV2
model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
```

## Weights

- Hugging Face: `depth-anything/Depth-Anything-V2-Large`, file `depth_anything_v2_vitl.pth`, revision
  `cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9` (sha256 `a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345`).
- Downloaded by `scripts/download_weights.sh`, which checks the revision and the sha256.
