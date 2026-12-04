# model (`comt_model`)

Model code shared by SFT (`src/train/sft`) and RL (`src/train/rl`). Pure PyTorch.

Installed from the repo root with `pip install -e .`, under the import name `comt_model`:

```python
from comt_model import ADDED_TOKENS, channel_ids, load_heads
```

| file | content |
|---|---|
| `tokens.py` | the 27 added tokens in SFT order, and `channel_ids(tokenizer)` (start / pads / end / empty id per channel) |
| `heads/comt_heads.py` | `CoMTHeads` (42.8M parameters) and `load_heads(heads_dir)` with a strict load |
| `heads/v80_heads.py`, `heads/field_decoder.py` | field reconstruction and Depth Anything level heads |
| `heads/pointer.py` | the `<point>` pointer projector |

What stays out of here: the Qwen3-VL patches (rope index under the attention bottleneck, forward shims).
SFT runs transformers 4.57 and RL runs 5.20, and the patch code differs between them. Each trainer keeps its own
patch and calls into this package.

## Provenance

- `heads/v80_heads.py` and `heads/field_decoder.py`: the head modules of the SFT trainer, unchanged (the SFT code imports
  them from here). The v96 heads keep the v80 architecture.
- `heads/pointer.py`: the `PointerProjector` class of the SFT trainer (`comt_sft/anchor_supervisor.py`).
- `heads/comt_heads.py`: the head loader of the RL stages. It strict-loads the SFT checkpoint-400 heads and the best RL heads.
- `tokens.py`: the `add_tokens` list of the v96 SFT config (`src/train/sft/configs/comt_v96.yaml`) and `channel_ids` from
  `comt_rl/actor_aux.py`. The legacy single `<|gdino_pad|>` layout (v92 and older) is not supported.

## Heads directory format

| file | content |
|---|---|
| `heads_config.json` | `hidden_size` 2560, `dino_feature_dim` 1024, `v80_field_grid` 37, `v80_decoder_d_model` 256, `v80_decoder_layers` 2, `gdepth_tokens_per_level` 1, `pointer_projector_hidden` 0 |
| `anchor_supervisor.bin` or `heads.safetensors` | plain state dict, 87 tensors under `sam_branch.*` and `pointer_projector.*` |
