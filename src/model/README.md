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
| `heads/recon_heads.py`, `heads/field_decoder.py` | field reconstruction and Depth Anything level heads |
| `heads/pointer.py` | the `<point>` pointer projector |

What stays out of here: the Qwen3-VL patches (rope index under the attention bottleneck, forward shims).
SFT runs transformers 4.57 and RL runs 5.20, and the patch code differs between them. Each trainer keeps its own
patch and calls into this package.

## Names in the paper and in the code

| paper | code |
|---|---|
| gdino tokens (scene semantics) | channel `gdino`: `<\|gdino_start\|>`, `<\|gdino_pad_1\|>` ... `<\|gdino_pad_16\|>`, `<\|gdino_end\|>` |
| gdepth tokens (scene depth) | channel `gdepth`: `<\|gdepth_start\|>`, 4 x `<\|gdepth_pad\|>`, `<\|gdepth_end\|>` |
| the two scene-level groups together | "global gist" (`enable_gist_head`, `global_gist_dir`) |
| instance tokens | channel `sam`: `<\|sam_start\|>`, 4 x `<\|sam_pad\|>`, `<\|sam_end\|>`; "anchor" tokens in the SFT code (`enable_anchor_tokens`, `anchor_supervisor.py`, `sam_branch.py`) |
| an instance group that reports an absent object | the group closes with `<\|sam_empty\|>` in place of `<\|sam_end\|>` |
| point | `<point>`, `<point_end>`; the `pointer_*` options and `heads/pointer.py` |
| visual token group | "span"; the tokens between its start and end tokens are "pads" |
| frozen vision experts | "teachers": `teachers.py`, `src/experts`, `COMT_TEACHERS_DIR` |
| lightweight heads | `CoMTHeads` in `heads/` (file `anchor_supervisor.bin`); in SFT, `SamBranch` and `AnchorSupervisor` of `comt_sft` |
| attention bottleneck | `enable_bottleneck_mask`, `bottleneck_prob`, `COMT_BOTTLENECK_SCHEDULE`, `COMT_BN_*` |
| filling in the pads of a group during generation | "span guard": `comt_rl/span_guard.py` (`CoMTSpanGuard`, a vLLM logits processor) |
| Stage 1, supervised warm-up | `src/train/sft` (`comt_sft`), `scripts/train_comt_stage1_warmup.sh` |
| Stage 2, reinforcement learning | `src/train/rl` (`comt_rl`): RL-1 then RL-2, run by `scripts/train_comt_stage2_rl.sh`. The scripts and configs number these as stages 3 and 4, because the teacher run is their stage 2 |
| answer reward R_answer | the Vero task reward, `verl/workers/reward_manager/vero_vllm_judge.py` |
| visual reward R_visual (R_gdino, R_gdepth, R_instance, R_penalty) | `R_ground` = `R_gdino` + c (`R_depth` + `R_local`) - `R_pen` in `comt_rl/grounding_quality.py`: `quality_reward` pays the emission parts and the penalty, `CoMTTrainerMixin._comt_quality_topup` adds the quality bonuses. Grounding service `comt_rl/ground_server.py`; config `reward_kwargs.comt_grounding` |
| token-level advantage | `comt.tok_adv_*`, `CoMTTrainerMixin._comt_token_advantage` |
| on-policy distillation | `comt.opd`, `CoMTTrainerMixin._comt_opd_mask`; the teacher is `COMT_OPD_TEACHER` |
| the text-only teacher (Vero) | `scripts/train_teacher.sh`, config `vero_teacher` |

## Provenance

- `heads/recon_heads.py` and `heads/field_decoder.py`: the head modules of the SFT trainer, unchanged (the SFT code imports
  them from here).
- `heads/pointer.py`: the `PointerProjector` class of the SFT trainer (`comt_sft/anchor_supervisor.py`).
- `heads/comt_heads.py`: the head loader of the RL stages. It strict-loads the SFT checkpoint-400 heads and the best RL heads.
- `tokens.py`: the `add_tokens` list of the SFT config (`src/train/sft/configs/comt_sft.yaml`) and `channel_ids` from
  `comt_rl/actor_aux.py`. The single `<|gdino_pad|>` layout of earlier checkpoints is not supported.

## Heads directory format

| file | content |
|---|---|
| `heads_config.json` | `hidden_size` 2560, `dino_feature_dim` 1024, `field_grid` 37, `decoder_d_model` 256, `decoder_layers` 2, `gdepth_tokens_per_level` 1, `pointer_projector_hidden` 0 |
| `anchor_supervisor.bin` or `heads.safetensors` | plain state dict, 87 tensors under `sam_branch.*` and `pointer_projector.*` |
