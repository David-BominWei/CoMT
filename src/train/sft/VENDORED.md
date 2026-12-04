# sft: the SFT warm-up trainer

```
src/train/sft/
├── llamafactory/   LLaMA-Factory 0.9.4.dev0 (hiyouga/LLaMA-Factory 6a2eafba), with the changes listed below
├── comt_sft/       our CoMT stage (`stage: comt`): workflow, CoMTTrainer, grounding-head branches, dataset, arguments
├── configs/        comt_v96.yaml (the v96 SFT run), ds_z2.json (DeepSpeed ZeRO-2)
└── pyproject.toml  installs both packages and the llamafactory-cli entry point
```

Install: `pip install -e src/train/sft`, plus `pip install -e .` from the repo root (`comt_model`, `depth_anything_v2`)
and `pip install -e src/experts/sam3`. It runs on transformers 4.57.1 (the paper's SFT environment, python 3.11) and on
transformers 5.20.1 / deepspeed 0.19.7 (the single environment of `scripts/setup_env.sh comt`, python 3.10).

## Upstream

- https://github.com/hiyouga/LLaMA-Factory, commit `6a2eafbae35ef926ca6ec7b6eebb9c0dc1bf3b1a` (2025-12-24, version 0.9.4.dev0).
  License: Apache-2.0 (`LICENSE`).
- This copy is upstream plus the CoMT changes below: the code that trained the v96 SFT checkpoints.

## What differs from upstream

Removed (not used by the CoMT stage; already gone in the fork): `api/`, `chat/`, `webui/`, `eval/`, the `pt`, `rm`, `ppo`,
`dpo`, `kto` and `mca` trainers, `train/test_utils.py`.

Moved out of llamafactory into `comt_sft`, unchanged apart from import paths:

| from | to |
|---|---|
| `train/comt/*.py` (14 modules) | `comt_sft/` |
| `data/comt_dataset.py` | `comt_sft/comt_dataset.py` |
| `hparams/finetuning_args.py`: `CoMTArguments` (the CoMT hyperparameters) | `comt_sft/args.py`; `FinetuningArguments` still inherits it |
| the CoMT checks at the end of `FinetuningArguments.__post_init__` | `CoMTArguments._comt_post_init`, called at the same point |
| `train/comt/v80_heads.py`, `field_decoder.py` | `comt_model.heads` (identical files, shared with RL) |
| `train/comt/anchors/DepthAnything` | `depth_anything_v2` (`src/experts`, identical code) |

Dropped from `train/comt`: `anchor_models.py` (not imported anywhere) and a design note.

What stays in llamafactory, by file (lines added / removed against upstream):

| file | +/- | change |
|---|---|---|
| `data/loader.py` | +175 / -13 | `stage: comt` loads the json rows into `CoMTDataset`, keeps the SAM prompt columns through preprocessing, validates the precomputed-mask column of the tokenized cache |
| `data/processor/supervised.py` | +99 | carries the SAM prompt / mask-file / pointer columns into the tokenized rows (packed and unpacked) |
| `data/data_utils.py`, `data/collator.py`, `data/__init__.py` | +152 | `TorchMapDataset`; `CoMTDataCollatorWith4DAttentionMask` (keeps the CoMT columns in the batch) |
| `hparams/finetuning_args.py` | +107 | `CoMTArguments` base class; LoRA / full EMA options; think-span CE weight options; the `_comt_post_init` call |
| `hparams/parser.py` | +9 / -2 | CoMT LoRA runs keep `ddp_find_unused_parameters=True` (heads are active only on some batches) |
| `model/patcher.py` | +63 / -1 | `COMT_FORCE_NEWTOKEN_INIT=1`: re-init the added-token rows (input and output) at base scale; `infer_dtype` also for training |
| `model/model_utils/embedding.py` | +21 | initialize added tokens that land in Qwen's pre-padded embedding rows |
| `model/adapter.py` | +5 | re-tie `lm_head` to the embeddings after a LoRA merge |
| `train/tuner.py` | +5 / -33 | `stage: comt` -> `comt_sft.run_comt`; the removed trainers dropped |
| `train/sft/trainer.py`, `train/sft/workflow.py`, `train/trainer_utils.py` | +241 / -3 | think-span weighted CE, EMA callbacks, weight tying before training |
| `train/lora_ema.py`, `train/full_ema.py` | new | LoRA-only and full-parameter EMA callbacks (off in v96) |
| `launcher.py`, `train/callbacks.py`, `extras/misc.py` | +10 / -3 | refuse more ranks than GPUs; default wandb project; trl version pin |

## Equivalence with the fork that trained v96

- The 14 moved modules are AST-identical to the originals after resolving imports, except two statements: the
  Depth Anything checkpoint path now comes from `COMT_TEACHERS_DIR` (only used when the depth anchor or the DPT gdepth
  head is on; both are off in v96).
- Added after the move (logging only, losses unchanged): `sam_branch.py` warns when a DINO or depth field file
  is missing or unreadable (that image's field loss is 0, as before) and when a field directory does not exist.
- `comt_dataset.py` is byte-identical. `CoMTArguments` keeps every field in order; three defaults that were host paths
  are now empty strings (the config sets all three). The moved `__post_init__` checks are statement-for-statement the same.
- The other llamafactory files are unchanged, except `train/tuner.py` and `data/loader.py`, whose imports now name
  `comt_sft` (AST-identical after resolving imports).
- `configs/comt_v96.yaml` has the 146 keys of the paper run's SFT config in the same order with the same values; the 7 host paths are empty and set by the launcher, and `deepspeed` points to `configs/ds_z2.json`
  (the same ZeRO-2 file).

## transformers 5 compatibility (2026-12-04)

Changes that let the same code run on transformers 5.20 (all guarded, so 4.57 behaves as before):

- `pyproject.toml`: `requires-python >= 3.10` (upstream says 3.11; the single environment is python 3.10).
- `llamafactory/model/loader.py`: `AutoModelForVision2Seq` (removed in 5) and `trl` (PPO value heads only) are optional imports.
- `llamafactory/hparams/parser.py`: `warmup_ratio` (removed from `TrainingArguments` in 5) becomes a fractional
  `warmup_steps`, which is how 5 expresses a ratio; an explicit `warmup_steps` wins, as before.
- `llamafactory/data/collator.py`: `get_rope_index` takes `mm_token_type_ids` in 5 (text 0, image 1, video 2); the
  collator builds it from `input_ids` with the config's image / video token ids and also passes it to the model, which
  needs it for M-RoPE when the trainer drops the collator's `position_ids`.
- `comt_sft/trainer.py`: the Qwen3-VL rotary-embedding patch uses `recomposition_frequencies` where
  `apply_interleaved_mrope` no longer exists (same interleaving), and `get_rope_index` is patched to reduce the 4D
  bottleneck attention mask to its diagonal, which 4.57 did inside the model and 5 does not (see the Qwen2.5-VL patch next to it).

The two versions compute the same model (fp32 outputs agree to 4e-6 relative); their bf16 results differ by the bf16
rounding error (about 5 percent, equal to either version's error against its own fp32), so training on transformers 5 is
numerically equivalent but not bit-identical. Details and numbers: docs/Install.md.
