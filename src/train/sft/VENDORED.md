# sft: the SFT warm-up trainer

```
src/train/sft/
├── llamafactory/   LLaMA-Factory 0.9.4.dev0 (hiyouga/LLaMA-Factory 6a2eafba), with the changes listed below
├── comt_sft/       our CoMT stage (`stage: comt`): workflow, CoMTTrainer, grounding-head branches, dataset, arguments
├── configs/        comt_sft.yaml (the SFT run of the paper), ds_z2.json (DeepSpeed ZeRO-2)
└── pyproject.toml  installs both packages and the llamafactory-cli entry point
```

Install: `pip install -e src/train/sft`, plus `pip install -e .` from the repo root (`comt_model`, `depth_anything_v2`)
and `pip install -e src/experts/sam3`. It runs on transformers 4.57.1 (the paper's SFT environment, python 3.11) and on
transformers 5.20.1 / deepspeed 0.19.7 (the single environment of `scripts/setup_env.sh comt`, python 3.10).

## Upstream

- https://github.com/hiyouga/LLaMA-Factory, commit `6a2eafbae35ef926ca6ec7b6eebb9c0dc1bf3b1a` (2025-12-24, version 0.9.4.dev0).
  License: Apache-2.0 (`LICENSE`).
- This copy is upstream plus the CoMT changes below: the code that trained the paper's SFT checkpoints.

## What differs from upstream

Removed (not used by the CoMT stage; already gone in the fork): `api/`, `chat/`, `webui/`, `eval/`, the `pt`, `rm`, `ppo`,
`dpo`, `kto` and `mca` trainers, `train/test_utils.py`.

Moved out of llamafactory into `comt_sft`:

| from | to |
|---|---|
| `train/comt/*.py` | `comt_sft/` |
| `data/comt_dataset.py` | `comt_sft/comt_dataset.py` |
| `hparams/finetuning_args.py`: `CoMTArguments` (the CoMT hyperparameters) | `comt_sft/args.py`; `FinetuningArguments` still inherits it |
| the CoMT checks at the end of `FinetuningArguments.__post_init__` | `CoMTArguments._comt_post_init`, called at the same point |
| `train/comt/v80_heads.py`, `field_decoder.py` | `comt_model/heads/recon_heads.py`, `field_decoder.py` (shared with RL) |
| `train/comt/anchors/DepthAnything` | `depth_anything_v2` (`src/experts`, identical code) |

Dropped from `train/comt`: `anchor_models.py` (not imported anywhere) and a design note.

Removed from `comt_sft` after the move (code of earlier variants that neither released configuration runs):

- the in-trainer RL step (`rl.py`, `rl_*` options); stage 2 runs in `src/train/rl`
- the re-injection and extra-forward variants of `CoMTTrainer.compute_loss` (hidden-state re-injection, carrier tokens,
  the inline teacher, back-projection, the image-blind forward, cross-pass KL) and their helper methods
- the per-object depth anchor branch (`depth_branch.py`; `anchor_model_id` is `sam3`), the visual token bridge
  (`visual_token_bridge.py`), code-token prediction (`codebook.py`) and the latent quantizers (`quantizer.py`; the mode
  was `none`, an identity)
- 113 options of `CoMTArguments` and their checks, and the 31 keys of `configs/comt_sft.yaml` that set them
- debug dumps and probes read from the environment (`COMT_V80_DEBUG`, `COMT_V80_DUMP`, `COMT_V80_MEMDUMP`,
  `COMT_V80_POSPROBE`, `COMT_V80_SLOTABLATE`, `COMT_V80_LOG_SHUFFLE`, `COMT_DUMP_*`, `COMT_CE_PROBE`), the overrides
  `COMT_V80_LOSSMODE`, `COMT_V80_TARGET`, `COMT_V80_SPATIAL_RESIDUAL`, `COMT_EMA_TEACHER`, `COMT_V70_NO_REINJECT`, and the
  run-name check (`COMT_SKIP_NAME_CHECK`)
- in llamafactory: the new-token gradient mask of `train/sft/trainer.py` (option `apply_embed_lr`, off in both released
  configurations) and the option `sam_prompt_distill_log_scale` of `hparams/finetuning_args.py` (read only by removed code)

Renamed after the move (names only; the fork's names carried internal version labels):

- `configs/comt_v96.yaml` -> `configs/comt_sft.yaml`; `train/comt/v80_heads.py` -> `comt_model/heads/recon_heads.py`
- options `v80_field_recon` -> `field_recon`, `v80_dino_field_recon` -> `dino_field_recon`, `v80_loss_mode` ->
  `field_loss_mode`, `v80_decoder_d_model` / `v80_decoder_layers` -> `field_decoder_d_model` / `field_decoder_layers`
- in `sam_branch.py`: the constructor argument `v80_field_grid` -> `field_grid`, the methods `_apply_v80_field_losses`,
  `_v80_field_losses`, `_v80_masked_field_recon` (the `v80_` dropped), and the loss-dict keys `v80_gdino_field_loss` /
  `v80_dino_field_loss` -> `gdino_field_loss` / `dino_field_loss`
- `gdepth_head_mode` values `v80_level_recon` -> `level_recon`, `v83_dpt_recon` -> `dpt_recon`
- environment variable `COMT_V80_DISTINCT_PADS` -> `COMT_GDINO_DISTINCT_PADS`
- default run names: `comt_v96full_tokinit_seed7` -> `comt_warmup`, `comt_v96full_notok_seed7` -> `pure_warmup`
- data written by `scripts/prepare_data.py` and `scripts/build_sft_caches.py`: `comt_v95_depthall.json` -> `comt_sft.json`
  (dataset name `comt_sft`; the no-token twin `comt_v95_depthall_notok` -> `comt_sft_pure`), `v95_global_gist/` ->
  `global_gist/`, `v95_depth_field/` -> `depth_field/`, `v80_dino_field/` -> `dino_field/`, and the row field
  `v49_pointer_tag_idx` -> `pointer_tag_idx`. A data directory prepared earlier needs these renames or a new run of
  `prepare_data.py`; `comt_dataset.py` stops on a row that still has the old field name. The alias `sam3_prompts_v2`,
  which no released row has, is gone from the fallback list of prompt fields.
- keys of `heads_config.json`: `v80_field_grid` -> `field_grid`, `v80_decoder_d_model` / `v80_decoder_layers` ->
  `decoder_d_model` / `decoder_layers`. `load_heads` still reads a file with the old keys.
- unchanged: the state-dict names of the heads

What stays in llamafactory, by file (lines added / removed against upstream):

| file | +/- | change |
|---|---|---|
| `data/loader.py` | +175 / -13 | `stage: comt` loads the json rows into `CoMTDataset`, keeps the SAM prompt columns through preprocessing, validates the precomputed-mask column of the tokenized cache |
| `data/processor/supervised.py` | +99 | carries the SAM prompt / mask-file / pointer columns into the tokenized rows (packed and unpacked) |
| `data/data_utils.py`, `data/collator.py`, `data/__init__.py` | +152 | `TorchMapDataset`; `CoMTDataCollatorWith4DAttentionMask` (keeps the CoMT columns in the batch) |
| `hparams/finetuning_args.py` | +97 | `CoMTArguments` base class; LoRA / full EMA options; think-span CE weight options; the `_comt_post_init` call |
| `hparams/parser.py` | +9 / -2 | CoMT LoRA runs keep `ddp_find_unused_parameters=True` (heads are active only on some batches) |
| `model/patcher.py` | +63 / -1 | `COMT_FORCE_NEWTOKEN_INIT=1`: re-init the added-token rows (input and output) at base scale; `infer_dtype` also for training |
| `model/model_utils/embedding.py` | +21 | initialize added tokens that land in Qwen's pre-padded embedding rows |
| `model/adapter.py` | +5 | re-tie `lm_head` to the embeddings after a LoRA merge |
| `train/tuner.py` | +5 / -33 | `stage: comt` -> `comt_sft.run_comt`; the removed trainers dropped |
| `train/sft/trainer.py`, `train/sft/workflow.py`, `train/trainer_utils.py` | +149 / -3 | think-span weighted CE, EMA callbacks, weight tying before training |
| `train/lora_ema.py`, `train/full_ema.py` | new | LoRA-only and full-parameter EMA callbacks (off in the paper run) |
| `launcher.py`, `train/callbacks.py`, `extras/misc.py` | +10 / -3 | refuse more ranks than GPUs; default wandb project; trl version pin |

## Equivalence with the fork that trained the paper model

- `comt_sft` is the fork's CoMT stage without the code listed under "Removed from `comt_sft`" above. What was removed
  is unreachable under `configs/comt_sft.yaml` with the overrides of `scripts/train_comt_stage1_warmup.sh` and of
  `scripts/train_pure_stage1_warmup.sh`.
- Checked by running the code before and after the removal on the same inputs: 8 optimizer steps on CPU in fp32, on
  8 rows that cover every row type, once per released configuration. The loss of every step, the gradient norms and
  every trained tensor of the model and of the heads are bit-identical. So are the saved files, with two exceptions:
  `training_args.bin` (it pickles the argument list) and the header of `anchor_supervisor.bin`, whose state-dict
  metadata no longer names the removed, parameter-free quantizer module. Its 87 tensors are the same, and a file
  written by either version loads in the other.
- Two statements differ from the fork in the code that is kept: the Depth Anything checkpoint path comes from
  `COMT_TEACHERS_DIR` (only used by the DPT gdepth head, off in the paper run), and `sam_branch.py` warns when a DINO or depth
  field file is missing or unreadable (that image's field loss is 0, as before) and when a field directory does not exist.
- Three `CoMTArguments` defaults that were host paths are now empty strings (the config sets all three).
- One check was added with the renames: `gdepth_head_mode` must be one of the six modes of `sam_branch.py`. Any other
  value, including the old spelling `v80_level_recon`, used to select the InfoNCE head silently and is now an error.
- Logging added afterwards (no change to what is computed): `sam_branch.py` also warns when an object-depth, object-DINO
  or global-gist cache file exists but cannot be read (that sample's loss term is 0, as before), and `trainer.py`
  reports a failing wandb log call once instead of ignoring it.
- The other llamafactory files are unchanged, except for the two removals listed above and for `train/tuner.py` and
  `data/loader.py`, whose imports now name `comt_sft`.
- `configs/comt_sft.yaml` has the keys of the paper run's SFT config that are still options, in the same order with the
  same values; the 7 host paths are empty and set by the launcher, and `deepspeed` points to `configs/ds_z2.json`
  (the same ZeRO-2 file).

## transformers 5 compatibility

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
