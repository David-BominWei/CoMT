# rl: the RL trainer

```
src/train/rl/
├── verl/          verl from zlab-princeton/vero 025ca3c, with the changes listed below
├── vero_reward/   Vero's rule-based task rewards (one change, below)
├── comt_rl/       our RL code: span guard, grounding reward and service, head losses, and the CoMT trainer methods
├── configs/       hydra configs: vero_teacher, comt_rl1, comt_rl2, comt_pure (+ vero_base, common, comt_base)
└── prompts/       Vero system prompt, judge prompt, no-think chat template
```

Install: `pip install -e src/train/rl` (packages `verl`, `vero_reward`, `comt_rl`), plus `pip install -e .` from the repo
root (`comt_model`, `depth_anything_v2`) and `pip install -e src/experts/sam3`.

## Upstream

- https://github.com/zlab-princeton/vero, commit `025ca3c800fc95224c86323c1f7fd33dceed3090` (2026-08-29). License: Apache-2.0 (`LICENSE`).
- Copied: `vero-rl/verl`, `vero-rl/vero_reward`, `setup.py`, `pyproject.toml`, and the three prompt files from `vero-rl/examples/prompts`.
- Not copied: `vero-eval/` (we evaluate with VLMEvalKit), `examples/` (model run scripts and configs; the GSPO recipe we use
  is `configs/vero_base.yaml`), `scripts/`, `assets/`, `docs/`.

## What differs from upstream

The CoMT-specific methods are no longer inside verl. They were moved, unchanged, into mixins that the verl classes inherit:

| verl class | mixin | methods |
|---|---|---|
| `verl.trainer.ppo.ray_trainer.RayPPOTrainer` | `comt_rl.trainer_mixin.CoMTTrainerMixin` | 13 `_comt_*` methods: OPD mask, token-level advantage, quality top-up, span / reward metrics, forced-token ids, ... |
| `verl.workers.actor.dp_actor.DataParallelPPOActor` | `comt_rl.actor_mixin.CoMTActorMixin` | `_comt_aux_init`, `_comt_norm_module`, `comt_save_heads` / `comt_load_heads`, `_comt_guard_spec` |
| `verl.workers.reward_manager.vero_vllm_judge.VeroVLLMJudgeRewardManager` | `comt_rl.judge_mixin.CoMTJudgeMixin` | `_apply_comt_grounding`, `_comt_post`, `_comt_wait_healthy` |

What stays in verl, by file (lines added / removed against upstream):

| file | +/- | kind | change |
|---|---|---|---|
| `trainer/ppo/ray_trainer.py` | +202 / -24 | recipe | DAPO-style dynamic sampling (`algorithm.filter_groups`), group-spread metrics, fp32 entropy sum, rollout dump fix |
| | | CoMT hook | one-line calls into the mixin; forced-token mask; two-phase reward (grounding only for the kept groups); `comt.guard_renorm` flag to the actor |
| `workers/actor/dp_actor.py` | +140 / -19 | CoMT hook | hidden-state capture for the heads, head-loss step, decode-and-verify quality pass, OPD token mask and coefficient schedule, guard-renormalised log probs |
| | | recipe | non-finite gradient counter and loss-scale logging, fp32 entropy loss |
| `workers/reward_manager/vero_vllm_judge.py` | +118 / -5 | recipe | `length_penalty_cfg` (R_task = 0.8c + 0.3f - ell_d(L)), `truncation_penalty`, overlong-buffer logging by index |
| | | CoMT hook | span tokens stripped before Vero scoring, span-after-`</think>` format rule, call into `_apply_comt_grounding` |
| `workers/fsdp_workers.py` | +16 / -1 | recipe + CoMT | the actor keeps its own tokenizer when the reference is a different model (OPD teacher); quality tensors shipped back; CoMT heads saved and restored with the actor checkpoint |
| `workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | +18 / -1 | fix | `cudagraph_mode` option, plain-list `cudagraph_capture_sizes`, per-rank rollout timing log |
| `workers/config/rollout.py`, `trainer/config/rollout/rollout.yaml` | +3 | fix | `cudagraph_mode` field |
| `trainer/ppo/reward.py` | +2 | CoMT hook | a strict grounding-service failure is re-raised, not retried |
| `utils/checkpoint/fsdp_checkpoint_manager.py` | +12 | fix | `max_ckpt_to_keep` also counts the checkpoints already on disk after a resume |
| `utils/tracking.py` | +7 / -3 | fix | `WANDB_MODE` from the environment (offline unless online and a key is set) |
| `models/transformers/monkey_patch.py`, `qwen2_vl.py`, `qwen3_5.py` | +38 / -6 | fix | transformers 5.20 compatibility |
| `models/transformers/qwen3_vl.py` | +22 | CoMT hook | guard-renormalised log probs inside the fused head (`comt.guard_renorm`) |

`vero_reward/math_verify_reward_type_boxed.py` (+28): grounding / clicking answers given as bare coordinates are converted to
the JSON schema before scoring. This changes Vero's reward on those rows. It was active in every run, the Vero-I teacher included.

All CoMT hooks are off unless their config key or environment variable is set. The Vero-I teacher was trained with this same
code and the `vero_teacher` config.

## Equivalence with the code that trained the paper models

- The moved methods are AST-identical to the originals, and the rest of each class is unchanged (checked by an AST
  comparison at the time of the move). Removed afterwards: a parameter-gradient debug probe in `dp_actor.py`
  (`COMT_PGRAD_PROBE`, off in every run) with its helper `_comt_total_grad_norm`, and the first span guard
  (`comt_rl/guard.py`, not imported).
- Renamed afterwards (names only; the originals carried internal version labels): `comt_rl/guard_v94.py`
  (`CoMTSpanGuardV94`) -> `comt_rl/span_guard.py` (`CoMTSpanGuard`); `comt_rl/grounding_v2.py` (`reward_v2`) ->
  `comt_rl/grounding_quality.py` (`quality_reward`), and `extract_v2` -> `extract_quality` in the grounding service; the
  reward option `v24` -> `count_aware` (config key, request field of the grounding service, the `*_v24` helpers and
  `PROMPT_V24`, which now end in `count_aware` / `COUNT_AWARE`); the default experiment names (`COMTV96_opd_tokadv_from_ck400` ->
  `comt_rl1`, `COMTV96_opd_decay_from_s100` -> `comt_rl2`, `VERO_I_gspoDS_kl_600` -> `vero_teacher`,
  `NOTOK96_opd_from_ck400` -> `pure_rl`); the data files written by `scripts/prepare_data.py`
  (`vero_subset_nojudge_v3mi_*` -> `vero_subset_nojudge_multi_image_*`, `vero_subset_nojudge_v2_*` ->
  `vero_subset_nojudge_*`); the locals `v2` / `v2ext` of `ground_server.py` -> `quality` / `quality_ext`. Dated and
  versioned tags were dropped from comments.
- Only these lines changed in the moved code and in `comt_rl/`: imports through the installed packages instead of
  `sys.path` inserts, and paths from environment variables instead of host paths
  (`COMT_TEACHERS_DIR`, `COMT_HEADS_DIR`, `OPENAI_API_KEY` / `COMT_ENV_FILE`). `load_heads` now comes from `comt_model.heads`.
- The configs resolve to the same 510 (teacher) / 537 (RL-1, RL-2) settings as the original launch scripts (renamed
  afterwards: the key `reward_kwargs.comt_grounding.v24` -> `count_aware`, the guard class in `logits_processors`, and
  the default experiment names, which name the output directories).
  The only differences are 5 paths: the prompt files and the checkpoint directory (`checkpoints/<exp>` instead of `checkpoints/verl/<exp>`).
