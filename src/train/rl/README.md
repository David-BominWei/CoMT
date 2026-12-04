# rl

RL trainer for CoMT and for the Vero-I teacher: a verl fork (from zlab-princeton/vero) plus our `comt_rl` package.

- Launchers: `scripts/train_teacher.sh` (Vero-I teacher), `scripts/train_comt_stage2_rl.sh` (`PHASE=rl1` / `rl2`),
  `scripts/train_pure_stage2_rl.sh` (the no-token ablation, config `comt_pure`).
- Stage handoff: `scripts/export_checkpoint.sh` (`comt_rl.export_checkpoint`) turns a finished stage into the next
  stage's `MODEL_PATH` (servable HF policy) and `COMT_HEADS_DIR` (heads directory, `comt_model.heads.heads_dir`).
- Configs: `configs/`.
- What is vendored and what we changed: `VENDORED.md`.

## Stage order and handoff

```
SFT checkpoint-400  --export --sft-checkpoint-->  policy + heads  --PHASE=rl1 (100 steps)-->  <out>/checkpoints/COMTV96_opd_tokadv_from_ck400/global_step_100
                                                                   --export --rl-step --template <rl1 policy>-->  policy + heads  --PHASE=rl2 (50 steps)-->  best (cumulative step 150)
Qwen3-VL-4B-Instruct  --train_teacher.sh (step 250)-->  COMT_OPD_TEACHER for both RL phases
```

verl checkpoints keep the HF policy under `global_step_N/actor/huggingface` (`checkpoint.save_contents` includes
`hf_model`). The heads, their optimizer state and the update count are saved next to it as
`global_step_N/actor/comt_heads.pt`, so resuming restores policy and heads of the same step, and the export tool
checks that the heads file belongs to step N. verl writes only its own files into `actor/huggingface`, so the
processor files are taken from `--template` (the previous stage's policy).

## Sampling under the span guard

The span guard (`comt_rl.guard_v94`) constrains rollout sampling: span interiors are forced, a SAM span closes only on
`<|sam_end|>` or `<|sam_empty|>`, and some tokens are banned outside spans (new spans past the cap, `<point>` past its
budget, EOS right after a span closes). With `comt.guard_renorm` (on in `configs/comt_base.yaml`) the actor replays the
guard on each sampled response (`comt_rl.guard_rules`) and scores every token under the same constraints, so the old
and new log probabilities, the GSPO ratio and the logged entropy refer to the distribution the rollout actually
sampled from. Forced tokens get log probability 0 and stay out of the loss (`comt.mask_forced_tokens`). The optional
multi-image nudge (`COMT_MI_NUDGE_P > 0`) adds a random logit bias that cannot be replayed, so it is refused while
`comt.guard_renorm` is on.

## On-policy distillation

The OPD term reuses verl's KL loss with the text-only RL teacher as the reference model. On the student's own rollouts,
the teacher scores the sampled tokens, and the loss is the sampled-token KL surrogate `low_var_kl`
(`r - log r - 1` with `r = p_teacher / p_student`, clipped for numerical stability). It applies to stem and chart
prompts, starts after the sentence with the last global block, and skips sentences that contain visual tokens
(`comt.opd` in `configs/comt_base.yaml`). Its coefficient is 0.1 in RL-1 and decays linearly to 0.005 over RL-2.
