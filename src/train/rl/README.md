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
`hf_model`) and the actor writes the head weights to `<out>/checkpoints/<EXP>/comt_heads/heads_update<N>.pt`
(`COMT_AUX_SAVE_DIR`); the export tool pairs the two. verl writes only its own files into `actor/huggingface`, so the
processor files are taken from `--template` (the previous stage's policy).

## On-policy distillation

The OPD term reuses verl's KL loss with the text-only RL teacher as the reference model. On the student's own rollouts,
the teacher scores the sampled tokens, and the loss is the sampled-token KL surrogate `low_var_kl`
(`r - log r - 1` with `r = p_teacher / p_student`, clipped for numerical stability). It applies to stem and chart
prompts, starts after the sentence with the last global block, and skips sentences that contain visual tokens
(`comt.opd` in `configs/comt_base.yaml`). Its coefficient is 0.1 in RL-1 and decays linearly to 0.005 over RL-2.
