# Training

CoMT is trained from Qwen3-VL-4B-Instruct in two stages. A text-only RL model trained from the same base serves as the
teacher for on-policy distillation (OPD) in stage 2.

```
Qwen3-VL-4B-Instruct ──[SFT warm-up, 400 steps]──► checkpoint-400 ──[RL-1, 100 steps]──► step 100 ──[RL-2, 50 steps]──► CoMT
Qwen3-VL-4B-Instruct ──[text-only RL, 250 steps]──► OPD teacher for RL-1 and RL-2
```

| stage | launcher | config | time on 4 x RTX A6000 |
|---|---|---|---|
| SFT warm-up | `scripts/train_comt_stage1_warmup.sh` | `src/train/sft/configs/comt_v96.yaml` | about 4 h |
| text-only RL teacher | `scripts/train_teacher.sh` | `src/train/rl/configs/vero_teacher.yaml` | about 3 days |
| RL-1 | `scripts/train_comt_stage2_rl.sh` (`PHASE=rl1`) | `src/train/rl/configs/comt_rl1.yaml` | about 1 day |
| RL-2 | `scripts/train_comt_stage2_rl.sh` (`PHASE=rl2`) | `src/train/rl/configs/comt_rl2.yaml` | about 12 h |

The steps below run with the environment of [Install](Install.md) active (`source envs/comt/bin/activate`) and use its
directories: `weights/` as `COMT_TEACHERS_DIR`, `data/sft` as `COMT_SFT_DATA` and `data/rl` as `COMT_DATA_DIR`.

## The whole pipeline in one command

`scripts/train_comt_full.sh` runs every stage in order with the checkpoint exports between them. A finished stage is skipped when the script is run again. The RL stages resume from their latest
checkpoint. `DRY_RUN=1` prints the commands without running them.

```bash
COMT_ENV=envs/comt GPUS=0,1,2,3 \
MODEL_PATH=weights/Qwen3-VL-4B-Instruct COMT_TEACHERS_DIR=weights \
COMT_SFT_DATA=data/sft COMT_DATA_DIR=data/rl COMT_OUTPUT_DIR=out COMT_ENV_FILE=.env \
  bash scripts/train_comt_full.sh
```

The final model is written to `out/final/policy` with its heads in `out/final/heads`. Set `COMT_OPD_TEACHER` to an
existing teacher directory to skip the teacher stage.

## Stage by stage

### 1. SFT warm-up

Full-parameter SFT with the vision tower frozen. One epoch is 400 steps at an effective batch size of 32, so the GPU
count must divide 32. A checkpoint is saved every 50 steps.
To reproduce the paper's SFT run bit for bit, see [Install](Install.md#exact-reproduction-of-the-papers-sft-run).

```bash
GPUS=0,1,2,3 COMT_SFT_DATA=data/sft COMT_TEACHERS_DIR=weights COMT_OUTPUT_DIR=out/sft \
  bash scripts/train_comt_stage1_warmup.sh
```

### 2. Text-only RL teacher

GSPO with dynamic sampling and a small KL penalty (0.001) from Qwen3-VL-4B-Instruct on the v2 data (the original Vero subset). The config
runs 600 steps at a constant learning rate. Step 250 is the teacher, so the run can stop there.

```bash
GPUS=0,1,2,3 MODEL_PATH=weights/Qwen3-VL-4B-Instruct COMT_DATA_DIR=data/rl COMT_OUTPUT_DIR=out/teacher \
  bash scripts/train_teacher.sh trainer.total_training_steps=250
bash scripts/export_checkpoint.sh --rl-step out/teacher/checkpoints/VERO_I_gspoDS_kl_600/global_step_250 \
  --template weights/Qwen3-VL-4B-Instruct --out out/teacher_out
```

### 3. RL-1 and RL-2

`scripts/export_checkpoint.sh` turns a finished stage into the inputs of the next one: a servable policy directory
(`MODEL_PATH`) and a heads directory (`COMT_HEADS_DIR`).

```bash
# SFT checkpoint-400 -> RL-1 (100 steps)
bash scripts/export_checkpoint.sh --sft-checkpoint out/sft/checkpoints/comt_v96full_tokinit_seed7/checkpoint-400 --out out/rl1_in
PHASE=rl1 GPUS=0,1,2,3 MODEL_PATH=out/rl1_in/policy COMT_HEADS_DIR=out/rl1_in/heads \
  COMT_OPD_TEACHER=out/teacher_out/policy COMT_TEACHERS_DIR=weights COMT_DATA_DIR=data/rl \
  COMT_OUTPUT_DIR=out/rl COMT_ENV_FILE=.env bash scripts/train_comt_stage2_rl.sh

# RL-1 step 100 -> RL-2 (50 steps)
bash scripts/export_checkpoint.sh --rl-step out/rl/checkpoints/COMTV96_opd_tokadv_from_ck400/global_step_100 \
  --template out/rl1_in/policy --out out/rl2_in
PHASE=rl2 GPUS=0,1,2,3 MODEL_PATH=out/rl2_in/policy COMT_HEADS_DIR=out/rl2_in/heads \
  COMT_OPD_TEACHER=out/teacher_out/policy COMT_TEACHERS_DIR=weights COMT_DATA_DIR=data/rl \
  COMT_OUTPUT_DIR=out/rl COMT_ENV_FILE=.env bash scripts/train_comt_stage2_rl.sh

# RL-2 step 50 (cumulative step 150) -> the final model
bash scripts/export_checkpoint.sh --rl-step out/rl/checkpoints/COMTV96_opd_decay_from_s100/global_step_50 \
  --template out/rl2_in/policy --out out/final
```

RL-1 holds the OPD coefficient at 0.1. RL-2 decays it linearly to 0.005 over its 50 steps. Both stages start a
grounding service on the first GPU (SAM 3, DINOv2 and Depth Anything V2 targets, plus gpt-4o-mini phrase extraction).
It keeps running after a stage ends and is reused by the next stage on the same port.

## Ablation without visual tokens

The paper's control trains the same recipe without any visual token. The SFT data is stripped of every visual token
by `scripts/strip_visual_tokens.py` (done on first use). Every head, bottleneck and grounding loss is off. The RL part
is one 150-step run with the same OPD schedule. It has no span guard, grounding reward, heads or token-level advantage
(`src/train/rl/configs/comt_pure.yaml`).

```bash
GPUS=0,1,2,3 COMT_SFT_DATA=data/sft COMT_TEACHERS_DIR=weights COMT_OUTPUT_DIR=out/pure \
  bash scripts/train_pure_stage1_warmup.sh
GPUS=0,1,2,3 MODEL_PATH=out/pure/checkpoints/comt_v96full_notok_seed7/checkpoint-400 \
  COMT_OPD_TEACHER=out/teacher_out/policy COMT_DATA_DIR=data/rl COMT_OUTPUT_DIR=out/pure_rl \
  bash scripts/train_pure_stage2_rl.sh
```

Evaluate it with `scripts/eval.sh`, which serves a model without the span guard ([Evaluation](Eval.md)).

## More detail

- SFT trainer, data layout and caches: [src/train/sft/README.md](../src/train/sft/README.md)
- RL trainer and the stage handoff: [src/train/rl/README.md](../src/train/rl/README.md)
- The added tokens and the grounding heads: [src/model/README.md](../src/model/README.md)
- Vendored code and our changes: the `VENDORED.md` file of each component

Next: [evaluate](Eval.md).
