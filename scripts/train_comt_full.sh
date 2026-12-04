#!/bin/bash
# The whole CoMT pipeline on one node: SFT warm-up -> export -> RL-1 -> export -> RL-2, with the Vero-I teacher trained
# first unless COMT_OPD_TEACHER points at one. Each stage is skipped when its output already exists, so the script can be
# re-run after an interruption (the RL stages themselves resume from their latest checkpoint).
#
#   COMT_ENV=<venv of scripts/setup_env.sh comt> GPUS=0,1,2,3 \
#   MODEL_PATH=<Qwen3-VL-4B-Instruct> COMT_TEACHERS_DIR=<expert weights> \
#   COMT_SFT_DATA=<prepare_data.py sft + build_sft_caches.py> COMT_DATA_DIR=<prepare_data.py rl> \
#   COMT_OUTPUT_DIR=<out> COMT_ENV_FILE=<.env with OPENAI_API_KEY> [COMT_OPD_TEACHER=<Vero-I step-250 HF dir>] \
#     bash scripts/train_comt_full.sh
#
# With the paper's separate environments instead: SFT_ENV=<setup_env.sh sft venv> RL_ENV=<setup_env.sh rl venv>.
# Outputs under COMT_OUTPUT_DIR: sft/checkpoints/<RUN_NAME>/checkpoint-400, teacher/checkpoints/VERO_I_gspoDS_kl_600/global_step_250,
# rl1_in/{policy,heads}, rl/checkpoints/COMTV96_opd_tokadv_from_ck400/global_step_100, rl2_in/{policy,heads},
# rl/checkpoints/COMTV96_opd_decay_from_s100/global_step_50 (= the best checkpoint, cumulative step 150), final/{policy,heads}.
# DRY_RUN=1 prints the stage commands without running them. Wall clock on 4 x RTX A6000: SFT ~4 h, teacher ~3 days
# (250 steps), RL-1 ~1 day, RL-2 ~12 h.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/_paths.sh"   # relative paths -> absolute, before any cd
SFT_ENV=${SFT_ENV:-${COMT_ENV:-}}; RL_ENV=${RL_ENV:-${COMT_ENV:-}}
: "${SFT_ENV:?set COMT_ENV to the venv of scripts/setup_env.sh comt, or SFT_ENV and RL_ENV to the two venvs of the paper}" "${RL_ENV:?set COMT_ENV or RL_ENV}"
: "${GPUS:?}" "${MODEL_PATH:?}" "${COMT_TEACHERS_DIR:?}" "${COMT_SFT_DATA:?}" "${COMT_DATA_DIR:?}" "${COMT_OUTPUT_DIR:?}"
[ -n "${COMT_ENV_FILE:-}" ] || [ -n "${OPENAI_API_KEY:-}" ] || { echo "set COMT_ENV_FILE or OPENAI_API_KEY (grounding service)" >&2; exit 1; }
export GPUS COMT_TEACHERS_DIR COMT_DATA_DIR
RUN_NAME=${RUN_NAME:-comt_v96full_tokinit_seed7}
O=$COMT_OUTPUT_DIR
SFT_CKPT=$O/sft/checkpoints/$RUN_NAME/checkpoint-400
TEACHER_STEP=$O/teacher/checkpoints/VERO_I_gspoDS_kl_600/global_step_250
RL1_STEP=$O/rl/checkpoints/COMTV96_opd_tokadv_from_ck400/global_step_100
RL2_STEP=$O/rl/checkpoints/COMTV96_opd_decay_from_s100/global_step_50

run() {  # run <env dir> <description> <command...>: prints, then runs with the venv first on PATH
  local env=$1 what=$2; shift 2
  echo "== $what"; echo "   $*"
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  PATH=$env/bin:$PATH "$@"
}

# 1. SFT warm-up
if [ -d "$SFT_CKPT" ]; then echo "== SFT warm-up: $SFT_CKPT exists, skipping"; else
  run "$SFT_ENV" "stage 1: SFT warm-up, 400 steps" env MODEL_PATH="$MODEL_PATH" COMT_SFT_DATA="$COMT_SFT_DATA" COMT_OUTPUT_DIR="$O/sft" RUN_NAME="$RUN_NAME" \
    bash "$ROOT/scripts/train_comt_stage1_warmup.sh"
fi

# 2. Vero-I teacher (RL environment), unless given
if [ -n "${COMT_OPD_TEACHER:-}" ]; then echo "== teacher: using $COMT_OPD_TEACHER"; else
  if [ -d "$TEACHER_STEP" ]; then echo "== teacher: $TEACHER_STEP exists, skipping"; else
    run "$RL_ENV" "stage 2: Vero-I teacher, 250 steps" env MODEL_PATH="$MODEL_PATH" COMT_OUTPUT_DIR="$O/teacher" \
      bash "$ROOT/scripts/train_teacher.sh" trainer.total_training_steps=250
  fi
  [ -d "$O/teacher_out/policy" ] || run "$RL_ENV" "export the teacher step 250" \
    bash "$ROOT/scripts/export_checkpoint.sh" --rl-step "$TEACHER_STEP" --template "$MODEL_PATH" --out "$O/teacher_out"
  COMT_OPD_TEACHER=$O/teacher_out/policy
fi
export COMT_OPD_TEACHER

# 3. SFT checkpoint -> RL-1 inputs -> RL-1 (100 steps)
[ -d "$O/rl1_in/policy" ] || run "$RL_ENV" "export checkpoint-400" bash "$ROOT/scripts/export_checkpoint.sh" --sft-checkpoint "$SFT_CKPT" --out "$O/rl1_in"
if [ -d "$RL1_STEP" ]; then echo "== RL-1: $RL1_STEP exists, skipping"; else
  run "$RL_ENV" "stage 3: RL-1, 100 steps" env PHASE=rl1 MODEL_PATH="$O/rl1_in/policy" COMT_HEADS_DIR="$O/rl1_in/heads" COMT_OUTPUT_DIR="$O/rl" \
    bash "$ROOT/scripts/train_comt_stage2_rl.sh"
fi

# 4. RL-1 step 100 -> RL-2 inputs -> RL-2 (50 steps)
[ -d "$O/rl2_in/policy" ] || run "$RL_ENV" "export RL-1 step 100" \
  bash "$ROOT/scripts/export_checkpoint.sh" --rl-step "$RL1_STEP" --template "$O/rl1_in/policy" --out "$O/rl2_in"
if [ -d "$RL2_STEP" ]; then echo "== RL-2: $RL2_STEP exists, skipping"; else
  run "$RL_ENV" "stage 4: RL-2, 50 steps" env PHASE=rl2 MODEL_PATH="$O/rl2_in/policy" COMT_HEADS_DIR="$O/rl2_in/heads" COMT_OUTPUT_DIR="$O/rl" \
    bash "$ROOT/scripts/train_comt_stage2_rl.sh"
fi
[ -d "$O/final/policy" ] || run "$RL_ENV" "export the final checkpoint (cumulative step 150)" \
  bash "$ROOT/scripts/export_checkpoint.sh" --rl-step "$RL2_STEP" --template "$O/rl2_in/policy" --out "$O/final"
# the RL stages leave their grounding service running (RL-2 reuses RL-1's); stop it so the GPUs are free for evaluation
for pidf in "$O"/rl/logs/ground_server_*.pid; do
  [ -f "$pidf" ] || continue
  [ "${DRY_RUN:-0}" = 1 ] || { kill "$(cat "$pidf")" 2>/dev/null || true; rm -f "$pidf"; }
done
[ "${DRY_RUN:-0}" = 1 ] || pkill -f "[c]omt_rl.ground_server --port ${COMT_GROUND_PORT:-52099} " 2>/dev/null || true
echo "done: MODEL_PATH=$O/final/policy COMT_HEADS_DIR=$O/final/heads (evaluate with scripts/eval_comt.sh)"
