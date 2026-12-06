# Sourced by the launchers before they change directory: turns the path variables that are set into absolute paths,
# so relative paths given from the caller's directory keep working.

_comt_abs() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/${1#./}" ;; esac; }

# always local paths (may not exist yet)
for _v in COMT_SFT_DATA COMT_DATA_DIR COMT_TEACHERS_DIR COMT_OUTPUT_DIR COMT_EVAL_DIR COMT_ENV_FILE TOKENIZED_PATH \
          TRAIN_FILES VAL_FILES IMAGE_ROOT COMT_ENV SFT_ENV RL_ENV; do
  [ -n "${!_v:-}" ] && printf -v "$_v" '%s' "$(_comt_abs "${!_v}")"
done
# models: a local directory, or a Hugging Face repo id that is left as it is
for _v in MODEL_PATH MODEL COMT_OPD_TEACHER COMT_HEADS_DIR; do
  [ -n "${!_v:-}" ] && [ -e "${!_v}" ] && printf -v "$_v" '%s' "$(_comt_abs "${!_v}")"
done
# an interpreter given as a path (not a bare command name)
case "${EVAL_PYTHON:-}" in */*) EVAL_PYTHON=$(_comt_abs "$EVAL_PYTHON") ;; esac
unset _v
