#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"

RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g_stage2_balls_size1p5_vel1p5_dyn3/stage2_balls_size1p5_vel1p5_dyn3"
DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
OUTPUT_ROOT="${RUN_ROOT}/rollout_eval_stage2_pair_variable_difficulty_h100"
CELLS=(
  G_v4_warmstart
  G_v4_warmstart_scale_content_pair_bias_native_delta_prior
)
COHORTS=(
  easy_structured
  structured_parallel_staggered
  structured_crossing_collision_free
  generated_not_delayed_le10
  controlled_medium_speed3_tilted
  controlled_parallel_staggered_50_70
  controlled_crossing_50_70
  generated_delayed_11_20
)
DEVICES=(cuda:0 cuda:1)
JOBS=2
HORIZON=100
COND_STEPS=30
CHECKPOINT=best_lpips
OVERWRITE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: eval/run_stage2_pair_variable_difficulty_rollout_eval.sh [options]

Evaluate the two Stage-2-dataset priors on all eight generated
variable-difficulty cohorts and produce paired comparison plots.

Options:
  --devices DEVICE ...       Default: cuda:0 cuda:1
  --jobs N                   Concurrent checkpoint evaluations. Default: 2
  --run-root DIR
  --data-root DIR
  --output-root DIR
  --checkpoint NAME          Default: best_lpips
  --horizon N                Default: 100
  --cond-steps N             Default: 30
  --overwrite
  --dry-run
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --cond-steps) COND_STEPS="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 || "${JOBS}" -lt 1 ]]; then
  echo "error: --devices must be non-empty and --jobs must be >= 1" >&2
  exit 2
fi
if [[ "${HORIZON}" -ne 100 ]]; then
  echo "error: this structured comparison currently supports --horizon 100" >&2
  exit 2
fi

RUN_ROOT="$(realpath "${RUN_ROOT}")"
DATA_ROOT="$(realpath "${DATA_ROOT}")"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
mkdir -p "${OUTPUT_ROOT}/logs"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
export PYTHONNOUSERSITE=1
mkdir -p "${MPLCONFIGDIR}"
cd "${REPO_DIR}"

for cohort in "${COHORTS[@]}"; do
  cohort_output="${OUTPUT_ROOT}/generated_h${HORIZON}/${cohort}"
  cmd=(
    bash eval/run_stage2_balls_checkpoint_rollout_eval.sh
    --run-root "${RUN_ROOT}"
    --cells "${CELLS[@]}"
    --checkpoints "${CHECKPOINT}"
    --horizon "${HORIZON}"
    --cond-steps "${COND_STEPS}"
    --split test
    --dataset-root "${DATA_ROOT}/${cohort}"
    --dataset-manifest "${DATA_ROOT}/variable_difficulty_manifest.json"
    --expected-episodes 100
    --devices "${DEVICES[@]}"
    --jobs "${JOBS}"
    --n-active 3
    --slot-selection-mode nms
    --slot-nms-distance-px 8.0
    --radius-px 4.0
    --frame-expected-components 3
    --frame-background-mode conditioning_median
    --output-dir "${cohort_output}"
    --comparison-name "${cohort}_stage2_pair_${CHECKPOINT}_h${HORIZON}"
    --flat-output
  )
  if [[ "${OVERWRITE}" -eq 1 ]]; then cmd+=(--overwrite); fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then cmd+=(--dry-run); fi
  echo "[cohort] ${cohort}"
  printf '[command]'; printf ' %q' "${cmd[@]}"; printf '\n'
  "${cmd[@]}"
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  "${PYTHON_BIN}" eval/summarize_variable_difficulty_structured_augmentation.py \
    --eval-root "${OUTPUT_ROOT}" \
    --generated-data-root "${DATA_ROOT}" \
    --h100-subdir "generated_h${HORIZON}" \
    --horizons 100 \
    --cond-steps "${COND_STEPS}" \
    --cells "${CELLS[@]}" \
    --oob-filter-cells "${CELLS[@]}" \
    --common-output-dir "${OUTPUT_ROOT}/common_h${HORIZON}"
fi

echo "[done] Stage-2 pair variable-difficulty rollout evaluation"
