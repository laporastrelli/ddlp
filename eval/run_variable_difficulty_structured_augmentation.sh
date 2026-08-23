#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
OUTPUT_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls/rollout_eval_variable_difficulty"
DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
DEVICES=(cuda:0)
JOBS=1
OVERWRITE=0
SKIP_PERCEPTUAL=0
DRY_RUN=0
H100_ONLY=0

COHORTS=(
  structured_parallel_staggered
  structured_crossing_collision_free
  controlled_parallel_staggered_50_70
  controlled_crossing_50_70
)
EXISTING_COHORTS=(
  easy_structured
  generated_not_delayed_le10
  generated_delayed_11_20
  controlled_medium_speed3_tilted
)

usage() {
  cat <<'EOF'
Usage: eval/run_variable_difficulty_structured_augmentation.sh [options]

Runs A, B, G, and G absolute position on the four structured augmentation
cohorts at horizons 100 and 960, then produces combined eight-cohort plots.

Options:
  --devices DEVICE [DEVICE ...]  Devices used round-robin.
  --jobs N                       Maximum concurrent evaluations.
  --output-root DIR              Variable-difficulty evaluation root.
  --data-root DIR                Generated variable-difficulty dataset root.
  --skip-perceptual              Skip SSIM and LPIPS.
  --h100-only                    Evaluate only the first 100 frames of the four
                                 new cohorts and write only H100 summaries.
  --overwrite                    Recompute completed outputs.
  --dry-run                      Print evaluation commands without running.
  -h, --help                     Show this help.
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
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --skip-perceptual) SKIP_PERCEPTUAL=1; shift ;;
    --h100-only) H100_ONLY=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 || "${JOBS}" -lt 1 ]]; then
  echo "error: --devices must be non-empty and --jobs must be >= 1" >&2
  exit 2
fi

cd "${REPO_DIR}"
mkdir -p "${OUTPUT_ROOT}"

COMMON_ARGS=(
  --cohorts "${COHORTS[@]}"
  --cells A B G_v4_warmstart G_v4_warmstart_position_only_native_delta_prior
  --generated-only
  --generated-data-root "${DATA_ROOT}"
  --output-root "${OUTPUT_ROOT}"
  --devices "${DEVICES[@]}"
  --jobs "${JOBS}"
  --no-summary
)
if [[ "${OVERWRITE}" -eq 1 ]]; then COMMON_ARGS+=(--overwrite); fi
if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then COMMON_ARGS+=(--skip-perceptual); fi
if [[ "${DRY_RUN}" -eq 1 ]]; then COMMON_ARGS+=(--dry-run); fi

bash eval/run_variable_difficulty_rollout_eval.sh \
  "${COMMON_ARGS[@]}" \
  --generated-horizon 100

if [[ "${H100_ONLY}" -eq 0 ]]; then
  bash eval/run_variable_difficulty_rollout_eval.sh \
    "${COMMON_ARGS[@]}" \
    --generated-horizon 960

  # Refresh the four legacy H960 G folders with the current Stage-1 checkpoint.
  G_REFRESH_ARGS=(
    --cohorts "${EXISTING_COHORTS[@]}"
    --cells G_v4_warmstart
    --generated-only
    --generated-data-root "${DATA_ROOT}"
    --output-root "${OUTPUT_ROOT}"
    --devices "${DEVICES[@]}"
    --jobs "${JOBS}"
    --generated-horizon 960
    --overwrite
    --no-summary
  )
  if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then G_REFRESH_ARGS+=(--skip-perceptual); fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then G_REFRESH_ARGS+=(--dry-run); fi
  bash eval/run_variable_difficulty_rollout_eval.sh "${G_REFRESH_ARGS[@]}"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  SUMMARY_ARGS=(
    --eval-root "${OUTPUT_ROOT}" \
    --generated-data-root "${DATA_ROOT}"
  )
  if [[ "${H100_ONLY}" -eq 1 ]]; then SUMMARY_ARGS+=(--horizons 100); fi
  "${PYTHON_BIN}" eval/summarize_variable_difficulty_structured_augmentation.py \
    "${SUMMARY_ARGS[@]}"
fi

echo "[done] structured variable-difficulty augmentation"
