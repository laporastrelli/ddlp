#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
EVAL_ROOT="${RUN_ROOT}/rollout_eval_variable_difficulty"
SAMPLES_DIR="${EVAL_ROOT}/common_h100_augmented/rolled_out_samples"
DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
DEVICE="cuda:1"
K=10
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --k) K="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--device cuda:1] [--k 10] [--overwrite]"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}" "${SAMPLES_DIR}/raw_rollouts"
cd "${REPO_DIR}"

"${PYTHON_BIN}" eval/select_synchronized_parallel_rollout_samples.py \
  --eval-root "${EVAL_ROOT}" \
  --output-dir "${SAMPLES_DIR}" \
  --k "${K}" \
  --window 10 50

COHORTS=(easy_structured controlled_medium_speed3_tilted)
CELLS=(A B G_v4_warmstart G_v4_warmstart_position_only_native_delta_prior)

for cohort in "${COHORTS[@]}"; do
  ids_file="${SAMPLES_DIR}/${cohort}_episode_ids.json"
  for cell in "${CELLS[@]}"; do
    output_dir="${SAMPLES_DIR}/raw_rollouts/${cohort}"
    arrays="${output_dir}/${cell}/rollout_arrays.npz"
    if [[ "${OVERWRITE}" -eq 0 && -f "${arrays}" ]]; then
      echo "[skip] ${cohort}/${cell}"
      continue
    fi
    slot_mode=nms
    checkpoint=best_lpips
    expected_epoch=0
    case "${cell}" in
      A) expected_epoch=27 ;;
      B) expected_epoch=48 ;;
      G_v4_warmstart)
        slot_mode=direct
        checkpoint="${RUN_ROOT}/G_v4_warmstart/seed_0/stage1/saves/stage1_native_best_lpips.pth"
        expected_epoch=73
        ;;
      G_v4_warmstart_position_only_native_delta_prior)
        slot_mode=direct
        checkpoint="${RUN_ROOT}/G_v4_warmstart_position_only_native_delta_prior/seed_0/stage1/saves/stage1_native_best_lpips.pth"
        expected_epoch=65
        ;;
    esac
    echo "[eval] ${cohort}/${cell}"
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py \
      --repo-dir "${REPO_DIR}" \
      --run-root "${RUN_ROOT}" \
      --cells "${cell}" \
      --stage stage1 \
      --checkpoint "${checkpoint}" \
      --expected-loaded-checkpoint-epoch "${expected_epoch}" \
      --checkpoint-reference-epoch "${expected_epoch}" \
      --checkpoint-provenance "paired synchronized-parallel qualitative rollout" \
      --dataset-root "${DATA_ROOT}/${cohort}" \
      --dataset-manifest "${DATA_ROOT}/variable_difficulty_manifest.json" \
      --split test \
      --horizon 100 \
      --expected-episodes 100 \
      --episode-ids-file "${ids_file}" \
      --cond-steps 10 \
      --batch-size 1 \
      --n-active 3 \
      --slot-selection-mode "${slot_mode}" \
      --slot-nms-distance-px 8.0 \
      --radius-px 8.0 \
      --device "${DEVICE}" \
      --output-dir "${output_dir}" \
      --skip-perceptual \
      --skip-root-summary
  done
done

"${PYTHON_BIN}" eval/render_synchronized_parallel_rollout_gifs.py \
  --samples-dir "${SAMPLES_DIR}" \
  --raw-root "${SAMPLES_DIR}/raw_rollouts" \
  --fps 10 \
  --scale 2 \
  --cond-steps 10

echo "[done] ${SAMPLES_DIR}"
