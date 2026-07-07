#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="/data2/users/lr4617"

PYTHON="${PYTHON:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE}/full_validation_rollout_mse}"
MPLCONFIGDIR="${MPLCONFIGDIR:-${OUTPUT_DIR}/.matplotlib}"
export MPLCONFIGDIR

EVALUATOR="${SCRIPT_DIR}/eval_full_rollout_mse.py"
PLOTTER="${SCRIPT_DIR}/plot_full_rollout_mse.py"

ORIGINAL_REPO="${WORKSPACE}/ddlp"
EQUIVARIANT_REPO="${WORKSPACE}/ddlp_minimal_equivariant"

ORIGINAL_RUN="${ORIGINAL_REPO}/outputs/040426_084653_twobody_ddlp_minimal_off_cnt_BIG"
SCRATCH_RUN="${EQUIVARIANT_REPO}/outputs/280626_235356_twobody_ddlp_stage6_v2_mode_b_mask_centroid_from_scratch"
CHECKPOINT_RUN="${EQUIVARIANT_REPO}/outputs/280626_235439_twobody_ddlp_stage6_v2_mode_b_mask_centroid_checkpoint"

ORIGINAL_CKPT="${ORIGINAL_RUN}/saves/twobody_ddlp_minimal_off_cnt_BIG_best_lpips.pth"
SCRATCH_CKPT="${SCRATCH_RUN}/saves/twobody_ddlp_stage6_v2_mode_b_mask_centroid_from_scratch_best_lpips.pth"
CHECKPOINT_CKPT="${CHECKPOINT_RUN}/saves/twobody_ddlp_stage6_v2_mode_b_mask_centroid_checkpoint_best_lpips.pth"

ORIGINAL_JSON="${OUTPUT_DIR}/original_ddlp_per_timestep_mse.json"
SCRATCH_JSON="${OUTPUT_DIR}/equivariant_from_scratch_per_timestep_mse.json"
CHECKPOINT_JSON="${OUTPUT_DIR}/equivariant_checkpoint_per_timestep_mse.json"

mkdir -p "${OUTPUT_DIR}" "${MPLCONFIGDIR}"

echo "Output directory: ${OUTPUT_DIR}"
echo "Device: ${DEVICE}"
echo "Batch size: ${BATCH_SIZE}"

"${PYTHON}" "${EVALUATOR}" \
  --repo-dir "${ORIGINAL_REPO}" \
  --run-dir "${ORIGINAL_RUN}" \
  --checkpoint "${ORIGINAL_CKPT}" \
  --output "${ORIGINAL_JSON}" \
  --label "Original DDLP" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}"

"${PYTHON}" "${EVALUATOR}" \
  --repo-dir "${EQUIVARIANT_REPO}" \
  --run-dir "${SCRATCH_RUN}" \
  --checkpoint "${SCRATCH_CKPT}" \
  --output "${SCRATCH_JSON}" \
  --label "Equivariant (from scratch)" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}"

"${PYTHON}" "${EVALUATOR}" \
  --repo-dir "${EQUIVARIANT_REPO}" \
  --run-dir "${CHECKPOINT_RUN}" \
  --checkpoint "${CHECKPOINT_CKPT}" \
  --output "${CHECKPOINT_JSON}" \
  --label "Equivariant (checkpoint)" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}"

"${PYTHON}" "${PLOTTER}" \
  --inputs "${ORIGINAL_JSON}" "${SCRATCH_JSON}" "${CHECKPOINT_JSON}" \
  --output-csv "${OUTPUT_DIR}/rollout_mse_comparison.csv" \
  --output-plot "${OUTPUT_DIR}/rollout_mse_comparison.png"

echo "Completed full-validation rollout MSE evaluation."
