#!/usr/bin/env bash
set -euo pipefail

# -------- user config --------
REPO_DIR="/data2/users/lr4617/ddlp_minimal"
SCRIPT="${REPO_DIR}/eval/eval_bounding_boxes.py"
CHECKPOINT="/data2/users/lr4617/ddlp_minimal/outputs/280426_154701_threebody_ddlp_minimal_off_cnt_BIG_r3_t10_latent"
CHECKPOINT_NAME="best"
DEVICE="cuda:2"
BATCH_SIZE=20
LATENT_RECENTER_SOURCE="patch_alpha"
LATENT_RECENTER_NMS_SOURCE="nominal"
# ----------------------------

declare -A EVAL_SEQ_LEN_BY_MODE=(
  [train]=60
  [valid]=360
)

COMMON_ARGS=(
  --checkpoint "${CHECKPOINT}"
  --checkpoint_name "${CHECKPOINT_NAME}"
  --device "${DEVICE}"
  --batch_size "${BATCH_SIZE}"
  --max_batches all
  --extraction_method latent
  --latent_position_variant both
  --latent_recenter_source "${LATENT_RECENTER_SOURCE}"
  --latent_recenter_nms_source "${LATENT_RECENTER_NMS_SOURCE}"
  --visualize_trajectories 0
  --extract_coordinates 1
  --evaluate_latent_alignment 1
  --reorder_method smallest_consecutive_distance
)

for mode in train valid; do
  for use_h in 0 1; do
    python3 "${SCRIPT}" \
      "${COMMON_ARGS[@]}" \
      --mode "${mode}" \
      --eval_seq_len "${EVAL_SEQ_LEN_BY_MODE[$mode]}" \
      --use_hungarian_for_correlation "${use_h}"
  done
done
