#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3}
SCRIPT=${SCRIPT:-/data2/users/lr4617/ddlp_minimal_equivariant/eval/visualize_identity_switch_crops.py}
DEVICE=${DEVICE:-cuda:2}
SAVE_PANELS=${SAVE_PANELS:-true}
BATCH_SIZE=${BATCH_SIZE:-8}
MODE=${MODE:-valid}
PARALLEL=${PARALLEL:-0}

LOG_DIR=${LOG_DIR:-/data2/users/lr4617/ddlp_minimal_equivariant/eval/logs_identity_switch_crops}
mkdir -p "$LOG_DIR"

run_one() {
  local tag="$1"
  local metrics_json="$2"
  local log_path="$LOG_DIR/identity_switch_crops_${tag}_${MODE}.log"

  "$PY" "$SCRIPT" \
    --metrics_json "$metrics_json" \
    --mode "$MODE" \
    --device "$DEVICE" \
    --save_panels "$SAVE_PANELS" \
    --batch_size "$BATCH_SIZE" \
    > "$log_path" 2>&1
}

METRICS_ALPHA=/data2/users/lr4617/outputs/020626_233515_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms/trajectory_metrics/twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_best.pth/valid/nominal/autoencoder_trajectory_metrics_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_best.pth_valid_nominal.json
METRICS_ALPHA_RGB=/data2/users/lr4617/outputs/030626_105512_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask/trajectory_metrics/twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask_best.pth/valid/nominal/autoencoder_trajectory_metrics_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask_best.pth_valid_nominal.json
METRICS_RGB=/data2/users/lr4617/outputs/030626_173044_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual/trajectory_metrics/twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_best.pth/valid/nominal/autoencoder_trajectory_metrics_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_best.pth_valid_nominal.json

if [[ "$PARALLEL" == "1" ]]; then
  run_one nms_alpha "$METRICS_ALPHA" &
  run_one nms_alpha_rgb "$METRICS_ALPHA_RGB" &
  run_one nms_rgb "$METRICS_RGB" &
  wait
else
  run_one nms_alpha "$METRICS_ALPHA"
  run_one nms_alpha_rgb "$METRICS_ALPHA_RGB"
  run_one nms_rgb "$METRICS_RGB"
fi
