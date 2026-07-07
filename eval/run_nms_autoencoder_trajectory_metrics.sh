#!/usr/bin/env bash
set -euo pipefail

PY=/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3
SCRIPT=/data2/users/lr4617/ddlp_minimal_equivariant/eval/eval_autoencoder_trajectory_metrics.py
LOG_DIR=/data2/users/lr4617/ddlp_minimal_equivariant/eval/logs_autoencoder_trajectory_metrics
mkdir -p "$LOG_DIR"
which="train"

run_eval() {
  local checkpoint="$1"
  local checkpoint_name="$2"
  local label="$3"
  local device="$4"
  local eval_seq_len="${5:-}"
  local metric_dir="${checkpoint}/trajectory_metrics/${checkpoint_name}/${which}/nominal"
  local extra_args=()

  if [[ -n "$eval_seq_len" ]]; then
    extra_args+=(--eval_seq_len "$eval_seq_len")
  fi

  if compgen -G "${metric_dir}/autoencoder_trajectory_metrics_*.json" > /dev/null; then
    echo "[skip] ${label}: $which trajectory metrics already exist"
    return 0
  fi

  echo "[run] ${label} on ${device}"
  "$PY" "$SCRIPT" \
    --checkpoint "$checkpoint" \
    --checkpoint_name "$checkpoint_name" \
    --mode "$which" --batch_size 20 --max_batches all --device "$device" \
    "${extra_args[@]}" \
    > "${LOG_DIR}/eval_traj_${label}.log" 2>&1
  echo "[done] ${label}"
}

# Post-recentering-correction runs with at least 15 logged epochs.
# Existing metric outputs are skipped so the script can be safely re-run.
run_eval \
  /data2/users/lr4617/outputs/020626_233515_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms \
  twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_best.pth \
  twobody_patch_nms_alpha \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/020626_233524_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance \
  twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance_best.pth \
  twobody_patch_topk_alpha \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/030626_105512_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask \
  twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask_best.pth \
  twobody_patch_nms_alpha_rgb \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/030626_105559_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance_mixed_mask \
  twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance_mixed_mask_best.pth \
  twobody_patch_topk_alpha_rgb \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/030626_173044_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual \
  twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_best.pth \
  twobody_patch_nms_rgb \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/030626_182227_twobody_ddlp_stage2a_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_full_image_heatmap \
  twobody_ddlp_stage2a_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_full_image_heatmap_best.pth \
  twobody_heatmap_direct \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/030626_182238_twobody_ddlp_stage2b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_mask_centroid \
  twobody_ddlp_stage2b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_best.pth \
  twobody_mask_direct \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/050626_181009_twobody_ddlp_stage2a_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_full_image_heatmap_warmup \
  twobody_ddlp_stage2a_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_full_image_heatmap_warmup_best.pth \
  twobody_heatmap_warmup \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/050626_181124_twobody_ddlp_stage2b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_warmup \
  twobody_ddlp_stage2b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_warmup_best.pth \
  twobody_mask_warmup \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/050626_212153_twobody_ddlp_stage2a_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_full_image_heatmap_soft_nms_entmax \
  twobody_ddlp_stage2a_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_full_image_heatmap_soft_nms_entmax_best.pth \
  twobody_heatmap_soft_nms_entmax \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/060626_093950_twobody_ddlp_stage2b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_soft_nms_entmax \
  twobody_ddlp_stage2b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_soft_nms_entmax_best.pth \
  twobody_mask_soft_nms_entmax \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/070626_010328_threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms \
  threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_best.pth \
  threebody_patch_nms_alpha_t10 \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/070626_010407_threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_t19 \
  threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_t19_best.pth \
  threebody_patch_nms_alpha_t19 \
  cuda:2 \
  342 &
run_eval \
  /data2/users/lr4617/outputs/070626_010537_threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual \
  threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_best.pth \
  threebody_patch_nms_rgb_t10 \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/070626_010611_threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask \
  threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask_best.pth \
  threebody_patch_nms_alpha_rgb_t10 \
  cuda:2 &
run_eval \
  /data2/users/lr4617/outputs/070626_010625_threebody_ddlp_stage2b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_warmup \
  threebody_ddlp_stage2b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_mask_centroid_warmup_best.pth \
  threebody_mask_warmup_t10 \
  cuda:3 &
wait

run_eval \
  /data2/users/lr4617/outputs/070626_010837_threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_t19 \
  threebody_ddlp_stage1b_patch_control_threebody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_t19_best.pth \
  threebody_patch_nms_rgb_t19 \
  cuda:2 \
  342
