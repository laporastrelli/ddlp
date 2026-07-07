#!/usr/bin/env bash
set -euo pipefail

cd /data2/users/lr4617
python3 /data2/users/lr4617/ddlp_minimal_equivariant/train_ddlp.py \
  -d /data2/users/lr4617/ddlp_minimal_equivariant/configs/threebody_stage1b_patch_control_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual_t29.json
