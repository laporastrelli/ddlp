#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3}"
CONFIG="/data2/users/lr4617/ddlp_minimal_equivariant/configs/twobody_stage2b_patch_control_bg_RGB_v1_recentred_correct_proposal_mask_centroid_warmup_nkpenc4_recentered_nms.json"

cd /data2/users/lr4617/ddlp_minimal_equivariant
"${PYTHON_BIN}" /data2/users/lr4617/ddlp_minimal_equivariant/train_ddlp.py -d "${CONFIG}"
