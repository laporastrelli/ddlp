#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <checkpoint_dir> [checkpoint_name=best] [mode=valid] [device=cuda:0]" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3}"
CHECKPOINT_DIR="$1"
CHECKPOINT_NAME="${2:-best}"
MODE="${3:-valid}"
DEVICE="${4:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-20}"
EVAL_SEQ_LEN="${EVAL_SEQ_LEN:-360}"

cd /data2/users/lr4617/ddlp_minimal_equivariant
"${PYTHON_BIN}" /data2/users/lr4617/ddlp_minimal_equivariant/eval/eval_autoencoder_trajectory_metrics_with_full_ddlp.py \
  --checkpoint "${CHECKPOINT_DIR}" \
  --checkpoint_name "${CHECKPOINT_NAME}" \
  --eval_backend equivariant \
  --mode "${MODE}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_seq_len "${EVAL_SEQ_LEN}" \
  --device "${DEVICE}" \
  --latent_position_variant recentered \
  --latent_recenter_source patch_alpha \
  --latent_recenter_nms_source nominal
