#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
CONFIG="${REPO_DIR}/configs/experiments/matrix_a_g/balls/B/seed_0.json"
STAGE1_CHECKPOINT="${RUN_ROOT}/B/seed_0/stage1/saves/stage1_native_best_lpips.pth"
OUTPUT="${RUN_ROOT}/B/seed_0/stage2_latent_position_only_gentle_from_best_lpips"

DEVICE="${DEVICE:-cuda:3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-30}"
LR="${LR:-5e-5}"
ROLLOUT_HORIZONS="${ROLLOUT_HORIZONS:-5,8,12,16,20,30,40}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-250}"
MAX_VALIDATION_BATCHES="${MAX_VALIDATION_BATCHES:-20}"
LATENT_ACTIVE_WEIGHT="${LATENT_ACTIVE_WEIGHT:-0.0}"
LATENT_ALL_WEIGHT="${LATENT_ALL_WEIGHT:-1.0}"
SLOT_NMS_DISTANCE_PX="${SLOT_NMS_DISTANCE_PX:-8.0}"

usage() {
  cat <<'EOF'
Usage:
  experiments/run_b_stage2_latent_position_only_gentle.sh

Runs a gentler B-only Stage-2 diagnostic:
  - source checkpoint: B best_lpips
  - loss: latent_position
  - trainable modules: position_dyn_module only
  - lower LR and smoother horizon curriculum

Environment overrides:
  DEVICE=cuda:3
  BATCH_SIZE=4
  NUM_EPOCHS=30
  LR=5e-5
  ROLLOUT_HORIZONS=5,8,12,16,20,30,40
  LATENT_ACTIVE_WEIGHT=0.0
  LATENT_ALL_WEIGHT=1.0
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

cd "${REPO_DIR}"
mkdir -p "${OUTPUT}"
log="${OUTPUT}/stage2_runner_$(date +%Y%m%d_%H%M%S).log"

echo "[stage2:B:latent_position_only_gentle] device=${DEVICE} output=${OUTPUT}"
echo "[log] ${log}"
"${PYTHON_BIN}" train_prior_rollout.py \
  -d "${CONFIG}" \
  --stage1-checkpoint "${STAGE1_CHECKPOINT}" \
  --output-dir "${OUTPUT}" \
  --loss-mode latent_position \
  --train-modules position_only \
  --num-epochs "${NUM_EPOCHS}" \
  --rollout-horizons "${ROLLOUT_HORIZONS}" \
  --device "${DEVICE}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --lr "${LR}" \
  --max-train-batches "${MAX_TRAIN_BATCHES}" \
  --max-validation-batches "${MAX_VALIDATION_BATCHES}" \
  --latent-active-weight "${LATENT_ACTIVE_WEIGHT}" \
  --latent-all-weight "${LATENT_ALL_WEIGHT}" \
  --slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}" \
  >"${log}" 2>&1
