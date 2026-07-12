#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
CONFIG="${REPO_DIR}/configs/experiments/matrix_a_g/balls/B/seed_0.json"
STAGE1_CHECKPOINT="${RUN_ROOT}/B/seed_0/stage1/saves/stage1_native_best_lpips.pth"

FRAME_DEVICE="${FRAME_DEVICE:-cuda:2}"
LATENT_DEVICE="${LATENT_DEVICE:-cuda:3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
ROLLOUT_HORIZONS="${ROLLOUT_HORIZONS:-5,10,20,40}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-250}"
MAX_VALIDATION_BATCHES="${MAX_VALIDATION_BATCHES:-20}"

usage() {
  cat <<'EOF'
Usage:
  experiments/resume_b_stage2_oom_best_lpips.sh

Resumes the previously interrupted B stage-2 jobs from
stage2_rollout_last.pth:
  - B frame from best_lpips
  - B latent_position from best_lpips

Environment overrides:
  FRAME_DEVICE=cuda:2
  LATENT_DEVICE=cuda:3
  BATCH_SIZE=4
  NUM_EPOCHS=20
  ROLLOUT_HORIZONS=5,10,20,40
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

cd "${REPO_DIR}"

launch_resume() {
  local mode="$1"
  local short_mode="$2"
  local device="$3"
  local output="${RUN_ROOT}/B/seed_0/stage2_${short_mode}_from_best_lpips"
  local resume="${output}/saves/stage2_rollout_last.pth"
  local log="${output}/stage2_resume_$(date +%Y%m%d_%H%M%S).log"

  if [[ ! -f "${resume}" ]]; then
    echo "missing resume checkpoint: ${resume}" >&2
    exit 1
  fi

  echo "[resume:B:${short_mode}] device=${device} resume=${resume}"
  echo "[log] ${log}"
  "${PYTHON_BIN}" train_prior_rollout.py \
    -d "${CONFIG}" \
    --stage1-checkpoint "${STAGE1_CHECKPOINT}" \
    --resume-checkpoint "${resume}" \
    --output-dir "${output}" \
    --loss-mode "${mode}" \
    --num-epochs "${NUM_EPOCHS}" \
    --rollout-horizons "${ROLLOUT_HORIZONS}" \
    --device "${device}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --max-train-batches "${MAX_TRAIN_BATCHES}" \
    --max-validation-batches "${MAX_VALIDATION_BATCHES}" \
    >"${log}" 2>&1 &
}

launch_resume frame frame "${FRAME_DEVICE}"
frame_pid="$!"

launch_resume latent_position latent "${LATENT_DEVICE}"
latent_pid="$!"

status=0
wait "${frame_pid}" || status=1
wait "${latent_pid}" || status=1
exit "${status}"
