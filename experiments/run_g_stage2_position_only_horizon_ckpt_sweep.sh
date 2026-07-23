#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"

RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
G_CELL="${G_CELL:-G_v4_warmstart}"
CONFIG="${CONFIG:-${RUN_ROOT}/${G_CELL}/seed_0/stage1/hparams.json}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-${RUN_ROOT}/${G_CELL}/seed_0/stage1/saves/stage1_native_best_lpips.pth}"

FRAME_OUTPUT="${FRAME_OUTPUT:-${RUN_ROOT}/${G_CELL}/seed_0/stage2_frame_position_only_horizon_ckpt_from_best_lpips}"
LATENT_OUTPUT="${LATENT_OUTPUT:-${RUN_ROOT}/${G_CELL}/seed_0/stage2_latent_position_only_horizon_ckpt_from_best_lpips}"

G_FRAME_DEVICE="${G_FRAME_DEVICE:-cuda:0}"
G_LATENT_DEVICE="${G_LATENT_DEVICE:-cuda:2}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
ROLLOUT_HORIZONS="${ROLLOUT_HORIZONS:-5,10,20,40}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-250}"
MAX_VALIDATION_BATCHES="${MAX_VALIDATION_BATCHES:-20}"
LR="${LR:-}"
LATENT_ACTIVE_WEIGHT="${LATENT_ACTIVE_WEIGHT:-0.0}"
LATENT_ALL_WEIGHT="${LATENT_ALL_WEIGHT:-1.0}"
SLOT_NMS_DISTANCE_PX="${SLOT_NMS_DISTANCE_PX:-8.0}"
RUN_FRAME="${RUN_FRAME:-1}"
RUN_LATENT="${RUN_LATENT:-1}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"
LAUNCHED_PID=""

usage() {
  cat <<'EOF'
Usage:
  experiments/run_g_stage2_position_only_horizon_ckpt_sweep.sh

Runs G_v4_warmstart Stage-2 prior rollout fine-tuning from the Stage-1
best-LPIPS checkpoint with horizon-specific checkpoints enabled.

Both objectives update only the factorized position prior:
  1. frame rollout loss
  2. latent-position rollout loss over all three slots

Default outputs:
  outputs/matrix_a_g/balls/G_v4_warmstart/seed_0/stage2_frame_position_only_horizon_ckpt_from_best_lpips
  outputs/matrix_a_g/balls/G_v4_warmstart/seed_0/stage2_latent_position_only_horizon_ckpt_from_best_lpips

Environment overrides:
  G_FRAME_DEVICE=cuda:0
  G_LATENT_DEVICE=cuda:2
  BATCH_SIZE=4
  NUM_WORKERS=4
  NUM_EPOCHS=20
  ROLLOUT_HORIZONS=5,10,20,40
  MAX_TRAIN_BATCHES=250
  MAX_VALIDATION_BATCHES=20
  LR=             optional override; empty uses config/default
  RUN_FRAME=1
  RUN_LATENT=1
  OVERWRITE=1     allow reusing existing output directories
  DRY_RUN=1       print commands without launching training
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

prepare_output() {
  local output="$1"
  if [[ "${OVERWRITE}" != "1" && -e "${output}" ]]; then
    if [[ -e "${output}/rollout_training_metrics.json" || -d "${output}/saves" ]]; then
      echo "Refusing to reuse existing output directory: ${output}" >&2
      echo "Set OVERWRITE=1 if you intentionally want to resume/overwrite it." >&2
      exit 1
    fi
  fi
  mkdir -p "${output}"
}

launch_job() {
  local label="$1"
  local device="$2"
  local loss_mode="$3"
  local output="$4"
  shift 4
  local extra_args=("$@")

  if [[ ! -f "${CONFIG}" ]]; then
    echo "Missing config: ${CONFIG}" >&2
    exit 1
  fi
  if [[ ! -f "${STAGE1_CHECKPOINT}" ]]; then
    echo "Missing Stage-1 checkpoint: ${STAGE1_CHECKPOINT}" >&2
    exit 1
  fi

  local log="${output}/stage2_runner.log"
  local cmd=(
    "${PYTHON_BIN}" train_prior_rollout.py
    -d "${CONFIG}"
    --stage1-checkpoint "${STAGE1_CHECKPOINT}"
    --output-dir "${output}"
    --loss-mode "${loss_mode}"
    --train-modules position_only
    --require-factorized-position-prior
    --device "${device}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-epochs "${NUM_EPOCHS}"
    --rollout-horizons "${ROLLOUT_HORIZONS}"
    --max-train-batches "${MAX_TRAIN_BATCHES}"
    --max-validation-batches "${MAX_VALIDATION_BATCHES}"
    "${extra_args[@]}"
  )
  if [[ -n "${LR}" ]]; then
    cmd+=(--lr "${LR}")
  fi

  echo "[launch] ${label} device=${device}"
  echo "[config] ${CONFIG}"
  echo "[checkpoint] ${STAGE1_CHECKPOINT}"
  echo "[output] ${output}"
  echo "[log] ${log}"
  echo "[command] ${cmd[*]}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    LAUNCHED_PID=""
    return 0
  fi
  prepare_output "${output}"
  "${cmd[@]}" >"${log}" 2>&1 &
  LAUNCHED_PID="$!"
}

wait_for_jobs() {
  local status=0
  local pid
  for pid in "$@"; do
    if ! wait "${pid}"; then
      status=1
    fi
  done
  return "${status}"
}

cd "${REPO_DIR}"

echo "[info] repo=${REPO_DIR}"
echo "[info] G_CELL=${G_CELL}"
echo "[info] PYTHON_BIN=${PYTHON_BIN}"
echo "[info] RUN_FRAME=${RUN_FRAME}"
echo "[info] RUN_LATENT=${RUN_LATENT}"

pids=()

if [[ "${RUN_FRAME}" == "1" ]]; then
  launch_job \
    "G:frame:position_only:best_lpips:horizon_ckpt" \
    "${G_FRAME_DEVICE}" \
    "frame" \
    "${FRAME_OUTPUT}"
  if [[ -n "${LAUNCHED_PID}" ]]; then
    pids+=("${LAUNCHED_PID}")
  fi
else
  echo "[skip] frame run disabled by RUN_FRAME=${RUN_FRAME}"
fi

if [[ "${RUN_LATENT}" == "1" ]]; then
  launch_job \
    "G:latent_position:position_only:best_lpips:horizon_ckpt" \
    "${G_LATENT_DEVICE}" \
    "latent_position" \
    "${LATENT_OUTPUT}" \
    --latent-active-weight "${LATENT_ACTIVE_WEIGHT}" \
    --latent-all-weight "${LATENT_ALL_WEIGHT}" \
    --slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}"
  if [[ -n "${LAUNCHED_PID}" ]]; then
    pids+=("${LAUNCHED_PID}")
  fi
else
  echo "[skip] latent run disabled by RUN_LATENT=${RUN_LATENT}"
fi

if [[ "${DRY_RUN}" != "1" && "${#pids[@]}" -gt 0 ]]; then
  wait_for_jobs "${pids[@]}"
fi

echo "[done] G position-only Stage-2 horizon-checkpoint sweep"
