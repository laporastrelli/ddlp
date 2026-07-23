#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"

CONFIG_ROOT="${REPO_DIR}/configs/experiments/matrix_a_g/balls"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"

A_FRAME_DEVICE="${A_FRAME_DEVICE:-cuda:1}"
A_LATENT_DEVICE="${A_LATENT_DEVICE:-cuda:2}"
B_GENTLE_DEVICE="${B_GENTLE_DEVICE:-cuda:2}"
B_FRAME_DEVICE="${B_FRAME_DEVICE:-cuda:1}"
B_LATENT_DEVICE="${B_LATENT_DEVICE:-cuda:2}"

BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-250}"
MAX_VALIDATION_BATCHES="${MAX_VALIDATION_BATCHES:-20}"

AB_NUM_EPOCHS="${AB_NUM_EPOCHS:-20}"
AB_ROLLOUT_HORIZONS="${AB_ROLLOUT_HORIZONS:-5,10,20,40}"
LATENT_ACTIVE_WEIGHT="${LATENT_ACTIVE_WEIGHT:-0.0}"
LATENT_ALL_WEIGHT="${LATENT_ALL_WEIGHT:-1.0}"

B_GENTLE_NUM_EPOCHS="${B_GENTLE_NUM_EPOCHS:-30}"
B_GENTLE_ROLLOUT_HORIZONS="${B_GENTLE_ROLLOUT_HORIZONS:-5,8,12,16,20,30,40}"
B_GENTLE_LR="${B_GENTLE_LR:-5e-5}"
B_GENTLE_LATENT_ACTIVE_WEIGHT="${B_GENTLE_LATENT_ACTIVE_WEIGHT:-${LATENT_ACTIVE_WEIGHT}}"
B_GENTLE_LATENT_ALL_WEIGHT="${B_GENTLE_LATENT_ALL_WEIGHT:-${LATENT_ALL_WEIGHT}}"
B_GENTLE_SLOT_NMS_DISTANCE_PX="${B_GENTLE_SLOT_NMS_DISTANCE_PX:-8.0}"

OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"
RUN_WAVE1="${RUN_WAVE1:-1}"
RUN_WAVE2="${RUN_WAVE2:-1}"
RUN_B_GENTLE="${RUN_B_GENTLE:-0}"
LAUNCHED_PID=""

usage() {
  cat <<'EOF'
Usage:
  experiments/run_ab_stage2_horizon_ckpt_rerun.sh

Runs the best-LPIPS Stage-2 prior rollout fine-tuning diagnostics
with horizon-specific checkpoint saving enabled.

By default this reruns only the four incomplete/failed diagnostics:

  Wave 1:
    A frame  on cuda:1
    A latent on cuda:2

  Wave 2:
    B frame  on cuda:1
    B latent on cuda:2

The completed B gentle position-only latent run is protected by default.
Set RUN_B_GENTLE=1 if you explicitly want to rerun it.

Default outputs:
  outputs/matrix_a_g/balls/A/seed_0/stage2_frame_horizon_ckpt_from_best_lpips
  outputs/matrix_a_g/balls/A/seed_0/stage2_latent_horizon_ckpt_from_best_lpips
  outputs/matrix_a_g/balls/B/seed_0/stage2_frame_horizon_ckpt_from_best_lpips
  outputs/matrix_a_g/balls/B/seed_0/stage2_latent_horizon_ckpt_from_best_lpips

Optional output if RUN_B_GENTLE=1:
  outputs/matrix_a_g/balls/B/seed_0/stage2_latent_position_only_gentle_horizon_ckpt_from_best_lpips

Environment overrides:
  A_FRAME_DEVICE=cuda:1
  A_LATENT_DEVICE=cuda:2
  B_GENTLE_DEVICE=cuda:2
  B_FRAME_DEVICE=cuda:1
  B_LATENT_DEVICE=cuda:2
  BATCH_SIZE=4
  NUM_WORKERS=4
  MAX_TRAIN_BATCHES=250
  MAX_VALIDATION_BATCHES=20
  AB_NUM_EPOCHS=20
  AB_ROLLOUT_HORIZONS=5,10,20,40
  LATENT_ACTIVE_WEIGHT=0.0
  LATENT_ALL_WEIGHT=1.0
  B_GENTLE_NUM_EPOCHS=30
  B_GENTLE_ROLLOUT_HORIZONS=5,8,12,16,20,30,40
  B_GENTLE_LR=5e-5
  RUN_WAVE1=1      run A frame/A latent wave
  RUN_WAVE2=1      run B frame/B latent wave
  RUN_B_GENTLE=0   skip completed B gentle run by default
  OVERWRITE=1       allow reusing an existing output directory
  DRY_RUN=1         print commands without launching training
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

checkpoint_for_cell() {
  local cell="$1"
  echo "${RUN_ROOT}/${cell}/seed_0/stage1/saves/stage1_native_best_lpips.pth"
}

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
  local config="$3"
  local checkpoint="$4"
  local output="$5"
  shift 5
  local extra_args=("$@")

  if [[ ! -f "${config}" ]]; then
    echo "Missing config: ${config}" >&2
    exit 1
  fi
  if [[ ! -f "${checkpoint}" ]]; then
    echo "Missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi

  local log="${output}/stage2_runner.log"
  local cmd=(
    "${PYTHON_BIN}" train_prior_rollout.py
    -d "${config}"
    --stage1-checkpoint "${checkpoint}"
    --output-dir "${output}"
    --device "${device}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --max-train-batches "${MAX_TRAIN_BATCHES}"
    --max-validation-batches "${MAX_VALIDATION_BATCHES}"
    "${extra_args[@]}"
  )

  echo "[launch] ${label} device=${device}"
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

wait_for_wave() {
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
echo "[info] PYTHON_BIN=${PYTHON_BIN}"
echo "[info] PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
echo "[info] RUN_WAVE1=${RUN_WAVE1}"
echo "[info] RUN_WAVE2=${RUN_WAVE2}"
echo "[info] RUN_B_GENTLE=${RUN_B_GENTLE}"

if [[ "${RUN_WAVE1}" == "1" ]]; then
  echo "[info] Wave 1: A frame on ${A_FRAME_DEVICE}, A latent on ${A_LATENT_DEVICE}"

  wave1_pids=()

  launch_job \
    "A:frame:best_lpips:horizon_ckpt" \
    "${A_FRAME_DEVICE}" \
    "${CONFIG_ROOT}/A/seed_0.json" \
    "$(checkpoint_for_cell A)" \
    "${RUN_ROOT}/A/seed_0/stage2_frame_horizon_ckpt_from_best_lpips" \
    --loss-mode frame \
    --num-epochs "${AB_NUM_EPOCHS}" \
    --rollout-horizons "${AB_ROLLOUT_HORIZONS}"
  pid_a_frame="${LAUNCHED_PID}"
  if [[ -n "${pid_a_frame}" ]]; then
    wave1_pids+=("${pid_a_frame}")
  fi

  launch_job \
    "A:latent_position:best_lpips:horizon_ckpt" \
    "${A_LATENT_DEVICE}" \
    "${CONFIG_ROOT}/A/seed_0.json" \
    "$(checkpoint_for_cell A)" \
    "${RUN_ROOT}/A/seed_0/stage2_latent_horizon_ckpt_from_best_lpips" \
    --loss-mode latent_position \
    --num-epochs "${AB_NUM_EPOCHS}" \
    --rollout-horizons "${AB_ROLLOUT_HORIZONS}" \
    --latent-active-weight "${LATENT_ACTIVE_WEIGHT}" \
    --latent-all-weight "${LATENT_ALL_WEIGHT}"
  pid_a_latent="${LAUNCHED_PID}"
  if [[ -n "${pid_a_latent}" ]]; then
    wave1_pids+=("${pid_a_latent}")
  fi

  if [[ "${RUN_B_GENTLE}" == "1" ]]; then
    echo "[info] Optional B gentle rerun enabled on ${B_GENTLE_DEVICE}"
    launch_job \
      "B:latent_position:position_only:gentle:best_lpips:horizon_ckpt" \
      "${B_GENTLE_DEVICE}" \
      "${CONFIG_ROOT}/B/seed_0.json" \
      "$(checkpoint_for_cell B)" \
      "${RUN_ROOT}/B/seed_0/stage2_latent_position_only_gentle_horizon_ckpt_from_best_lpips" \
      --loss-mode latent_position \
      --train-modules position_only \
      --num-epochs "${B_GENTLE_NUM_EPOCHS}" \
      --rollout-horizons "${B_GENTLE_ROLLOUT_HORIZONS}" \
      --lr "${B_GENTLE_LR}" \
      --latent-active-weight "${B_GENTLE_LATENT_ACTIVE_WEIGHT}" \
      --latent-all-weight "${B_GENTLE_LATENT_ALL_WEIGHT}" \
      --slot-nms-distance-px "${B_GENTLE_SLOT_NMS_DISTANCE_PX}"
    pid_b_gentle="${LAUNCHED_PID}"
    if [[ -n "${pid_b_gentle}" ]]; then
      wave1_pids+=("${pid_b_gentle}")
    fi
  else
    echo "[skip] B gentle position-only latent already completed; set RUN_B_GENTLE=1 to rerun it."
  fi

  if [[ "${DRY_RUN}" != "1" && "${#wave1_pids[@]}" -gt 0 ]]; then
    wait_for_wave "${wave1_pids[@]}"
  fi

  echo "[info] Wave 1 complete"
else
  echo "[skip] Wave 1 disabled by RUN_WAVE1=${RUN_WAVE1}"
fi

if [[ "${RUN_WAVE2}" == "1" ]]; then
  echo "[info] Wave 2: B frame on ${B_FRAME_DEVICE}, B latent on ${B_LATENT_DEVICE}"

  wave2_pids=()

  launch_job \
    "B:frame:best_lpips:horizon_ckpt" \
    "${B_FRAME_DEVICE}" \
    "${CONFIG_ROOT}/B/seed_0.json" \
    "$(checkpoint_for_cell B)" \
    "${RUN_ROOT}/B/seed_0/stage2_frame_horizon_ckpt_from_best_lpips" \
    --loss-mode frame \
    --num-epochs "${AB_NUM_EPOCHS}" \
    --rollout-horizons "${AB_ROLLOUT_HORIZONS}"
  pid_b_frame="${LAUNCHED_PID}"
  if [[ -n "${pid_b_frame}" ]]; then
    wave2_pids+=("${pid_b_frame}")
  fi

  launch_job \
    "B:latent_position:best_lpips:horizon_ckpt" \
    "${B_LATENT_DEVICE}" \
    "${CONFIG_ROOT}/B/seed_0.json" \
    "$(checkpoint_for_cell B)" \
    "${RUN_ROOT}/B/seed_0/stage2_latent_horizon_ckpt_from_best_lpips" \
    --loss-mode latent_position \
    --num-epochs "${AB_NUM_EPOCHS}" \
    --rollout-horizons "${AB_ROLLOUT_HORIZONS}" \
    --latent-active-weight "${LATENT_ACTIVE_WEIGHT}" \
    --latent-all-weight "${LATENT_ALL_WEIGHT}"
  pid_b_latent="${LAUNCHED_PID}"
  if [[ -n "${pid_b_latent}" ]]; then
    wave2_pids+=("${pid_b_latent}")
  fi

  if [[ "${DRY_RUN}" != "1" && "${#wave2_pids[@]}" -gt 0 ]]; then
    wait_for_wave "${wave2_pids[@]}"
  fi
else
  echo "[skip] Wave 2 disabled by RUN_WAVE2=${RUN_WAVE2}"
fi

echo "[done] horizon-checkpoint Stage-2 rerun suite"
