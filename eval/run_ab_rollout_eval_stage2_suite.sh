#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
SOURCE_CHECKPOINTS=(last best_lpips)
LOSS_MODES=(frame latent_position)
DEVICES=(cuda:0)
CHECKPOINT="best"
HORIZON="100"
COND_STEPS="10"
BATCH_SIZE="1"
METRIC_BATCH_SIZE="16"
MAX_EPISODES=""
JOBS=4
SKIP_PERCEPTUAL=0
NO_SAVE_ARRAYS=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  eval/run_ab_rollout_eval_stage2_suite.sh [options]

Evaluates the four Stage-2 A/B variants in parallel:
  stage2_frame_from_last
  stage2_latent_from_last
  stage2_frame_from_best_lpips
  stage2_latent_from_best_lpips

Each variant evaluates A and B sequentially on one assigned device, then writes
an A_vs_B summary for that variant.

Options:
  --source-checkpoints last best_lpips Default: last best_lpips
  --loss-modes frame latent_position  Default: frame latent_position
  --checkpoint best                   Stage-2 checkpoint alias. Default: best
  --devices cuda:0 cuda:1 ...         Round-robin devices. Default: cuda:0
  --jobs N                            Max concurrent variant evaluations. Default: 4
  --horizon N|full                    Default: 100
  --cond-steps N                      Default: 10
  --batch-size N                      Default: 1
  --metric-batch-size N               Default: 16
  --max-episodes N                    Optional debug cap.
  --skip-perceptual                   Skip SSIM/LPIPS.
  --no-save-arrays                    Do not save rollout_arrays.npz.
  --dry-run                           Print commands only.
  -h, --help                          Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-checkpoints)
      shift
      SOURCE_CHECKPOINTS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do SOURCE_CHECKPOINTS+=("$1"); shift; done
      ;;
    --loss-modes)
      shift
      LOSS_MODES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do LOSS_MODES+=("$1"); shift; done
      ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --cond-steps) COND_STEPS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --metric-batch-size) METRIC_BATCH_SIZE="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --skip-perceptual) SKIP_PERCEPTUAL=1; shift ;;
    --no-save-arrays) NO_SAVE_ARRAYS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#SOURCE_CHECKPOINTS[@]} -eq 0 || ${#LOSS_MODES[@]} -eq 0 || ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: source checkpoints, loss modes, and devices must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 ]]; then
  echo "error: --jobs must be >= 1" >&2
  exit 2
fi

loss_short_name() {
  case "$1" in
    frame|frame_mse|pixel|pixels) echo "frame" ;;
    latent|latent_position|position|q) echo "latent" ;;
    latent_position_and_frame|combined|latent+frame|frame+latent) echo "latent_frame" ;;
    *) echo "$1" ;;
  esac
}

device_for_index() {
  local idx="$1"
  echo "${DEVICES[$((idx % ${#DEVICES[@]}))]}"
}

wait_for_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do
    sleep 5
  done
}

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0

wait_for_device_slot() {
  local device="$1"
  local pid="${DEVICE_PIDS[${device}]:-}"
  if [[ -n "${pid}" ]]; then
    if ! wait "${pid}"; then
      echo "[failed] ${DEVICE_LABELS[${device}]:-${device}}" >&2
      STATUS=1
    fi
    unset "DEVICE_PIDS[${device}]"
    unset "DEVICE_LABELS[${device}]"
  fi
}

wait_for_all_devices() {
  local device
  for device in "${!DEVICE_PIDS[@]}"; do
    wait_for_device_slot "${device}"
  done
}

cd "${REPO_DIR}"
variant_index=0
for source in "${SOURCE_CHECKPOINTS[@]}"; do
  for mode in "${LOSS_MODES[@]}"; do
    short_mode="$(loss_short_name "${mode}")"
    stage="stage2_${short_mode}_from_${source}"
    output="${RUN_ROOT}/rollout_eval_${stage}_${CHECKPOINT}"
    device="$(device_for_index "${variant_index}")"
    cmd=(
      eval/run_ab_prior_rollout_eval.sh
      --cells A B
      --stage "${stage}"
      --checkpoint "${CHECKPOINT}"
      --horizon "${HORIZON}"
      --cond-steps "${COND_STEPS}"
      --batch-size "${BATCH_SIZE}"
      --device "${device}"
      --metric-batch-size "${METRIC_BATCH_SIZE}"
      --output-dir "${output}"
      --sequential
    )
    if [[ -n "${MAX_EPISODES}" ]]; then cmd+=(--max-episodes "${MAX_EPISODES}"); fi
    if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then cmd+=(--skip-perceptual); fi
    if [[ "${NO_SAVE_ARRAYS}" -eq 1 ]]; then cmd+=(--no-save-arrays); fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then cmd+=(--dry-run); fi

    echo "[eval-stage2:${stage}:${CHECKPOINT}] device=${device} output=${output}"
    echo "[command] ${cmd[*]}"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      wait_for_slot
      wait_for_device_slot "${device}"
      "${cmd[@]}" &
      DEVICE_PIDS["${device}"]="$!"
      DEVICE_LABELS["${device}"]="${stage}:${CHECKPOINT}"
    fi
    variant_index=$((variant_index + 1))
  done
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  wait_for_all_devices
  if [[ "${STATUS}" -ne 0 ]]; then
    exit "${STATUS}"
  fi
  "${PYTHON_BIN}" eval/summarize_ab_rollout_suite.py \
    --root "${RUN_ROOT}" \
    --output-prefix "${RUN_ROOT}/rollout_eval_suite_summary"
fi
echo "[done] stage2 evaluation suite"
