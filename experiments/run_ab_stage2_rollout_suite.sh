#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"
CONFIG_ROOT="${REPO_DIR}/configs/experiments/matrix_a_g/balls"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
CELLS=(A B)
SOURCE_CHECKPOINTS=(last best_lpips)
LOSS_MODES=(frame latent_position)
DEVICES=(cuda:0)
JOBS=1
NUM_EPOCHS=50
ROLLOUT_HORIZONS="5,10,20,40,60,90"
BATCH_SIZE=""
NUM_WORKERS=""
LR=""
MAX_TRAIN_BATCHES=""
MAX_VALIDATION_BATCHES=""
LATENT_ACTIVE_WEIGHT=""
LATENT_ALL_WEIGHT=""
SLOT_NMS_DISTANCE_PX=""
TRAIN_MODULES=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_ab_stage2_rollout_suite.sh [options]

Launches Stage-2 prior rollout training for A/B from selected Stage-1
checkpoints and loss modes. Outputs are written under:
  outputs/matrix_a_g/balls/<CELL>/seed_0/stage2_<loss>_from_<source>/

Options:
  --cells A B                         Default: A B
  --source-checkpoints last best_lpips Default: last best_lpips
  --loss-modes frame latent_position  Default: frame latent_position
  --devices cuda:2 cuda:3             Round-robin devices. Default: cuda:0
  --jobs N                            Max concurrent jobs. Default: 1
  --num-epochs N                      Default: 50
  --rollout-horizons CSV              Default: 5,10,20,40,60,90
  --batch-size N                      Optional stage2 batch size override.
  --num-workers N                     Optional stage2 workers override.
  --lr FLOAT                          Optional stage2 LR override.
  --max-train-batches N               Debug cap.
  --max-validation-batches N          Debug cap.
  --latent-active-weight FLOAT        Latent active-slot weight.
  --latent-all-weight FLOAT           Latent all-slot regularizer weight.
  --slot-nms-distance-px FLOAT        Active-slot selection NMS threshold.
  --train-modules MODE                all_prior|position_only|attribute_only.
  --dry-run                           Print commands only.
  -h, --help                          Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cells)
      shift
      CELLS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do CELLS+=("$1"); shift; done
      ;;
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
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --rollout-horizons) ROLLOUT_HORIZONS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --max-train-batches) MAX_TRAIN_BATCHES="$2"; shift 2 ;;
    --max-validation-batches) MAX_VALIDATION_BATCHES="$2"; shift 2 ;;
    --latent-active-weight) LATENT_ACTIVE_WEIGHT="$2"; shift 2 ;;
    --latent-all-weight) LATENT_ALL_WEIGHT="$2"; shift 2 ;;
    --slot-nms-distance-px) SLOT_NMS_DISTANCE_PX="$2"; shift 2 ;;
    --train-modules) TRAIN_MODULES="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#CELLS[@]} -eq 0 || ${#SOURCE_CHECKPOINTS[@]} -eq 0 || ${#LOSS_MODES[@]} -eq 0 ]]; then
  echo "error: cells, source checkpoints, and loss modes must be non-empty" >&2
  exit 2
fi
if [[ ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: at least one device is required" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 ]]; then
  echo "error: --jobs must be >= 1" >&2
  exit 2
fi

source_checkpoint_path() {
  local cell="$1"
  local source="$2"
  local filename
  case "${source}" in
    last) filename="stage1_native_last.pth" ;;
    best) filename="stage1_native_best.pth" ;;
    best_lpips) filename="stage1_native_best_lpips.pth" ;;
    *) echo "unsupported source checkpoint alias: ${source}" >&2; return 2 ;;
  esac
  echo "${RUN_ROOT}/${cell}/seed_0/stage1/saves/${filename}"
}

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
job_index=0
for source in "${SOURCE_CHECKPOINTS[@]}"; do
  for mode in "${LOSS_MODES[@]}"; do
    short_mode="$(loss_short_name "${mode}")"
    for cell in "${CELLS[@]}"; do
      config="${CONFIG_ROOT}/${cell}/seed_0.json"
      checkpoint="$(source_checkpoint_path "${cell}" "${source}")"
      output="${RUN_ROOT}/${cell}/seed_0/stage2_${short_mode}_from_${source}"
      device="$(device_for_index "${job_index}")"
      if [[ ! -f "${config}" ]]; then
        echo "missing config: ${config}" >&2
        exit 1
      fi
      if [[ ! -f "${checkpoint}" ]]; then
        echo "missing checkpoint: ${checkpoint}" >&2
        exit 1
      fi
      cmd=(
        "${PYTHON_BIN}" train_prior_rollout.py
        -d "${config}"
        --stage1-checkpoint "${checkpoint}"
        --output-dir "${output}"
        --loss-mode "${mode}"
        --num-epochs "${NUM_EPOCHS}"
        --rollout-horizons "${ROLLOUT_HORIZONS}"
        --device "${device}"
      )
      if [[ -n "${BATCH_SIZE}" ]]; then cmd+=(--batch-size "${BATCH_SIZE}"); fi
      if [[ -n "${NUM_WORKERS}" ]]; then cmd+=(--num-workers "${NUM_WORKERS}"); fi
      if [[ -n "${LR}" ]]; then cmd+=(--lr "${LR}"); fi
      if [[ -n "${MAX_TRAIN_BATCHES}" ]]; then cmd+=(--max-train-batches "${MAX_TRAIN_BATCHES}"); fi
      if [[ -n "${MAX_VALIDATION_BATCHES}" ]]; then cmd+=(--max-validation-batches "${MAX_VALIDATION_BATCHES}"); fi
      if [[ -n "${LATENT_ACTIVE_WEIGHT}" ]]; then cmd+=(--latent-active-weight "${LATENT_ACTIVE_WEIGHT}"); fi
      if [[ -n "${LATENT_ALL_WEIGHT}" ]]; then cmd+=(--latent-all-weight "${LATENT_ALL_WEIGHT}"); fi
      if [[ -n "${SLOT_NMS_DISTANCE_PX}" ]]; then cmd+=(--slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}"); fi
      if [[ -n "${TRAIN_MODULES}" ]]; then cmd+=(--train-modules "${TRAIN_MODULES}"); fi

      mkdir -p "${output}"
      log_file="${output}/stage2_runner.log"
      echo "[stage2:${cell}:${short_mode}:from_${source}] device=${device} output=${output}"
      echo "[command] ${cmd[*]}"
      echo "[log] ${log_file}"
      if [[ "${DRY_RUN}" -eq 0 ]]; then
        wait_for_slot
        wait_for_device_slot "${device}"
        "${cmd[@]}" >"${log_file}" 2>&1 &
        DEVICE_PIDS["${device}"]="$!"
        DEVICE_LABELS["${device}"]="${cell}:${short_mode}:from_${source}"
      fi
      job_index=$((job_index + 1))
    done
  done
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  wait_for_all_devices
  if [[ "${STATUS}" -ne 0 ]]; then
    exit "${STATUS}"
  fi
fi
echo "[done] stage2 rollout suite"
