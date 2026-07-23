#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"

RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
OUTPUT_DIR="${RUN_ROOT}/rollout_eval_long_horizon_960"
CELLS=(A B G_v4_warmstart)
DEVICES=(cuda:0)
JOBS=1
HORIZON=960
SPLIT=test
COND_STEPS=10
BATCH_SIZE=1
MAX_EPISODES=""
SLOT_SELECTION_MODE=""
COMPARISON_NAME=""
RADIUS_PX=4.0
CONTACT_MARGIN_PX=1.0
SLOT_NMS_DISTANCE_PX=8.0
FRAME_BG_THRESHOLD=0.12
FRAME_MIN_COMPONENT_AREA=12.0
FRAME_COMPONENTS=1
RENDERED_FRAME_METRICS=1
SAVE_LITE_ARRAYS=1
SAVE_EPISODE_DIAGNOSTICS=0
SUMMARY_AFTER=1
DRY_RUN=0
OVERWRITE=0

usage() {
  cat <<'EOF'
Usage:
  eval/run_abg_long_horizon_unsupervised_rollout.sh [options]

Runs target-free 960-frame long-horizon rollout evaluation for:
  A stage1 best-LPIPS      slot selection: NMS
  B stage1 best-LPIPS      slot selection: NMS
  G_v4_warmstart stage1    slot selection: direct all slots

Common options:
  --cells CELL ...              Cells under --run-root. Default: A B G_v4_warmstart
  --devices cuda:0 cuda:2       Devices used round-robin. Default: cuda:0
  --jobs N                      Max concurrent cell evaluations. Default: 1
  --horizon N                   Rollout horizon. Default: 960
  --split test|valid|train      Dataset split. Default: test
  --cond-steps N                Conditioning frames. Default: 10
  --batch-size N                Dataloader batch size. Default: 1
  --max-episodes N              Optional debug cap.
  --output-dir DIR              Output directory.
  --slot-selection-mode MODE    Override slot selection for all cells: nms|direct.
                                Default: A/B use nms; G* cells use direct.
  --comparison-name NAME        Output prefix for summary files and plots.
  --no-rendered-frame-metrics   Compute latent physics only; skip visual diagnostics.
  --frame-unsup-no-components   Skip connected-component diagnostics.
  --no-save-lite-arrays         Do not save compact latent trajectory arrays.
  --save-episode-diagnostics    Save per-episode diagnostics for sample selection.
  --overwrite                   Recompute cells that already have summaries.
  --no-summary                  Do not run final summarizer.
  --dry-run                     Print evaluation commands without inference.
  -h, --help                    Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cells)
      shift
      CELLS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do CELLS+=("$1"); shift; done
      ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --cond-steps) COND_STEPS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --slot-selection-mode) SLOT_SELECTION_MODE="$2"; shift 2 ;;
    --comparison-name) COMPARISON_NAME="$2"; shift 2 ;;
    --radius-px) RADIUS_PX="$2"; shift 2 ;;
    --contact-margin-px) CONTACT_MARGIN_PX="$2"; shift 2 ;;
    --slot-nms-distance-px) SLOT_NMS_DISTANCE_PX="$2"; shift 2 ;;
    --frame-unsup-bg-threshold) FRAME_BG_THRESHOLD="$2"; shift 2 ;;
    --frame-unsup-min-component-area) FRAME_MIN_COMPONENT_AREA="$2"; shift 2 ;;
    --frame-unsup-no-components) FRAME_COMPONENTS=0; shift ;;
    --no-rendered-frame-metrics) RENDERED_FRAME_METRICS=0; shift ;;
    --no-save-lite-arrays) SAVE_LITE_ARRAYS=0; shift ;;
    --save-episode-diagnostics) SAVE_EPISODE_DIAGNOSTICS=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --no-summary) SUMMARY_AFTER=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: --devices must be non-empty" >&2
  exit 2
fi
if [[ ${#CELLS[@]} -eq 0 ]]; then
  echo "error: --cells must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 ]]; then
  echo "error: --jobs must be >= 1" >&2
  exit 2
fi
if [[ -n "${SLOT_SELECTION_MODE}" && "${SLOT_SELECTION_MODE}" != "nms" && "${SLOT_SELECTION_MODE}" != "direct" ]]; then
  echo "error: --slot-selection-mode must be nms or direct" >&2
  exit 2
fi

RUN_ROOT="$(realpath "${RUN_ROOT}")"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(realpath "${OUTPUT_DIR}")"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

cd "${REPO_DIR}"

echo "[info] repo=${REPO_DIR}"
echo "[info] output=${OUTPUT_DIR}"
echo "[info] horizon=${HORIZON}"
echo "[info] split=${SPLIT}"
echo "[info] cells=${CELLS[*]}"

device_for_index() {
  local idx="$1"
  echo "${DEVICES[$((idx % ${#DEVICES[@]}))]}"
}

slot_mode_for_cell() {
  local cell="$1"
  if [[ -n "${SLOT_SELECTION_MODE}" ]]; then
    echo "${SLOT_SELECTION_MODE}"
  elif [[ "${cell}" == G* ]]; then
    echo direct
  else
    echo nms
  fi
}

default_comparison_name() {
  if [[ "${#CELLS[@]}" -eq 3 && "${CELLS[0]}" == "A" && "${CELLS[1]}" == "B" && "${CELLS[2]}" == "G_v4_warmstart" ]]; then
    echo "A_B_G_long_horizon_${HORIZON}_unsupervised"
    return
  fi
  local joined="${CELLS[*]}"
  joined="${joined// /_}"
  echo "${joined}_long_horizon_${HORIZON}_unsupervised"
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
    if wait "${pid}"; then
      echo "[done] ${DEVICE_LABELS[${device}]}"
    else
      echo "[failed] ${DEVICE_LABELS[${device}]}" >&2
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

run_cell() {
  local cell="$1"
  local slot_mode="$2"
  local device="$3"
  local label="${cell}_long_h${HORIZON}_${SPLIT}"
  local log="${LOG_DIR}/${label}.log"
  local summary="${OUTPUT_DIR}/${cell}/rollout_eval_summary.json"

  if [[ "${OVERWRITE}" -ne 1 && -f "${summary}" ]]; then
    echo "[skip] ${cell} already has ${summary}"
    return 0
  fi

  cmd=(
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py
    --repo-dir "${REPO_DIR}"
    --run-root "${RUN_ROOT}"
    --cells "${cell}"
    --stage stage1
    --checkpoint best_lpips
    --split "${SPLIT}"
    --horizon "${HORIZON}"
    --unsupervised-only
    --cond-steps "${COND_STEPS}"
    --batch-size "${BATCH_SIZE}"
    --n-active 3
    --slot-selection-mode "${slot_mode}"
    --slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}"
    --radius-px "${RADIUS_PX}"
    --contact-margin-px "${CONTACT_MARGIN_PX}"
    --device "${device}"
    --output-dir "${OUTPUT_DIR}"
    --no-save-arrays
    --frame-unsup-bg-threshold "${FRAME_BG_THRESHOLD}"
    --frame-unsup-min-component-area "${FRAME_MIN_COMPONENT_AREA}"
  )
  if [[ -n "${MAX_EPISODES}" ]]; then cmd+=(--max-episodes "${MAX_EPISODES}"); fi
  if [[ "${RENDERED_FRAME_METRICS}" -eq 0 ]]; then cmd+=(--no-rendered-frame-metrics); fi
  if [[ "${FRAME_COMPONENTS}" -eq 0 ]]; then cmd+=(--frame-unsup-no-components); fi
  if [[ "${SAVE_LITE_ARRAYS}" -eq 1 ]]; then cmd+=(--save-lite-arrays); fi
  if [[ "${SAVE_EPISODE_DIAGNOSTICS}" -eq 1 ]]; then cmd+=(--save-episode-diagnostics); fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then cmd+=(--dry-run); fi

  echo "[eval] ${cell} slot_mode=${slot_mode} device=${device}"
  echo "[log] ${log}"
  echo "[command] ${cmd[*]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "${cmd[@]}" >"${log}" 2>&1
  fi
}

for idx in "${!CELLS[@]}"; do
  device="$(device_for_index "${idx}")"
  slot_mode="$(slot_mode_for_cell "${CELLS[$idx]}")"
  wait_for_slot
  wait_for_device_slot "${device}"
  run_cell "${CELLS[$idx]}" "${slot_mode}" "${device}" &
  DEVICE_PIDS["${device}"]="$!"
  DEVICE_LABELS["${device}"]="${CELLS[$idx]}"
done

wait_for_all_devices
if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[done] dry run completed"
  exit 0
fi

if [[ "${SUMMARY_AFTER}" -eq 1 ]]; then
  if [[ -z "${COMPARISON_NAME}" ]]; then
    COMPARISON_NAME="$(default_comparison_name)"
  fi
  "${PYTHON_BIN}" eval/summarize_abg_long_horizon_unsupervised.py \
    --eval-dir "${OUTPUT_DIR}" \
    --cells "${CELLS[@]}" \
    --comparison-name "${COMPARISON_NAME}" \
    --windows 0:100 100:240 240:480 480:"${HORIZON}"
fi

echo "[done] long-horizon target-free rollout evaluation"
