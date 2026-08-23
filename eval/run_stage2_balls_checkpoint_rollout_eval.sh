#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"

RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g_stage2_balls_size1p5_vel1p5_dyn3/stage2_balls_size1p5_vel1p5_dyn3"
CELLS=(G_v4_warmstart)
STAGE="stage1"
CHECKPOINTS=(last best_lpips)
DEVICES=(cuda:0 cuda:2)
JOBS=2
HORIZON=100
COND_STEPS=30
BATCH_SIZE=1
SPLIT="valid"
DATASET_ROOT=""
DATASET_MANIFEST=""
EXPECTED_EPISODES=""
N_ACTIVE=3
SLOT_SELECTION_MODE="nms"
SLOT_NMS_DISTANCE_PX=8.0
# Validation dynamic-ball diameters have a 15.534 px median.
RADIUS_PX=7.767
CONTACT_MARGIN_PX=1.0
FRAME_EXPECTED_COMPONENTS=3
FRAME_BG_THRESHOLD=0.05
FRAME_BACKGROUND_MODE="conditioning_median"
FRAME_MIN_COMPONENT_AREA=12.0
METRIC_BATCH_SIZE=16
OUTPUT_DIR=""
COMPARISON_NAME=""
MAX_EPISODES=""
OVERWRITE=0
DRY_RUN=0
FLAT_OUTPUT=0

usage() {
  cat <<'EOF'
Usage:
  eval/run_stage2_balls_checkpoint_rollout_eval.sh [options]

Evaluate and compare Stage-1 checkpoints on the Stage-2 balls validation set.
Each pass computes supervised frame/state metrics, target-free latent physics
metrics, and target-free rendered-frame degradation metrics.

Options:
  --horizon N                   Total sequence horizon. Default: 100
  --cond-steps N                Conditioning frames. Default: 30
  --checkpoints CKPT ...        Default: last best_lpips
  --devices DEVICE ...          Default: cuda:0 cuda:2
  --jobs N                      Maximum concurrent evaluations. Default: 2
  --run-root DIR                Parent containing CELL/seed_0/STAGE
  --cell CELL                   Evaluate one cell. Default: G_v4_warmstart
  --cells CELL ...              Evaluate a cell x checkpoint matrix.
  --stage STAGE                 Default: stage1
  --split valid|val|test|train  Default: valid
  --dataset-root DIR            Optional dataset-root override.
  --dataset-manifest PATH       Optional provenance manifest for the dataset.
  --expected-episodes N         Require exactly N episodes.
  --batch-size N                Default: 1
  --n-active N                  Dynamic slots retained for state metrics. Default: 3
  --slot-selection-mode MODE    nms or direct. Default: nms
  --radius-px R                 Scalar radius used by latent physics metrics.
                                Default: 7.767 (validation median)
  --frame-expected-components N Expected moving rendered components. Default: 3
  --frame-background-mode MODE  Default: conditioning_median. This treats the
                                fixed arena/obstacles as environment.
  --metric-batch-size N         SSIM/LPIPS metric batch size. Default: 16
  --max-episodes N              Optional debug cap
  --output-dir DIR              Defaults under RUN_ROOT using the horizon
  --comparison-name NAME        Plot/report filename prefix
  --overwrite                   Recompute existing checkpoint outputs
  --flat-output                Write CELL directly beneath OUTPUT_DIR. This
                               requires exactly one checkpoint.
  --dry-run                     Print commands without inference
  -h, --help                    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --horizon) HORIZON="$2"; shift 2 ;;
    --cond-steps) COND_STEPS="$2"; shift 2 ;;
    --checkpoints)
      shift
      CHECKPOINTS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do CHECKPOINTS+=("$1"); shift; done
      ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --cell) CELLS=("$2"); shift 2 ;;
    --cells)
      shift
      CELLS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do CELLS+=("$1"); shift; done
      ;;
    --stage) STAGE="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --dataset-root) DATASET_ROOT="$2"; shift 2 ;;
    --dataset-manifest) DATASET_MANIFEST="$2"; shift 2 ;;
    --expected-episodes) EXPECTED_EPISODES="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --n-active) N_ACTIVE="$2"; shift 2 ;;
    --slot-selection-mode) SLOT_SELECTION_MODE="$2"; shift 2 ;;
    --slot-nms-distance-px) SLOT_NMS_DISTANCE_PX="$2"; shift 2 ;;
    --radius-px) RADIUS_PX="$2"; shift 2 ;;
    --contact-margin-px) CONTACT_MARGIN_PX="$2"; shift 2 ;;
    --frame-expected-components) FRAME_EXPECTED_COMPONENTS="$2"; shift 2 ;;
    --frame-bg-threshold) FRAME_BG_THRESHOLD="$2"; shift 2 ;;
    --frame-background-mode) FRAME_BACKGROUND_MODE="$2"; shift 2 ;;
    --frame-min-component-area) FRAME_MIN_COMPONENT_AREA="$2"; shift 2 ;;
    --metric-batch-size) METRIC_BATCH_SIZE="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --comparison-name) COMPARISON_NAME="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --flat-output) FLAT_OUTPUT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#CELLS[@]} -eq 0 || ${#CHECKPOINTS[@]} -eq 0 || ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: --cells, --checkpoints, and --devices must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 || "${HORIZON}" -le "${COND_STEPS}" ]]; then
  echo "error: require jobs >= 1 and horizon > cond-steps" >&2
  exit 2
fi
if [[ "${SLOT_SELECTION_MODE}" != "nms" && "${SLOT_SELECTION_MODE}" != "direct" ]]; then
  echo "error: --slot-selection-mode must be nms or direct" >&2
  exit 2
fi
if [[ "${FLAT_OUTPUT}" -eq 1 && ${#CHECKPOINTS[@]} -ne 1 ]]; then
  echo "error: --flat-output requires exactly one checkpoint" >&2
  exit 2
fi

RUN_ROOT="$(realpath "${RUN_ROOT}")"
if [[ -n "${DATASET_ROOT}" ]]; then DATASET_ROOT="$(realpath "${DATASET_ROOT}")"; fi
if [[ -n "${DATASET_MANIFEST}" ]]; then DATASET_MANIFEST="$(realpath "${DATASET_MANIFEST}")"; fi
if [[ -z "${OUTPUT_DIR}" ]]; then
  if [[ ${#CELLS[@]} -eq 1 ]]; then
    output_label="${CELLS[0]}"
  else
    output_label="stage2_pair"
  fi
  OUTPUT_DIR="${RUN_ROOT}/rollout_eval_${output_label}_${STAGE}_h${HORIZON}"
fi
mkdir -p "${OUTPUT_DIR}/logs"
OUTPUT_DIR="$(realpath "${OUTPUT_DIR}")"
LOG_DIR="${OUTPUT_DIR}/logs"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"
cd "${REPO_DIR}"

safe_name() {
  printf '%s' "$1" | tr -c '[:alnum:]_.-' '_'
}

wait_for_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do
    sleep 5
  done
}

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0

wait_for_device() {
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

run_checkpoint() {
  local cell="$1"
  local checkpoint="$2"
  local device="$3"
  local checkpoint_name
  checkpoint_name="$(safe_name "${checkpoint}")"
  local checkpoint_dir="${OUTPUT_DIR}/${checkpoint_name}"
  if [[ "${FLAT_OUTPUT}" -eq 1 ]]; then checkpoint_dir="${OUTPUT_DIR}"; fi
  local summary="${checkpoint_dir}/${cell}/rollout_eval_summary.json"
  local log="${LOG_DIR}/${cell}__${checkpoint_name}.log"
  if [[ "${OVERWRITE}" -ne 1 && -f "${summary}" ]]; then
    echo "[skip] ${checkpoint}: ${summary}"
    return 0
  fi

  local cmd=(
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py
    --repo-dir "${REPO_DIR}"
    --run-root "${RUN_ROOT}"
    --cells "${cell}"
    --stage "${STAGE}"
    --checkpoint "${checkpoint}"
    --split "${SPLIT}"
    --horizon "${HORIZON}"
    --cond-steps "${COND_STEPS}"
    --batch-size "${BATCH_SIZE}"
    --n-active "${N_ACTIVE}"
    --slot-selection-mode "${SLOT_SELECTION_MODE}"
    --slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}"
    --radius-px "${RADIUS_PX}"
    --contact-margin-px "${CONTACT_MARGIN_PX}"
    --metric-batch-size "${METRIC_BATCH_SIZE}"
    --device "${device}"
    --output-dir "${checkpoint_dir}"
    --compute-unsupervised-frame-metrics
    --frame-unsup-expected-components "${FRAME_EXPECTED_COMPONENTS}"
    --frame-unsup-bg-threshold "${FRAME_BG_THRESHOLD}"
    --frame-unsup-background-mode "${FRAME_BACKGROUND_MODE}"
    --frame-unsup-min-component-area "${FRAME_MIN_COMPONENT_AREA}"
    --save-lite-arrays
    --save-supervised-episode-metrics
    --stream-supervised-frame-metrics
    --save-episode-diagnostics
    --no-save-arrays
    --skip-root-summary
  )
  if [[ -n "${DATASET_ROOT}" ]]; then cmd+=(--dataset-root "${DATASET_ROOT}"); fi
  if [[ -n "${DATASET_MANIFEST}" ]]; then cmd+=(--dataset-manifest "${DATASET_MANIFEST}"); fi
  if [[ -n "${EXPECTED_EPISODES}" ]]; then cmd+=(--expected-episodes "${EXPECTED_EPISODES}"); fi
  if [[ -n "${MAX_EPISODES}" ]]; then
    cmd+=(--max-episodes "${MAX_EPISODES}")
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    cmd+=(--dry-run)
  fi
  echo "[eval] cell=${cell} checkpoint=${checkpoint} device=${device}"
  echo "[log] ${log}"
  echo "[command] ${cmd[*]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "${cmd[@]}" >"${log}" 2>&1
  fi
}

task_index=0
for cell in "${CELLS[@]}"; do
  for checkpoint in "${CHECKPOINTS[@]}"; do
    device="${DEVICES[$((task_index % ${#DEVICES[@]}))]}"
    wait_for_slot
    wait_for_device "${device}"
    run_checkpoint "${cell}" "${checkpoint}" "${device}" &
    DEVICE_PIDS["${device}"]="$!"
    DEVICE_LABELS["${device}"]="${cell}/${checkpoint}"
    task_index=$((task_index + 1))
  done
done
for device in "${!DEVICE_PIDS[@]}"; do
  wait_for_device "${device}"
done
if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[done] dry run completed"
  exit 0
fi

ALIASES=()
CELL_DIR_ARGS=()
CELL_LABEL_ARGS=()
for cell in "${CELLS[@]}"; do
for checkpoint in "${CHECKPOINTS[@]}"; do
  checkpoint_name="$(safe_name "${checkpoint}")"
  alias_name="${cell}_${checkpoint_name}"
  checkpoint_dir="${OUTPUT_DIR}/${checkpoint_name}"
  if [[ "${FLAT_OUTPUT}" -eq 1 ]]; then checkpoint_dir="${OUTPUT_DIR}"; fi
  ALIASES+=("${alias_name}")
  CELL_DIR_ARGS+=(--cell-dir "${alias_name}=${checkpoint_dir}/${cell}")
  CELL_LABEL_ARGS+=(--cell-label "${alias_name}=${cell} ${checkpoint}")
done
done
if [[ -z "${COMPARISON_NAME}" ]]; then
  joined="$(IFS=_; echo "${CHECKPOINTS[*]}")"
  if [[ ${#CELLS[@]} -eq 1 ]]; then
    comparison_cells="${CELLS[0]}"
  else
    comparison_cells="stage2_pair"
  fi
  COMPARISON_NAME="${comparison_cells}_${STAGE}_h${HORIZON}_${joined}"
fi

"${PYTHON_BIN}" eval/summarize_ab_rollout.py \
  --eval-dir "${OUTPUT_DIR}" \
  --cells "${ALIASES[@]}" \
  "${CELL_DIR_ARGS[@]}" \
  "${CELL_LABEL_ARGS[@]}" \
  --comparison-name "${COMPARISON_NAME}"

if [[ "${HORIZON}" -ge 480 ]]; then
  WINDOWS=(0:100 100:240 240:480 480:"${HORIZON}")
  "${PYTHON_BIN}" eval/summarize_abg_long_horizon_unsupervised.py \
    --eval-dir "${OUTPUT_DIR}" \
    --cells "${ALIASES[@]}" \
    "${CELL_DIR_ARGS[@]}" \
    "${CELL_LABEL_ARGS[@]}" \
    --comparison-name "${COMPARISON_NAME}_unsupervised" \
    --windows "${WINDOWS[@]}" \
    --no-ag-subset
fi

echo "[done] supervised and target-free rollout evaluation: ${OUTPUT_DIR}"
