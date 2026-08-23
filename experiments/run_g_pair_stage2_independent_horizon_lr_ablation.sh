#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SINGLE_CELL_LAUNCHER="${SINGLE_CELL_LAUNCHER:-${SCRIPT_DIR}/run_g_stage2_independent_horizon_lr_ablation.sh}"
RUN_ROOT="${RUN_ROOT:-${REPO_DIR}/outputs/matrix_a_g/balls}"

CELLS=(
  G_v4_warmstart
  G_v4_warmstart_position_only_native_delta_prior
)
PHASE="all"
OBJECTIVE="historical"
TRANSITION_POSITION_WEIGHT="0.1"
DEVICES=(cuda:0 cuda:1)
JOBS=2
HORIZONS=()
LRS=()
STANDARD_G_LRS=()
NATIVE_DELTA_G_LRS=()
RUN_SEEDS=()
NUM_EPOCHS=""
BATCH_SIZE=""
NUM_WORKERS=""
MAX_TRAIN_BATCHES=""
MAX_VALIDATION_BATCHES=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_g_pair_stage2_independent_horizon_lr_ablation.sh [options]

Runs the same independent Stage-2 ablation grid for exactly:
  G_v4_warmstart
  G_v4_warmstart_position_only_native_delta_prior

The cell list is fixed intentionally; experimental cells A and B cannot be
selected through this launcher. With --jobs 2, one cell driver is assigned to
each GPU and both architecture sweeps progress in parallel.

Options:
  --phase pipeline-control|learning-rate|lr-expand|all
  --objective historical|architecture-aligned|architecture-aligned-squared
                                Default: historical.
  --transition-position-weight X
                                Default: 0.1.
  --devices cuda:0 cuda:1       One device per cell when --jobs 2.
  --jobs 1|2                    Concurrent cell drivers. Default: 2.
  --horizons 5 10 20 40
  --lrs 2e-4 5e-5
  --standard-g-lrs 1e-5        Optional cell-specific rate(s).
  --native-delta-g-lrs 1e-5    Optional cell-specific rate(s).
  --run-seeds 0 1 2
  --num-epochs N
  --batch-size N
  --num-workers N
  --max-train-batches N
  --max-validation-batches N
  --dry-run
  -h, --help

Per-cell output roots:
  outputs/matrix_a_g/balls/<cell>/seed_0/stage2_independent_ablation
  outputs/matrix_a_g/balls/<cell>/seed_0/stage2_architecture_aligned_ablation
  outputs/matrix_a_g/balls/<cell>/seed_0/stage2_architecture_aligned_squared_ablation
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --objective) OBJECTIVE="$2"; shift 2 ;;
    --transition-position-weight)
      TRANSITION_POSITION_WEIGHT="$2"
      shift 2
      ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        DEVICES+=("$1")
        shift
      done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --horizons)
      shift
      HORIZONS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        HORIZONS+=("$1")
        shift
      done
      ;;
    --lrs)
      shift
      LRS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        LRS+=("$1")
        shift
      done
      ;;
    --standard-g-lrs)
      shift
      STANDARD_G_LRS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        STANDARD_G_LRS+=("$1")
        shift
      done
      ;;
    --native-delta-g-lrs)
      shift
      NATIVE_DELTA_G_LRS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        NATIVE_DELTA_G_LRS+=("$1")
        shift
      done
      ;;
    --run-seeds)
      shift
      RUN_SEEDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        RUN_SEEDS+=("$1")
        shift
      done
      ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --max-train-batches) MAX_TRAIN_BATCHES="$2"; shift 2 ;;
    --max-validation-batches) MAX_VALIDATION_BATCHES="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${JOBS}" -lt 1 || "${JOBS}" -gt "${#CELLS[@]}" ]]; then
  echo "error: --jobs must be 1 or ${#CELLS[@]}" >&2
  exit 2
fi
if [[ "${#DEVICES[@]}" -lt "${JOBS}" ]]; then
  echo "error: --devices must provide at least ${JOBS} device(s)" >&2
  exit 2
fi
if [[ "${OBJECTIVE}" != "historical" \
      && "${OBJECTIVE}" != "architecture-aligned" \
      && "${OBJECTIVE}" != "architecture-aligned-squared" ]]; then
  echo "error: unsupported --objective ${OBJECTIVE}" >&2
  exit 2
fi
if [[ "${#LRS[@]}" -gt 0 \
      && ( "${#STANDARD_G_LRS[@]}" -gt 0 \
           || "${#NATIVE_DELTA_G_LRS[@]}" -gt 0 ) ]]; then
  echo "error: use either --lrs or the two cell-specific LR options" >&2
  exit 2
fi
if [[ "${PHASE}" == "lr-expand" \
      && "${#LRS[@]}" -eq 0 \
      && ( "${#STANDARD_G_LRS[@]}" -eq 0 \
           || "${#NATIVE_DELTA_G_LRS[@]}" -eq 0 ) ]]; then
  echo "error: lr-expand requires --lrs or both cell-specific LR options" >&2
  exit 2
fi
if [[ ! -x "${SINGLE_CELL_LAUNCHER}" ]]; then
  echo "error: missing executable launcher ${SINGLE_CELL_LAUNCHER}" >&2
  exit 1
fi

common_args=(--phase "${PHASE}")
if [[ "${#HORIZONS[@]}" -gt 0 ]]; then
  common_args+=(--horizons "${HORIZONS[@]}")
fi
if [[ "${#LRS[@]}" -gt 0 ]]; then
  common_args+=(--lrs "${LRS[@]}")
fi
if [[ "${#RUN_SEEDS[@]}" -gt 0 ]]; then
  common_args+=(--run-seeds "${RUN_SEEDS[@]}")
fi
if [[ -n "${NUM_EPOCHS}" ]]; then
  common_args+=(--num-epochs "${NUM_EPOCHS}")
fi
if [[ -n "${BATCH_SIZE}" ]]; then
  common_args+=(--batch-size "${BATCH_SIZE}")
fi
if [[ -n "${NUM_WORKERS}" ]]; then
  common_args+=(--num-workers "${NUM_WORKERS}")
fi
if [[ -n "${MAX_TRAIN_BATCHES}" ]]; then
  common_args+=(--max-train-batches "${MAX_TRAIN_BATCHES}")
fi
if [[ -n "${MAX_VALIDATION_BATCHES}" ]]; then
  common_args+=(--max-validation-batches "${MAX_VALIDATION_BATCHES}")
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  common_args+=(--dry-run)
fi

run_cell() {
  local cell="$1"
  local device="$2"
  local loss_mode="latent_position"
  local output_root="${RUN_ROOT}/${cell}/seed_0/stage2_independent_ablation"
  if [[ "${OBJECTIVE}" == "architecture-aligned" ]]; then
    output_root="${RUN_ROOT}/${cell}/seed_0/stage2_architecture_aligned_ablation"
    case "${cell}" in
      G_v4_warmstart)
        loss_mode="free_collision_velocity_norm"
        ;;
      G_v4_warmstart_position_only_native_delta_prior)
        loss_mode="native_delta_norm"
        ;;
      *)
        echo "error: no architecture-aligned loss for ${cell}" >&2
        return 2
        ;;
    esac
  elif [[ "${OBJECTIVE}" == "architecture-aligned-squared" ]]; then
    output_root="${RUN_ROOT}/${cell}/seed_0/stage2_architecture_aligned_squared_ablation"
    case "${cell}" in
      G_v4_warmstart)
        loss_mode="free_collision_velocity_squared_norm"
        ;;
      G_v4_warmstart_position_only_native_delta_prior)
        loss_mode="native_delta_squared_norm"
        ;;
      *)
        echo "error: no squared architecture-aligned loss for ${cell}" >&2
        return 2
        ;;
    esac
  fi
  local cmd=(
    "${SINGLE_CELL_LAUNCHER}"
    --cell "${cell}"
    --devices "${device}"
    --jobs 1
    --loss-mode "${loss_mode}"
    --transition-position-weight "${TRANSITION_POSITION_WEIGHT}"
    --output-root "${output_root}"
    "${common_args[@]}"
  )
  if [[ "${cell}" == "G_v4_warmstart" \
        && "${#STANDARD_G_LRS[@]}" -gt 0 ]]; then
    cmd+=(--lrs "${STANDARD_G_LRS[@]}")
  elif [[ "${cell}" == "G_v4_warmstart_position_only_native_delta_prior" \
          && "${#NATIVE_DELTA_G_LRS[@]}" -gt 0 ]]; then
    cmd+=(--lrs "${NATIVE_DELTA_G_LRS[@]}")
  fi
  echo "[pair-launch] cell=${cell} device=${device} objective=${OBJECTIVE} loss=${loss_mode}"
  echo "[pair-command] ${cmd[*]}"
  (
    cd "${REPO_DIR}"
    "${cmd[@]}"
  )
}

STATUS=0
if [[ "${JOBS}" -eq 1 ]]; then
  for cell in "${CELLS[@]}"; do
    if ! run_cell "${cell}" "${DEVICES[0]}"; then
      STATUS=1
      break
    fi
  done
else
  declare -a PIDS=()
  for index in "${!CELLS[@]}"; do
    run_cell "${CELLS[${index}]}" "${DEVICES[${index}]}" &
    PIDS+=("$!")
  done
  for index in "${!PIDS[@]}"; do
    if wait "${PIDS[${index}]}"; then
      echo "[pair-done] ${CELLS[${index}]}"
    else
      echo "[pair-failed] ${CELLS[${index}]}" >&2
      STATUS=1
    fi
  done
fi

if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi
echo "[done] paired G Stage-2 ablation phase=${PHASE}"
