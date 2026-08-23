#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${RUN_ROOT:-${REPO_DIR}/outputs/matrix_a_g/balls}"
CELL="${CELL:-G_v4_warmstart}"
CONFIG_OVERRIDE="${CONFIG:-}"
STAGE1_CHECKPOINT_OVERRIDE="${STAGE1_CHECKPOINT:-}"
OUTPUT_ROOT_OVERRIDE="${OUTPUT_ROOT:-}"
CONFIG_EXPLICIT=0
STAGE1_CHECKPOINT_EXPLICIT=0
OUTPUT_ROOT_EXPLICIT=0
if [[ -n "${CONFIG_OVERRIDE}" ]]; then CONFIG_EXPLICIT=1; fi
if [[ -n "${STAGE1_CHECKPOINT_OVERRIDE}" ]]; then
  STAGE1_CHECKPOINT_EXPLICIT=1
fi
if [[ -n "${OUTPUT_ROOT_OVERRIDE}" ]]; then OUTPUT_ROOT_EXPLICIT=1; fi
CONFIG="${CONFIG_OVERRIDE:-${RUN_ROOT}/${CELL}/seed_0/stage1/hparams.json}"
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT_OVERRIDE:-${RUN_ROOT}/${CELL}/seed_0/stage1/saves/stage1_native_best_lpips.pth}"
OUTPUT_ROOT="${OUTPUT_ROOT_OVERRIDE:-${RUN_ROOT}/${CELL}/seed_0/stage2_independent_ablation}"

PHASE="pipeline-control"
DEVICES=(cuda:0)
JOBS=1
HORIZONS=()
LRS=()
RUN_SEEDS=()
HORIZONS_SET=0
LRS_SET=0
SEEDS_SET=0
NUM_EPOCHS=5
BATCH_SIZE=4
NUM_WORKERS=4
MAX_TRAIN_BATCHES=250
MAX_VALIDATION_BATCHES=20
LOSS_MODE="latent_position"
TRANSITION_POSITION_WEIGHT="0.1"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_g_stage2_independent_horizon_lr_ablation.sh [options]

Runs independent, position-only Stage-2 ablations from one immutable Stage-1
snapshot. Every job uses exactly one rollout horizon and a fresh Adam
optimizer. No checkpoint or optimizer state is transferred across horizons.

Phases:
  pipeline-control  H={5,10,20,40}, LR=2e-4, run seed 0.
  learning-rate     H=5, LR={2e-4,5e-5,2.5e-5,1e-5}, run seeds {0,1,2}.
  lr-expand         User-selected --lrs at H={10,20,40}, seeds {0,1,2}.
  all               pipeline-control followed by learning-rate.

Options:
  --phase NAME
  --devices cuda:0 cuda:1
  --jobs N
  --horizons 5 10 20 40
  --lrs 2e-4 5e-5
  --run-seeds 0 1 2
  --num-epochs N                 Default: 5
  --batch-size N                 Default: 4
  --num-workers N                Default: 4
  --max-train-batches N          Default: 250
  --max-validation-batches N     Default: 20
  --loss-mode MODE               Default: latent_position
  --transition-position-weight X Default: 0.1
  --cell NAME
  --config PATH
  --stage1-checkpoint PATH
  --output-root PATH
  --dry-run
  -h, --help

Existing run directories are never reused. The suite-level source snapshot is
created once at <output-root>/source/source_stage1.pth and reused read-only.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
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
      HORIZONS_SET=1
      while [[ $# -gt 0 && "$1" != --* ]]; do
        HORIZONS+=("$1")
        shift
      done
      ;;
    --lrs)
      shift
      LRS=()
      LRS_SET=1
      while [[ $# -gt 0 && "$1" != --* ]]; do
        LRS+=("$1")
        shift
      done
      ;;
    --run-seeds)
      shift
      RUN_SEEDS=()
      SEEDS_SET=1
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
    --loss-mode) LOSS_MODE="$2"; shift 2 ;;
    --transition-position-weight)
      TRANSITION_POSITION_WEIGHT="$2"
      shift 2
      ;;
    --cell) CELL="$2"; shift 2 ;;
    --config) CONFIG="$2"; CONFIG_EXPLICIT=1; shift 2 ;;
    --stage1-checkpoint)
      STAGE1_CHECKPOINT="$2"
      STAGE1_CHECKPOINT_EXPLICIT=1
      shift 2
      ;;
    --output-root) OUTPUT_ROOT="$2"; OUTPUT_ROOT_EXPLICIT=1; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${CONFIG_EXPLICIT}" -eq 0 ]]; then
  CONFIG="${RUN_ROOT}/${CELL}/seed_0/stage1/hparams.json"
fi
if [[ "${STAGE1_CHECKPOINT_EXPLICIT}" -eq 0 ]]; then
  STAGE1_CHECKPOINT="${RUN_ROOT}/${CELL}/seed_0/stage1/saves/stage1_native_best_lpips.pth"
fi
if [[ "${OUTPUT_ROOT_EXPLICIT}" -eq 0 ]]; then
  OUTPUT_ROOT="${RUN_ROOT}/${CELL}/seed_0/stage2_independent_ablation"
fi

if [[ "${PHASE}" != "pipeline-control" \
      && "${PHASE}" != "learning-rate" \
      && "${PHASE}" != "lr-expand" \
      && "${PHASE}" != "all" ]]; then
  echo "error: unsupported phase ${PHASE}" >&2
  exit 2
fi
if [[ "${#DEVICES[@]}" -eq 0 || "${JOBS}" -lt 1 ]]; then
  echo "error: --devices must be non-empty and --jobs must be >= 1" >&2
  exit 2
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "error: missing config ${CONFIG}" >&2
  exit 1
fi
if [[ ! -f "${STAGE1_CHECKPOINT}" ]]; then
  echo "error: missing Stage-1 checkpoint ${STAGE1_CHECKPOINT}" >&2
  exit 1
fi
if [[ "${PHASE}" == "lr-expand" && "${LRS_SET}" -ne 1 ]]; then
  echo "error: lr-expand requires the selected rates via --lrs" >&2
  exit 2
fi
if [[ "${LOSS_MODE}" != "latent_position" \
      && "${LOSS_MODE}" != "native_delta_norm" \
      && "${LOSS_MODE}" != "native_delta_squared_norm" \
      && "${LOSS_MODE}" != "free_collision_velocity_norm" \
      && "${LOSS_MODE}" != "free_collision_velocity_squared_norm" ]]; then
  echo "error: unsupported independent-ablation loss mode ${LOSS_MODE}" >&2
  exit 2
fi

OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
CONFIG="$(realpath "${CONFIG}")"
STAGE1_CHECKPOINT="$(realpath "${STAGE1_CHECKPOINT}")"
SOURCE_DIR="${OUTPUT_ROOT}/source"
SUITE_SOURCE="${SOURCE_DIR}/source_stage1.pth"
LOG_DIR="${OUTPUT_ROOT}/logs"

prepare_suite_source() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[source] would snapshot ${STAGE1_CHECKPOINT} -> ${SUITE_SOURCE}"
    return
  fi
  mkdir -p "${SOURCE_DIR}" "${LOG_DIR}"
  if [[ ! -f "${SUITE_SOURCE}" ]]; then
    local temporary="${SUITE_SOURCE}.tmp-$$"
    local before
    local after
    before="$(stat -c '%s:%Y' "${STAGE1_CHECKPOINT}")"
    cp --reflink=auto --preserve=timestamps \
      "${STAGE1_CHECKPOINT}" "${temporary}"
    after="$(stat -c '%s:%Y' "${STAGE1_CHECKPOINT}")"
    if [[ "${before}" != "${after}" ]]; then
      rm -f "${temporary}"
      echo "error: Stage-1 checkpoint changed during snapshot" >&2
      exit 1
    fi
    mv "${temporary}" "${SUITE_SOURCE}"
    printf '%s\n' "${STAGE1_CHECKPOINT}" >"${SOURCE_DIR}/source_original_path.txt"
    sha256sum "${SUITE_SOURCE}" >"${SOURCE_DIR}/source_sha256.txt"
  elif [[ -f "${SOURCE_DIR}/source_original_path.txt" ]]; then
    local recorded_source
    recorded_source="$(cat "${SOURCE_DIR}/source_original_path.txt")"
    if [[ "${recorded_source}" != "${STAGE1_CHECKPOINT}" ]]; then
      echo "error: existing suite snapshot came from ${recorded_source}" >&2
      echo "requested source was ${STAGE1_CHECKPOINT}" >&2
      exit 1
    fi
  fi
  if [[ ! -f "${SOURCE_DIR}/source_sha256.txt" ]]; then
    sha256sum "${SUITE_SOURCE}" >"${SOURCE_DIR}/source_sha256.txt"
  fi
  echo "[source] ${SUITE_SOURCE}"
  echo "[source-sha256] $(cut -d' ' -f1 "${SOURCE_DIR}/source_sha256.txt")"
}

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0
LAUNCH_INDEX=0

wait_for_global_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do
    sleep 2
  done
}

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

launch_one() {
  local phase_name="$1"
  local horizon="$2"
  local lr="$3"
  local run_seed="$4"
  local device="${DEVICES[$((LAUNCH_INDEX % ${#DEVICES[@]}))]}"
  local horizon_tag
  horizon_tag="$(printf '%03d' "${horizon}")"
  local label="${phase_name}__h${horizon_tag}__lr_${lr}__run_seed${run_seed}"
  local output="${OUTPUT_ROOT}/${phase_name}/${LOSS_MODE}/h${horizon_tag}/lr_${lr}/run_seed${run_seed}"
  local log="${LOG_DIR}/${label}.log"
  local cmd=(
    "${PYTHON_BIN}" train_prior_rollout.py
    -d "${CONFIG}"
    --stage1-checkpoint "${SUITE_SOURCE}"
    --source-origin "${STAGE1_CHECKPOINT}"
    --output-dir "${output}"
    --loss-mode "${LOSS_MODE}"
    --transition-position-weight "${TRANSITION_POSITION_WEIGHT}"
    --train-modules position_only
    --require-factorized-position-prior
    --require-single-horizon
    --validate-before-training
    --save-every-epoch
    --source-snapshot
    --fail-if-output-exists
    --disable-global-best
    --require-fresh-optimizer
    --rollout-horizons "${horizon}"
    --run-seed "${run_seed}"
    --lr "${lr}"
    --device "${device}"
    --num-epochs "${NUM_EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --max-train-batches "${MAX_TRAIN_BATCHES}"
    --max-validation-batches "${MAX_VALIDATION_BATCHES}"
    --latent-active-weight 0.0
    --latent-all-weight 1.0
  )

  echo "[launch] ${label} device=${device}"
  echo "[output] ${output}"
  echo "[log] ${log}"
  echo "[command] ${cmd[*]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    wait_for_global_slot
    wait_for_device "${device}"
    (
      cd "${REPO_DIR}"
      "${cmd[@]}" >"${log}" 2>&1
    ) &
    DEVICE_PIDS["${device}"]="$!"
    DEVICE_LABELS["${device}"]="${label}"
  fi
  LAUNCH_INDEX=$((LAUNCH_INDEX + 1))
}

launch_grid() {
  local phase_name="$1"
  shift
  local -a phase_horizons=("$1")
  shift
  local -a phase_lrs=("$1")
  shift
  local -a phase_seeds=("$1")
  local horizon
  local lr
  local run_seed
  IFS=',' read -r -a phase_horizons <<<"${phase_horizons[0]}"
  IFS=',' read -r -a phase_lrs <<<"${phase_lrs[0]}"
  IFS=',' read -r -a phase_seeds <<<"${phase_seeds[0]}"
  for horizon in "${phase_horizons[@]}"; do
    for lr in "${phase_lrs[@]}"; do
      for run_seed in "${phase_seeds[@]}"; do
        launch_one "${phase_name}" "${horizon}" "${lr}" "${run_seed}"
      done
    done
  done
}

csv_join() {
  local IFS=,
  echo "$*"
}

prepare_suite_source
mkdir -p "${LOG_DIR}"
cd "${REPO_DIR}"

if [[ "${PHASE}" == "pipeline-control" || "${PHASE}" == "all" ]]; then
  pipeline_horizons=(5 10 20 40)
  [[ "${HORIZONS_SET}" -eq 0 ]] || pipeline_horizons=("${HORIZONS[@]}")
  pipeline_seeds=(0)
  [[ "${SEEDS_SET}" -eq 0 ]] || pipeline_seeds=("${RUN_SEEDS[@]}")
  launch_grid \
    "pipeline_control" \
    "$(csv_join "${pipeline_horizons[@]}")" \
    "2e-4" \
    "$(csv_join "${pipeline_seeds[@]}")"
fi

if [[ "${PHASE}" == "learning-rate" || "${PHASE}" == "all" ]]; then
  lr_horizons=(5)
  [[ "${HORIZONS_SET}" -eq 0 ]] || lr_horizons=("${HORIZONS[@]}")
  lr_values=(2e-4 5e-5 2.5e-5 1e-5)
  [[ "${LRS_SET}" -eq 0 ]] || lr_values=("${LRS[@]}")
  lr_seeds=(0 1 2)
  [[ "${SEEDS_SET}" -eq 0 ]] || lr_seeds=("${RUN_SEEDS[@]}")
  launch_grid \
    "learning_rate" \
    "$(csv_join "${lr_horizons[@]}")" \
    "$(csv_join "${lr_values[@]}")" \
    "$(csv_join "${lr_seeds[@]}")"
fi

if [[ "${PHASE}" == "lr-expand" ]]; then
  expand_horizons=(10 20 40)
  [[ "${HORIZONS_SET}" -eq 0 ]] || expand_horizons=("${HORIZONS[@]}")
  expand_seeds=(0 1 2)
  [[ "${SEEDS_SET}" -eq 0 ]] || expand_seeds=("${RUN_SEEDS[@]}")
  launch_grid \
    "lr_expand" \
    "$(csv_join "${expand_horizons[@]}")" \
    "$(csv_join "${LRS[@]}")" \
    "$(csv_join "${expand_seeds[@]}")"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  for device in "${!DEVICE_PIDS[@]}"; do
    wait_for_device "${device}"
  done
fi
if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi

echo "[done] independent Stage-2 ablation phase=${PHASE}"
