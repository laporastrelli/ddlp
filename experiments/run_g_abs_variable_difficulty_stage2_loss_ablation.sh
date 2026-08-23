#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON_BIN="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
CELL="G_v4_warmstart_position_only_native_delta_prior"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
CONFIG="${RUN_ROOT}/${CELL}/seed_0/stage1/hparams.json"
STAGE1_CHECKPOINT="${RUN_ROOT}/${CELL}/seed_0/stage1/saves/stage1_native_best_lpips.pth"
EXPECTED_SOURCE_SHA256="7b2aece1ce48bbb843d13177973c3445af4b5c7f943780ebaf2459671f333de3"
DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_TRAIN_H100"
OUTPUT_ROOT="${RUN_ROOT}/${CELL}/seed_0/stage2_variable_difficulty_loss_ablation"

DATASETS=(
  easy_structured
  controlled_medium_speed3_tilted
  structured_parallel_staggered
  controlled_parallel_staggered_50_70
)
LOSSES=(
  latent_position
  native_delta_norm
  native_delta_squared_norm
)
RUN_SEEDS=(0 1 2)
DEVICES=(cuda:0)
JOBS=1
HORIZONS=(5)
LR="1e-5"
NUM_EPOCHS=5
BATCH_SIZE=4
NUM_WORKERS=4
MAX_TRAIN_BATCHES=250
MAX_VALIDATION_BATCHES=20
CLIP_GRAD_NORM="1.0"
TRANSITION_POSITION_WEIGHT="0.1"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_g_abs_variable_difficulty_stage2_loss_ablation.sh [options]

Runs a dataset x horizon x 3-loss x 3-seed G absolute-position Stage-2 matrix.
Each job independently starts from the same immutable Stage-1 checkpoint.

Options:
  --devices cuda:0 cuda:1       Devices used round-robin.
  --jobs N                      Maximum concurrent jobs. Default: 1.
  --datasets NAME...            Override the four dataset keys.
  --losses MODE...              Override the three Stage-2 loss modes.
  --run-seeds N...              Default: 0 1 2.
  --data-root PATH
  --output-root PATH
  --config PATH
  --stage1-checkpoint PATH
  --expected-source-sha256 HASH
  --horizon N                   Run one horizon. Default: 5.
  --horizons N...               Run multiple independent horizons.
  --lr VALUE                    Default: 1e-5.
  --num-epochs N                Default: 5.
  --batch-size N                Default: 4.
  --num-workers N               Default: 4.
  --max-train-batches N         Default: 250.
  --max-validation-batches N    Default: 20.
  --clip-grad-norm VALUE        Default: 1.0.
  --transition-position-weight VALUE
  --dry-run
  -h, --help

The launcher refuses to reuse any run directory. Contact-event fields are
read only to report sampled-window diagnostics; they never enter the model.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        DEVICES+=("$1")
        shift
      done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --datasets)
      shift
      DATASETS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        DATASETS+=("$1")
        shift
      done
      ;;
    --losses)
      shift
      LOSSES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        LOSSES+=("$1")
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
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --stage1-checkpoint) STAGE1_CHECKPOINT="$2"; shift 2 ;;
    --expected-source-sha256) EXPECTED_SOURCE_SHA256="$2"; shift 2 ;;
    --horizon) HORIZONS=("$2"); shift 2 ;;
    --horizons)
      shift
      HORIZONS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        HORIZONS+=("$1")
        shift
      done
      ;;
    --lr) LR="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --max-train-batches) MAX_TRAIN_BATCHES="$2"; shift 2 ;;
    --max-validation-batches) MAX_VALIDATION_BATCHES="$2"; shift 2 ;;
    --clip-grad-norm) CLIP_GRAD_NORM="$2"; shift 2 ;;
    --transition-position-weight)
      TRANSITION_POSITION_WEIGHT="$2"
      shift 2
      ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 || ${#DATASETS[@]} -eq 0 \
      || ${#LOSSES[@]} -eq 0 || ${#RUN_SEEDS[@]} -eq 0 \
      || ${#HORIZONS[@]} -eq 0 ]]; then
  echo "error: devices and matrix dimensions must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 || "${JOBS}" -gt "${#DEVICES[@]}" ]]; then
  echo "error: --jobs must be between 1 and the number of devices" >&2
  exit 2
fi
if [[ ! -f "${CONFIG}" || ! -f "${STAGE1_CHECKPOINT}" ]]; then
  echo "error: missing config or Stage-1 checkpoint" >&2
  exit 1
fi
for loss in "${LOSSES[@]}"; do
  case "${loss}" in
    latent_position|native_delta_norm|native_delta_squared_norm|free_collision_velocity_norm|free_collision_velocity_squared_norm) ;;
    *) echo "error: unsupported loss ${loss}" >&2; exit 2 ;;
  esac
done
for horizon in "${HORIZONS[@]}"; do
  if [[ ! "${horizon}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: invalid horizon ${horizon}" >&2
    exit 2
  fi
done
for dataset in "${DATASETS[@]}"; do
  dataset_root="${DATA_ROOT}/${dataset}"
  if [[ ! -f "${dataset_root}/train.hdf5" \
        || ! -f "${dataset_root}/val.hdf5" ]]; then
    echo "error: ${dataset_root} must contain train.hdf5 and val.hdf5" >&2
    exit 1
  fi
done

CONFIG="$(realpath "${CONFIG}")"
STAGE1_CHECKPOINT="$(realpath "${STAGE1_CHECKPOINT}")"
DATA_ROOT="$(realpath "${DATA_ROOT}")"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
SOURCE_DIR="${OUTPUT_ROOT}/source"
SUITE_SOURCE="${SOURCE_DIR}/source_stage1.pth"
LOG_DIR="${OUTPUT_ROOT}/logs"

run_dir() {
  local dataset="$1"
  local loss="$2"
  local seed="$3"
  local horizon="$4"
  printf '%s/%s/%s/h%03d/lr_%s/run_seed%s' \
    "${OUTPUT_ROOT}" "${dataset}" "${loss}" "${horizon}" "${LR}" "${seed}"
}

expected_runs=0
for loss in "${LOSSES[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for horizon in "${HORIZONS[@]}"; do
      for seed in "${RUN_SEEDS[@]}"; do
        output="$(run_dir "${dataset}" "${loss}" "${seed}" "${horizon}")"
        if [[ -e "${output}" ]]; then
          echo "error: refusing to reuse existing run directory ${output}" >&2
          exit 1
        fi
        expected_runs=$((expected_runs + 1))
      done
    done
  done
done

prepare_suite_source() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[source] would snapshot ${STAGE1_CHECKPOINT} -> ${SUITE_SOURCE}"
    return
  fi
  mkdir -p "${SOURCE_DIR}" "${LOG_DIR}"
  if [[ ! -f "${SUITE_SOURCE}" ]]; then
    temporary="${SUITE_SOURCE}.tmp-$$"
    cp --reflink=auto --preserve=timestamps "${STAGE1_CHECKPOINT}" "${temporary}"
    mv "${temporary}" "${SUITE_SOURCE}"
  fi
  actual_sha="$(sha256sum "${SUITE_SOURCE}" | cut -d' ' -f1)"
  if [[ "${actual_sha}" != "${EXPECTED_SOURCE_SHA256}" ]]; then
    echo "error: source SHA-256 ${actual_sha} does not match expected ${EXPECTED_SOURCE_SHA256}" >&2
    exit 1
  fi
  printf '%s\n' "${STAGE1_CHECKPOINT}" >"${SOURCE_DIR}/source_original_path.txt"
  printf '%s  %s\n' "${actual_sha}" "${SUITE_SOURCE}" >"${SOURCE_DIR}/source_sha256.txt"
  chmod 0444 "${SUITE_SOURCE}"
  echo "[source] ${SUITE_SOURCE}"
  echo "[source-sha256] ${actual_sha}"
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
  local dataset="$1"
  local loss="$2"
  local seed="$3"
  local horizon="$4"
  local device="${DEVICES[$((LAUNCH_INDEX % ${#DEVICES[@]}))]}"
  local label="${dataset}__${loss}__h$(printf '%03d' "${horizon}")__seed${seed}"
  local output
  output="$(run_dir "${dataset}" "${loss}" "${seed}" "${horizon}")"
  local log="${LOG_DIR}/${label}.log"
  local cmd=(
    env PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}"
    "${PYTHON_BIN}" train_prior_rollout.py
    -d "${CONFIG}"
    --dataset-root "${DATA_ROOT}/${dataset}"
    --stage1-checkpoint "${SUITE_SOURCE}"
    --source-origin "${STAGE1_CHECKPOINT}"
    --output-dir "${output}"
    --loss-mode "${loss}"
    --transition-position-weight "${TRANSITION_POSITION_WEIGHT}"
    --train-modules position_only
    --require-factorized-position-prior
    --require-single-horizon
    --validate-before-training
    --save-every-epoch
    --fail-if-output-exists
    --disable-global-best
    --require-fresh-optimizer
    --log-contact-windows
    --rollout-horizons "${horizon}"
    --run-seed "${seed}"
    --lr "${LR}"
    --clip-grad-norm "${CLIP_GRAD_NORM}"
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

prepare_suite_source
if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${LOG_DIR}"
  manifest="${OUTPUT_ROOT}/training_matrix.tsv"
  printf 'dataset\tloss\thorizon\tlr\trun_seed\tdataset_root\toutput_dir\n' \
    >"${manifest}"
  for loss in "${LOSSES[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      for horizon in "${HORIZONS[@]}"; do
        for seed in "${RUN_SEEDS[@]}"; do
          printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${dataset}" "${loss}" "${horizon}" "${LR}" "${seed}" \
            "${DATA_ROOT}/${dataset}" \
            "$(run_dir "${dataset}" "${loss}" "${seed}" "${horizon}")" \
            >>"${manifest}"
        done
      done
    done
  done
fi
echo "[matrix] ${expected_runs} runs"
for loss in "${LOSSES[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for horizon in "${HORIZONS[@]}"; do
      for seed in "${RUN_SEEDS[@]}"; do
        launch_one "${dataset}" "${loss}" "${seed}" "${horizon}"
      done
    done
  done
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    for device in "${!DEVICE_PIDS[@]}"; do
      wait_for_device "${device}"
    done
    if [[ "${STATUS}" -ne 0 ]]; then
      exit "${STATUS}"
    fi
  fi
  echo "[phase-done] ${loss}"
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  for device in "${!DEVICE_PIDS[@]}"; do
    wait_for_device "${device}"
  done
fi
if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi
echo "[done] variable-difficulty Stage-2 loss matrix"
