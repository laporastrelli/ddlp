#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON_BIN="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"

CONFIG=""
STAGE1_CHECKPOINT=""
EXPECTED_SOURCE_SHA256=""
DATASET_ROOT="${REPO_DIR}/data/stage2_balls_size1p5_vel1p5_dyn3_hdf5"
OUTPUT_ROOT=""
LOSSES=()
HORIZONS=(5 8 10 12 15 20)
RUN_SEEDS=(0 1 2)
DEVICES=(cuda:0)
JOBS=1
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
  experiments/run_stage2_balls_prior_finetune_ablation.sh [options]

Runs independent prior-only finetuning jobs on one Stage-2 balls dataset.
Iteration order is strictly horizon -> loss -> seed. Every loss/seed group is
drained before the next loss, and every horizon is drained before the next one.

Required:
  --config PATH
  --stage1-checkpoint PATH
  --expected-source-sha256 HASH
  --output-root PATH
  --losses MODE...

Options:
  --dataset-root PATH           Directory containing train.hdf5 and val.hdf5.
  --horizons N...               Default: 5 8 10 12 15 20.
  --run-seeds N...              Default: 0 1 2.
  --devices DEVICE...           Default: cuda:0.
  --jobs N                      Maximum concurrent jobs.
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
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --stage1-checkpoint) STAGE1_CHECKPOINT="$2"; shift 2 ;;
    --expected-source-sha256) EXPECTED_SOURCE_SHA256="$2"; shift 2 ;;
    --dataset-root) DATASET_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --losses)
      shift
      LOSSES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do LOSSES+=("$1"); shift; done
      ;;
    --horizons)
      shift
      HORIZONS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do HORIZONS+=("$1"); shift; done
      ;;
    --run-seeds)
      shift
      RUN_SEEDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do RUN_SEEDS+=("$1"); shift; done
      ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --max-train-batches) MAX_TRAIN_BATCHES="$2"; shift 2 ;;
    --max-validation-batches) MAX_VALIDATION_BATCHES="$2"; shift 2 ;;
    --clip-grad-norm) CLIP_GRAD_NORM="$2"; shift 2 ;;
    --transition-position-weight) TRANSITION_POSITION_WEIGHT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${CONFIG}" || -z "${STAGE1_CHECKPOINT}" \
      || -z "${EXPECTED_SOURCE_SHA256}" || -z "${OUTPUT_ROOT}" \
      || ${#LOSSES[@]} -eq 0 || ${#HORIZONS[@]} -eq 0 \
      || ${#RUN_SEEDS[@]} -eq 0 || ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: required paths and matrix dimensions must be non-empty" >&2
  usage >&2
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
if [[ ! -f "${DATASET_ROOT}/train.hdf5" \
      || ! -f "${DATASET_ROOT}/val.hdf5" ]]; then
  echo "error: ${DATASET_ROOT} must contain train.hdf5 and val.hdf5" >&2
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

CONFIG="$(realpath "${CONFIG}")"
STAGE1_CHECKPOINT="$(realpath "${STAGE1_CHECKPOINT}")"
DATASET_ROOT="$(realpath "${DATASET_ROOT}")"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
SOURCE_DIR="${OUTPUT_ROOT}/source"
SUITE_SOURCE="${SOURCE_DIR}/source_stage1.pth"
LOG_DIR="${OUTPUT_ROOT}/logs"

run_dir() {
  local loss="$1"
  local horizon="$2"
  local seed="$3"
  printf '%s/%s/h%03d/lr_%s/run_seed%s' \
    "${OUTPUT_ROOT}" "${loss}" "${horizon}" "${LR}" "${seed}"
}

expected_runs=0
for horizon in "${HORIZONS[@]}"; do
  for loss in "${LOSSES[@]}"; do
    for seed in "${RUN_SEEDS[@]}"; do
      output="$(run_dir "${loss}" "${horizon}" "${seed}")"
      if [[ -e "${output}" ]]; then
        echo "error: refusing to reuse existing run directory ${output}" >&2
        exit 1
      fi
      expected_runs=$((expected_runs + 1))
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
    local temporary="${SUITE_SOURCE}.tmp-$$"
    cp --reflink=auto --preserve=timestamps "${STAGE1_CHECKPOINT}" "${temporary}"
    mv "${temporary}" "${SUITE_SOURCE}"
  fi
  local actual_sha
  actual_sha="$(sha256sum "${SUITE_SOURCE}" | cut -d' ' -f1)"
  if [[ "${actual_sha}" != "${EXPECTED_SOURCE_SHA256}" ]]; then
    echo "error: source SHA-256 ${actual_sha} does not match expected ${EXPECTED_SOURCE_SHA256}" >&2
    exit 1
  fi
  printf '%s\n' "${STAGE1_CHECKPOINT}" >"${SOURCE_DIR}/source_original_path.txt"
  printf '%s  %s\n' "${actual_sha}" "${SUITE_SOURCE}" >"${SOURCE_DIR}/source_sha256.txt"
  printf '%s\n' "${DATASET_ROOT}" >"${SOURCE_DIR}/dataset_root.txt"
  chmod 0444 "${SUITE_SOURCE}"
  echo "[source] ${SUITE_SOURCE}"
  echo "[source-sha256] ${actual_sha}"
  echo "[dataset] ${DATASET_ROOT}"
}

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0
LAUNCH_INDEX=0

wait_for_global_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do sleep 2; done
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

drain_jobs() {
  local device
  for device in "${!DEVICE_PIDS[@]}"; do wait_for_device "${device}"; done
  if [[ "${STATUS}" -ne 0 ]]; then exit "${STATUS}"; fi
}

launch_one() {
  local loss="$1"
  local horizon="$2"
  local seed="$3"
  local device="${DEVICES[$((LAUNCH_INDEX % ${#DEVICES[@]}))]}"
  local label="${loss}__h$(printf '%03d' "${horizon}")__seed${seed}"
  local output="$(run_dir "${loss}" "${horizon}" "${seed}")"
  local log="${LOG_DIR}/${label}.log"
  local cmd=(
    env PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}"
    "${PYTHON_BIN}" train_prior_rollout.py
    -d "${CONFIG}"
    --dataset-root "${DATASET_ROOT}"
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
    (cd "${REPO_DIR}"; "${cmd[@]}" >"${log}" 2>&1) &
    DEVICE_PIDS["${device}"]="$!"
    DEVICE_LABELS["${device}"]="${label}"
  fi
  LAUNCH_INDEX=$((LAUNCH_INDEX + 1))
}

prepare_suite_source
if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${LOG_DIR}"
  manifest="${OUTPUT_ROOT}/training_matrix.tsv"
  printf 'horizon\tloss\tlr\trun_seed\tdataset_root\toutput_dir\n' >"${manifest}"
  for horizon in "${HORIZONS[@]}"; do
    for loss in "${LOSSES[@]}"; do
      for seed in "${RUN_SEEDS[@]}"; do
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
          "${horizon}" "${loss}" "${LR}" "${seed}" "${DATASET_ROOT}" \
          "$(run_dir "${loss}" "${horizon}" "${seed}")" >>"${manifest}"
      done
    done
  done
fi

echo "[matrix] ${expected_runs} runs"
for horizon in "${HORIZONS[@]}"; do
  echo "[horizon-start] ${horizon}"
  for loss in "${LOSSES[@]}"; do
    for seed in "${RUN_SEEDS[@]}"; do
      launch_one "${loss}" "${horizon}" "${seed}"
    done
    if [[ "${DRY_RUN}" -eq 0 ]]; then drain_jobs; fi
    echo "[loss-done] h${horizon} ${loss}"
  done
  if [[ "${DRY_RUN}" -eq 0 ]]; then drain_jobs; fi
  echo "[horizon-done] ${horizon}"
done

if [[ "${DRY_RUN}" -eq 0 ]]; then drain_jobs; fi
echo "[done] Stage-2 balls prior finetuning matrix"
