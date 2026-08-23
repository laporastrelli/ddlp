#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON_BIN="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
OUTPUT_ROOT="${REPO_DIR}/outputs/trajectory_refiner_ablation"
MODELS=(balls_native_delta stage2_native_delta)
MODES=(causal_one_shot bidirectional_one_shot)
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
DRY_RUN=0

declare -A CONFIGS=(
  [balls_native_delta]="${REPO_DIR}/outputs/matrix_a_g/balls/G_v4_warmstart_position_only_native_delta_prior/seed_0/stage1/hparams.json"
  [stage2_native_delta]="${REPO_DIR}/outputs/matrix_a_g_stage2_balls_size1p5_vel1p5_dyn3/stage2_balls_size1p5_vel1p5_dyn3/G_v4_warmstart_scale_content_pair_bias_native_delta_prior/seed_0/stage1/hparams.json"
)
declare -A CHECKPOINTS=(
  [balls_native_delta]="${REPO_DIR}/outputs/matrix_a_g/balls/G_v4_warmstart_position_only_native_delta_prior/seed_0/stage1/saves/stage1_native_best_lpips.pth"
  [stage2_native_delta]="${REPO_DIR}/outputs/matrix_a_g_stage2_balls_size1p5_vel1p5_dyn3/stage2_balls_size1p5_vel1p5_dyn3/G_v4_warmstart_scale_content_pair_bias_native_delta_prior/seed_0/stage1/saves/stage1_native_best_lpips.pth"
)
declare -A HASHES=(
  [balls_native_delta]="7b2aece1ce48bbb843d13177973c3445af4b5c7f943780ebaf2459671f333de3"
  [stage2_native_delta]="7f2360fe111a9fa60723a8dd272a714f870e87f44529bf4130feb86f5e8989c6"
)

usage() {
  cat <<'EOF'
Usage: experiments/run_stage2_balls_refiner_ablation.sh [options]

Options:
  --models NAME...       balls_native_delta stage2_native_delta
  --modes MODE...        causal_one_shot bidirectional_one_shot
  --horizons H...        Default: 5 8 10 12 15 20
  --run-seeds S...       Default: 0 1 2
  --devices DEVICE...    Devices used round-robin.
  --jobs N               Concurrent jobs; cannot exceed device count.
  --output-root PATH
  --lr VALUE             Default: 1e-5
  --num-epochs N         Default: 5
  --batch-size N         Default: 4
  --num-workers N        Default: 4
  --max-train-batches N  Default: 250
  --max-validation-batches N  Default: 20
  --clip-grad-norm X     Default: 1.0
  --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models|--modes|--horizons|--run-seeds|--devices)
      option="$1"
      shift
      values=()
      while [[ $# -gt 0 && "$1" != --* ]]; do values+=("$1"); shift; done
      case "${option}" in
        --models) MODELS=("${values[@]}") ;;
        --modes) MODES=("${values[@]}") ;;
        --horizons) HORIZONS=("${values[@]}") ;;
        --run-seeds) RUN_SEEDS=("${values[@]}") ;;
        --devices) DEVICES=("${values[@]}") ;;
      esac
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --max-train-batches) MAX_TRAIN_BATCHES="$2"; shift 2 ;;
    --max-validation-batches) MAX_VALIDATION_BATCHES="$2"; shift 2 ;;
    --clip-grad-norm) CLIP_GRAD_NORM="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#MODELS[@]} -eq 0 || ${#MODES[@]} -eq 0 || ${#HORIZONS[@]} -eq 0 \
      || ${#RUN_SEEDS[@]} -eq 0 || ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: matrix dimensions cannot be empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 || "${JOBS}" -gt "${#DEVICES[@]}" ]]; then
  echo "error: --jobs must be between 1 and the number of devices" >&2
  exit 2
fi
for model in "${MODELS[@]}"; do
  [[ -n "${CONFIGS[${model}]:-}" ]] || { echo "error: unknown model ${model}" >&2; exit 2; }
done
for mode in "${MODES[@]}"; do
  case "${mode}" in causal_one_shot|bidirectional_one_shot) ;; *) echo "error: unknown mode ${mode}" >&2; exit 2 ;; esac
done

OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
LOG_DIR="${OUTPUT_ROOT}/logs"
SOURCE_DIR="${OUTPUT_ROOT}/source"

snapshot_source() {
  local model="$1"
  local destination="${SOURCE_DIR}/${model}_stage1.pth"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[source] ${CHECKPOINTS[${model}]} -> ${destination}"
    return
  fi
  mkdir -p "${SOURCE_DIR}" "${LOG_DIR}"
  if [[ ! -f "${destination}" ]]; then
    cp --reflink=auto --preserve=timestamps "${CHECKPOINTS[${model}]}" "${destination}.tmp-$$"
    mv "${destination}.tmp-$$" "${destination}"
  fi
  actual="$(sha256sum "${destination}" | cut -d' ' -f1)"
  [[ "${actual}" == "${HASHES[${model}]}" ]] || {
    echo "error: source hash mismatch for ${model}: ${actual}" >&2
    exit 1
  }
  chmod 0444 "${destination}"
}

run_dir() {
  printf '%s/%s/%s/h%03d/lr_%s/run_seed%s' \
    "${OUTPUT_ROOT}" "$1" "$2" "$3" "${LR}" "$4"
}

for model in "${MODELS[@]}"; do snapshot_source "${model}"; done

expected=0
for model in "${MODELS[@]}"; do
  for mode in "${MODES[@]}"; do
    for horizon in "${HORIZONS[@]}"; do
      for seed in "${RUN_SEEDS[@]}"; do
        output="$(run_dir "${model}" "${mode}" "${horizon}" "${seed}")"
        [[ ! -e "${output}" ]] || { echo "error: refusing to reuse ${output}" >&2; exit 1; }
        expected=$((expected + 1))
      done
    done
  done
done
echo "[matrix] ${expected} runs"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${LOG_DIR}"
  manifest="${OUTPUT_ROOT}/training_matrix.tsv"
  printf 'model\tmode\thorizon\tlr\trun_seed\toutput_dir\n' >"${manifest}"
fi

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0
INDEX=0

wait_for_device() {
  local device="$1"
  local pid="${DEVICE_PIDS[${device}]:-}"
  if [[ -n "${pid}" ]]; then
    if wait "${pid}"; then echo "[done] ${DEVICE_LABELS[${device}]}"; else STATUS=1; echo "[failed] ${DEVICE_LABELS[${device}]}" >&2; fi
    unset "DEVICE_PIDS[${device}]" "DEVICE_LABELS[${device}]"
  fi
}

launch_one() {
  local model="$1" mode="$2" horizon="$3" seed="$4"
  local device="${DEVICES[$((INDEX % ${#DEVICES[@]}))]}"
  local output label log
  output="$(run_dir "${model}" "${mode}" "${horizon}" "${seed}")"
  label="${model}__${mode}__h$(printf '%03d' "${horizon}")__seed${seed}"
  log="${LOG_DIR}/${label}.log"
  local cmd=(
    env PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}"
    "${PYTHON_BIN}" train_trajectory_refiner.py
    --config "${CONFIGS[${model}]}"
    --prior-checkpoint "${SOURCE_DIR}/${model}_stage1.pth"
    --expected-prior-sha256 "${HASHES[${model}]}"
    --output-dir "${output}"
    --refiner-mode "${mode}"
    --refiner-horizon "${horizon}"
    --run-seed "${seed}"
    --device "${device}"
    --num-epochs "${NUM_EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --max-train-batches "${MAX_TRAIN_BATCHES}"
    --max-validation-batches "${MAX_VALIDATION_BATCHES}"
    --lr "${LR}"
    --clip-grad-norm "${CLIP_GRAD_NORM}"
    --fail-if-output-exists
  )
  echo "[launch] ${label} device=${device}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then echo "[command] ${cmd[*]}"; INDEX=$((INDEX + 1)); return; fi
  wait_for_device "${device}"
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do sleep 2; done
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${model}" "${mode}" "${horizon}" "${LR}" "${seed}" "${output}" >>"${manifest}"
  (cd "${REPO_DIR}"; "${cmd[@]}" >"${log}" 2>&1) &
  DEVICE_PIDS["${device}"]="$!"
  DEVICE_LABELS["${device}"]="${label}"
  INDEX=$((INDEX + 1))
}

for mode in "${MODES[@]}"; do
  for horizon in "${HORIZONS[@]}"; do
    for model in "${MODELS[@]}"; do
      for seed in "${RUN_SEEDS[@]}"; do launch_one "${model}" "${mode}" "${horizon}" "${seed}"; done
    done
  done
done
if [[ "${DRY_RUN}" -eq 0 ]]; then
  for device in "${!DEVICE_PIDS[@]}"; do wait_for_device "${device}"; done
fi
exit "${STATUS}"
