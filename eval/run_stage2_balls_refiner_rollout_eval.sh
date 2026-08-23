#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON_BIN="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
TRAINING_ROOT="${REPO_DIR}/outputs/trajectory_refiner_ablation"
OUTPUT_ROOT="${REPO_DIR}/outputs/trajectory_refiner_rollout_eval_h100"
MODELS=(balls_native_delta stage2_native_delta)
MODES=(causal_one_shot bidirectional_one_shot)
HORIZONS=(5 8 10 12 15 20)
RUN_SEEDS=(0 1 2)
CHECKPOINT_KINDS=(epoch best)
DEVICES=(cuda:0)
JOBS=1
EVAL_HORIZON=100
MAX_EPISODES=""
SKIP_PERCEPTUAL=0
DRY_RUN=0

declare -A RUN_ROOTS=(
  [balls_native_delta]="${REPO_DIR}/outputs/matrix_a_g/balls"
  [stage2_native_delta]="${REPO_DIR}/outputs/matrix_a_g_stage2_balls_size1p5_vel1p5_dyn3/stage2_balls_size1p5_vel1p5_dyn3"
)
declare -A CELLS=(
  [balls_native_delta]="G_v4_warmstart_position_only_native_delta_prior"
  [stage2_native_delta]="G_v4_warmstart_scale_content_pair_bias_native_delta_prior"
)
declare -A COND_STEPS=([balls_native_delta]=10 [stage2_native_delta]=30)
declare -A N_ACTIVE=([balls_native_delta]=3 [stage2_native_delta]=3)
declare -A SLOT_MODES=([balls_native_delta]=direct [stage2_native_delta]=nms)
declare -A RADII=([balls_native_delta]=4.0 [stage2_native_delta]=7.767)
declare -A EXPECTED_EPISODES=([balls_native_delta]=200 [stage2_native_delta]=100)

usage() {
  cat <<'EOF'
Usage: eval/run_stage2_balls_refiner_rollout_eval.sh [options]

Options:
  --training-root PATH
  --output-root PATH
  --models NAME...
  --modes MODE...
  --horizons H...
  --run-seeds S...
  --checkpoint-kinds init|epoch|best|last ...  Default: epoch best
  --devices DEVICE...
  --jobs N
  --eval-horizon N       Default: 100
  --max-episodes N       Smoke-test subset.
  --skip-perceptual
  --dry-run
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models|--modes|--horizons|--run-seeds|--checkpoint-kinds|--devices)
      option="$1"; shift; values=()
      while [[ $# -gt 0 && "$1" != --* ]]; do values+=("$1"); shift; done
      case "${option}" in
        --models) MODELS=("${values[@]}") ;;
        --modes) MODES=("${values[@]}") ;;
        --horizons) HORIZONS=("${values[@]}") ;;
        --run-seeds) RUN_SEEDS=("${values[@]}") ;;
        --checkpoint-kinds) CHECKPOINT_KINDS=("${values[@]}") ;;
        --devices) DEVICES=("${values[@]}") ;;
      esac
      ;;
    --training-root) TRAINING_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --eval-horizon) EVAL_HORIZON="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --skip-perceptual) SKIP_PERCEPTUAL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; exit 2 ;;
  esac
done

if [[ "${JOBS}" -lt 1 || "${JOBS}" -gt "${#DEVICES[@]}" ]]; then
  echo "error: --jobs must be between 1 and device count" >&2
  exit 2
fi
TRAINING_ROOT="$(realpath -m "${TRAINING_ROOT}")"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0
INDEX=0

wait_for_device() {
  local device="$1" pid="${DEVICE_PIDS[$1]:-}"
  if [[ -n "${pid}" ]]; then
    if wait "${pid}"; then echo "[done] ${DEVICE_LABELS[$1]}"; else STATUS=1; echo "[failed] ${DEVICE_LABELS[$1]}" >&2; fi
    unset "DEVICE_PIDS[$1]" "DEVICE_LABELS[$1]"
  fi
}

launch_eval() {
  local model="$1" mode="$2" train_horizon="$3" seed="$4" kind="$5" checkpoint="$6"
  local device="${DEVICES[$((INDEX % ${#DEVICES[@]}))]}"
  local label="${model}__${mode}__train_h$(printf '%03d' "${train_horizon}")__seed${seed}__${kind}"
  local cmd=(
    env PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}"
    "${PYTHON_BIN}" eval/eval_refined_prior_rollout.py
    --run-root "${RUN_ROOTS[${model}]}"
    --cell "${CELLS[${model}]}"
    --stage stage1
    --prior-checkpoint best_lpips
    --refiner-checkpoint "${checkpoint}"
    --label "${label}"
    --horizon "${EVAL_HORIZON}"
    --cond-steps "${COND_STEPS[${model}]}"
    --expected-episodes "${EXPECTED_EPISODES[${model}]}"
    --batch-size 1
    --metric-batch-size 16
    --n-active "${N_ACTIVE[${model}]}"
    --slot-selection-mode "${SLOT_MODES[${model}]}"
    --radius-px "${RADII[${model}]}"
    --device "${device}"
    --output-dir "${OUTPUT_ROOT}"
  )
  [[ -z "${MAX_EPISODES}" ]] || cmd+=(--max-episodes "${MAX_EPISODES}")
  [[ "${SKIP_PERCEPTUAL}" -eq 0 ]] || cmd+=(--skip-perceptual)
  [[ "${DRY_RUN}" -eq 0 ]] || cmd+=(--dry-run)
  echo "[launch] ${label} device=${device}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then echo "[command] ${cmd[*]}"; INDEX=$((INDEX + 1)); return; fi
  [[ ! -e "${OUTPUT_ROOT}/${label}" ]] || { echo "error: refusing to overwrite ${OUTPUT_ROOT}/${label}" >&2; exit 1; }
  wait_for_device "${device}"
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do sleep 2; done
  (cd "${REPO_DIR}"; "${cmd[@]}" >"${LOG_DIR}/${label}.log" 2>&1) &
  DEVICE_PIDS["${device}"]="$!"
  DEVICE_LABELS["${device}"]="${label}"
  INDEX=$((INDEX + 1))
}

for model in "${MODELS[@]}"; do
  [[ -n "${RUN_ROOTS[${model}]:-}" ]] || { echo "error: unknown model ${model}" >&2; exit 2; }
  for mode in "${MODES[@]}"; do
    for horizon in "${HORIZONS[@]}"; do
      tag="h$(printf '%03d' "${horizon}")"
      for seed in "${RUN_SEEDS[@]}"; do
        run="${TRAINING_ROOT}/${model}/${mode}/${tag}/lr_1e-5/run_seed${seed}"
        for kind in "${CHECKPOINT_KINDS[@]}"; do
          case "${kind}" in
            epoch)
              for checkpoint in "${run}/saves/refiner_${tag}_epoch"*.pth; do
                [[ -f "${checkpoint}" ]] || { echo "error: no epoch checkpoints in ${run}" >&2; exit 1; }
                epoch_kind="$(basename "${checkpoint}" .pth | sed 's/^refiner_.*_//')"
                launch_eval "${model}" "${mode}" "${horizon}" "${seed}" "${epoch_kind}" "${checkpoint}"
              done
              ;;
            init|best|last)
              checkpoint="${run}/saves/refiner_${tag}_${kind}.pth"
              [[ -f "${checkpoint}" ]] || { echo "error: missing ${checkpoint}" >&2; exit 1; }
              launch_eval "${model}" "${mode}" "${horizon}" "${seed}" "${kind}" "${checkpoint}"
              ;;
            *) echo "error: unknown checkpoint kind ${kind}" >&2; exit 2 ;;
          esac
        done
      done
    done
  done
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  for device in "${!DEVICE_PIDS[@]}"; do wait_for_device "${device}"; done
fi
exit "${STATUS}"
