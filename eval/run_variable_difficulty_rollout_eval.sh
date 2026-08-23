#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
export PYTHONNOUSERSITE=1

RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
OUTPUT_ROOT="${RUN_ROOT}/rollout_eval_variable_difficulty"
GENERATED_DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
ORIGINAL_DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION"
ALL_CELLS=(A B G_v4_warmstart G_v4_warmstart_position_only_native_delta_prior)
SUPPORTED_CELLS=("${ALL_CELLS[@]}" A_warmstart)
EVAL_CELLS=("${ALL_CELLS[@]}")
GENERATED_COHORTS=(
  easy_structured
  structured_parallel_staggered
  structured_crossing_collision_free
  generated_not_delayed_le10
  controlled_medium_speed3_tilted
  controlled_parallel_staggered_50_70
  controlled_crossing_50_70
  generated_delayed_11_20
)
EVAL_COHORTS=("${GENERATED_COHORTS[@]}")
DEVICES=(cuda:0)
JOBS=1
BATCH_SIZE=1
METRIC_BATCH_SIZE=16
BOOTSTRAP_SAMPLES=2000
G_CHECKPOINT="${RUN_ROOT}/G_v4_warmstart/seed_0/stage1/saves/stage1_native_best_lpips.pth"
G_LOADED_EPOCH=73
G_REFERENCE_EPOCH=73
G_ABS_CHECKPOINT="${RUN_ROOT}/G_v4_warmstart_position_only_native_delta_prior/seed_0/stage1/saves/stage1_native_best_lpips.pth"
G_ABS_LOADED_EPOCH=65
G_ABS_REFERENCE_EPOCH=65
A_WARMSTART_RUN_ROOT="${REPO_DIR}/outputs/gpucluster2/matrix_ab_ae_warmstart_2x4/balls/balls_k3_best"
A_WARMSTART_CHECKPOINT="${A_WARMSTART_RUN_ROOT}/A_warmstart/seed_0/stage1/saves/stage1_native_best_lpips.pth"
A_WARMSTART_LOADED_EPOCH=57
A_WARMSTART_REFERENCE_EPOCH=57
MAX_EPISODES=""
SKIP_PERCEPTUAL=0
OVERWRITE=0
SUMMARY_AFTER=1
DRY_RUN=0
COMMON_H100_UPDATED=0
GENERATED_HORIZON_OVERRIDE=""
RUN_ORIGINAL_TEST=1

usage() {
  cat <<'EOF'
Usage: eval/run_variable_difficulty_rollout_eval.sh [options]

Evaluates fixed Stage-1 best-LPIPS checkpoints A, B, G, and G absolute
position on generated 960-frame collision-difficulty datasets and the
original 100-frame test set. The original result is split after inference
into first-collision cohorts 1-10 (160 episodes) and 11-30 (40 episodes).

Options:
  --cells CELL [CELL ...]  Evaluate only these cells; A_warmstart is supported.
                           Default: the original four cells.
  --cohorts NAME [NAME ...]
                           Evaluate only these generated cohorts.
  --generated-horizon N    Generated-dataset horizon: 100 or 960.
                           Default: 960.
  --generated-only         Do not evaluate or regenerate original-test outputs.
  --devices cuda:0 cuda:2   Devices used round-robin. Default: cuda:0
  --jobs N                  Maximum concurrent evaluations. Default: 1
  --batch-size N            Rollout batch size. Default: 1
  --metric-batch-size N     SSIM/LPIPS batch size. Default: 16
  --bootstrap-samples N     Cross-difficulty bootstrap replicates. Default: 2000
  --g-checkpoint PATH       Stage-1 G checkpoint override.
  --g-loaded-epoch N        Epoch field expected in --g-checkpoint. Default: 73
  --g-reference-epoch N     Scientific G source epoch. Default: 73
  --g-abs-checkpoint PATH   G absolute-position checkpoint override.
  --g-abs-loaded-epoch N    Expected checkpoint epoch. Default: 65
  --g-abs-reference-epoch N Scientific source epoch. Default: 65
  --a-warmstart-run-root DIR
                           Parent containing A_warmstart/seed_0/stage1.
  --a-warmstart-checkpoint PATH
                           A-warmstart Stage-1 checkpoint override.
  --a-warmstart-loaded-epoch N
                           Expected checkpoint epoch. Default: 57
  --a-warmstart-reference-epoch N
                           Scientific source epoch. Default: 57
  --max-episodes N          Debug-only episode cap (disables final summary).
  --output-root DIR         Evaluation output root.
  --common-h100-updated     Evaluate selected G for 100 frames in a separate
                           subtree and write generated-only updated plots.
  --skip-perceptual         Skip SSIM and LPIPS.
  --overwrite               Recompute completed cell/dataset results.
  --no-summary              Skip comparison plots and cross-difficulty summary.
  --dry-run                 Print commands without executing inference.
  -h, --help                Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --cells)
      shift
      EVAL_CELLS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do EVAL_CELLS+=("$1"); shift; done
      ;;
    --cohorts)
      shift
      EVAL_COHORTS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do EVAL_COHORTS+=("$1"); shift; done
      ;;
    --generated-horizon) GENERATED_HORIZON_OVERRIDE="$2"; shift 2 ;;
    --generated-only) RUN_ORIGINAL_TEST=0; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --metric-batch-size) METRIC_BATCH_SIZE="$2"; shift 2 ;;
    --bootstrap-samples) BOOTSTRAP_SAMPLES="$2"; shift 2 ;;
    --g-checkpoint) G_CHECKPOINT="$2"; shift 2 ;;
    --g-loaded-epoch) G_LOADED_EPOCH="$2"; shift 2 ;;
    --g-reference-epoch) G_REFERENCE_EPOCH="$2"; shift 2 ;;
    --g-abs-checkpoint) G_ABS_CHECKPOINT="$2"; shift 2 ;;
    --g-abs-loaded-epoch) G_ABS_LOADED_EPOCH="$2"; shift 2 ;;
    --g-abs-reference-epoch) G_ABS_REFERENCE_EPOCH="$2"; shift 2 ;;
    --a-warmstart-run-root) A_WARMSTART_RUN_ROOT="$2"; shift 2 ;;
    --a-warmstart-checkpoint) A_WARMSTART_CHECKPOINT="$2"; shift 2 ;;
    --a-warmstart-loaded-epoch) A_WARMSTART_LOADED_EPOCH="$2"; shift 2 ;;
    --a-warmstart-reference-epoch) A_WARMSTART_REFERENCE_EPOCH="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --generated-data-root) GENERATED_DATA_ROOT="$2"; shift 2 ;;
    --original-data-root) ORIGINAL_DATA_ROOT="$2"; shift 2 ;;
    --common-h100-updated) COMMON_H100_UPDATED=1; shift ;;
    --skip-perceptual) SKIP_PERCEPTUAL=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --no-summary) SUMMARY_AFTER=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 || ${#EVAL_CELLS[@]} -eq 0 || ${#EVAL_COHORTS[@]} -eq 0 || "${JOBS}" -lt 1 ]]; then
  echo "error: --devices/--cells/--cohorts must be non-empty and --jobs must be >= 1" >&2
  exit 2
fi
for cell in "${EVAL_CELLS[@]}"; do
  case " ${SUPPORTED_CELLS[*]} " in
    *" ${cell} "*) ;;
    *) echo "error: unsupported cell: ${cell}" >&2; exit 2 ;;
  esac
done
for cohort in "${EVAL_COHORTS[@]}"; do
  case " ${GENERATED_COHORTS[*]} " in
    *" ${cohort} "*) ;;
    *) echo "error: unsupported cohort: ${cohort}" >&2; exit 2 ;;
  esac
done
if [[ -n "${GENERATED_HORIZON_OVERRIDE}" && "${GENERATED_HORIZON_OVERRIDE}" != "100" && "${GENERATED_HORIZON_OVERRIDE}" != "960" ]]; then
  echo "error: --generated-horizon must be 100 or 960" >&2
  exit 2
fi
if [[ "${COMMON_H100_UPDATED}" -eq 1 ]]; then
  if [[ ${#EVAL_CELLS[@]} -ne 1 || "${EVAL_CELLS[0]}" != "G_v4_warmstart" ]]; then
    echo "error: --common-h100-updated requires --cells G_v4_warmstart" >&2
    exit 2
  fi
  if [[ -n "${GENERATED_HORIZON_OVERRIDE}" ]]; then
    echo "error: --common-h100-updated cannot be combined with --generated-horizon" >&2
    exit 2
  fi
fi
if [[ -n "${MAX_EPISODES}" && "${SUMMARY_AFTER}" -eq 1 ]]; then
  echo "[info] --max-episodes is a debug run; disabling final summary"
  SUMMARY_AFTER=0
fi

mkdir -p "${MPLCONFIGDIR}" "${OUTPUT_ROOT}/logs"
OUTPUT_ROOT="$(realpath "${OUTPUT_ROOT}")"
GENERATED_DATA_ROOT="$(realpath "${GENERATED_DATA_ROOT}")"
ORIGINAL_DATA_ROOT="$(realpath "${ORIGINAL_DATA_ROOT}")"
RUN_ROOT="$(realpath "${RUN_ROOT}")"
A_WARMSTART_RUN_ROOT="$(realpath "${A_WARMSTART_RUN_ROOT}")"
cd "${REPO_DIR}"

normalize_checkpoint_path() {
  local checkpoint="$1"
  if [[ "${checkpoint}" == */* && "${checkpoint}" != /* ]]; then
    realpath "${checkpoint}"
  else
    printf '%s\n' "${checkpoint}"
  fi
}

G_CHECKPOINT="$(normalize_checkpoint_path "${G_CHECKPOINT}")"
G_ABS_CHECKPOINT="$(normalize_checkpoint_path "${G_ABS_CHECKPOINT}")"
A_WARMSTART_CHECKPOINT="$(normalize_checkpoint_path "${A_WARMSTART_CHECKPOINT}")"

echo "[info] output=${OUTPUT_ROOT}"
echo "[info] generated datasets=${GENERATED_DATA_ROOT}"
echo "[info] original dataset=${ORIGINAL_DATA_ROOT}"
echo "[info] devices=${DEVICES[*]} jobs=${JOBS}"

if [[ "${DRY_RUN}" -eq 0 && "${RUN_ORIGINAL_TEST}" -eq 1 ]]; then
  "${PYTHON_BIN}" eval/create_balls_collision_cohort_manifests.py \
    --dataset-root "${ORIGINAL_DATA_ROOT}" \
    --split test \
    --output-dir "${OUTPUT_ROOT}/original_test_h100/cohorts" \
    --overwrite
else
  if [[ "${RUN_ORIGINAL_TEST}" -eq 1 ]]; then
    echo "[dry-run] create original-test collision sidecar and 160/40 manifests"
  fi
fi

device_for_index() {
  local index="$1"
  echo "${DEVICES[$((index % ${#DEVICES[@]}))]}"
}

slot_mode_for_cell() {
  case "$1" in
    A|B) echo nms ;;
    *) echo direct ;;
  esac
}

run_root_for_cell() {
  case "$1" in
    A_warmstart) echo "${A_WARMSTART_RUN_ROOT}" ;;
    *) echo "${RUN_ROOT}" ;;
  esac
}

checkpoint_for_cell() {
  case "$1" in
    G_v4_warmstart) echo "${G_CHECKPOINT}" ;;
    G_v4_warmstart_position_only_native_delta_prior) echo "${G_ABS_CHECKPOINT}" ;;
    A_warmstart) echo "${A_WARMSTART_CHECKPOINT}" ;;
    *) echo best_lpips ;;
  esac
}

loaded_epoch_for_cell() {
  case "$1" in
    A) echo 27 ;;
    B) echo 48 ;;
    G_v4_warmstart) echo "${G_LOADED_EPOCH}" ;;
    G_v4_warmstart_position_only_native_delta_prior) echo "${G_ABS_LOADED_EPOCH}" ;;
    A_warmstart) echo "${A_WARMSTART_LOADED_EPOCH}" ;;
    *) echo "error: no expected epoch for $1" >&2; return 2 ;;
  esac
}

reference_epoch_for_cell() {
  case "$1" in
    A) echo 27 ;;
    B) echo 48 ;;
    G_v4_warmstart) echo "${G_REFERENCE_EPOCH}" ;;
    G_v4_warmstart_position_only_native_delta_prior) echo "${G_ABS_REFERENCE_EPOCH}" ;;
    A_warmstart) echo "${A_WARMSTART_REFERENCE_EPOCH}" ;;
    *) echo "error: no reference epoch for $1" >&2; return 2 ;;
  esac
}

wait_for_job_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do sleep 5; done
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

run_eval() {
  local cohort="$1"
  local cell="$2"
  local dataset_root="$3"
  local horizon="$4"
  local expected_episodes="$5"
  local output_dir="$6"
  local device="$7"
  local slot_mode
  slot_mode="$(slot_mode_for_cell "${cell}")"
  local cell_run_root
  cell_run_root="$(run_root_for_cell "${cell}")"
  local checkpoint
  checkpoint="$(checkpoint_for_cell "${cell}")"
  local loaded_epoch
  loaded_epoch="$(loaded_epoch_for_cell "${cell}")"
  local reference_epoch
  reference_epoch="$(reference_epoch_for_cell "${cell}")"
  local summary="${output_dir}/${cell}/rollout_eval_summary.json"
  local label="${cohort}_h${horizon}__${cell}"
  local log="${OUTPUT_ROOT}/logs/${label}.log"

  if [[ "${OVERWRITE}" -ne 1 && -f "${summary}" ]]; then
    echo "[skip] ${label}"
    return 0
  fi
  mkdir -p "${output_dir}"
  cmd=(
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py
    --repo-dir "${REPO_DIR}"
    --run-root "${cell_run_root}"
    --cells "${cell}"
    --stage stage1
    --checkpoint "${checkpoint}"
    --expected-loaded-checkpoint-epoch "${loaded_epoch}"
    --checkpoint-reference-epoch "${reference_epoch}"
    --dataset-root "${dataset_root}"
    --split test
    --horizon "${horizon}"
    --expected-episodes "${expected_episodes}"
    --cond-steps 10
    --batch-size "${BATCH_SIZE}"
    --metric-batch-size "${METRIC_BATCH_SIZE}"
    --n-active 3
    --slot-selection-mode "${slot_mode}"
    --slot-nms-distance-px 8.0
    --device "${device}"
    --output-dir "${output_dir}"
    --stream-supervised-frame-metrics
    --save-supervised-episode-metrics
    --save-lite-arrays
    --no-save-arrays
    --skip-root-summary
  )
  if [[ "${cohort}" != "original_test" ]]; then
    cmd+=(--dataset-manifest "${GENERATED_DATA_ROOT}/variable_difficulty_manifest.json")
  fi
  case "${cell}" in
    G_v4_warmstart)
      cmd+=(--checkpoint-provenance "current Stage-1 best-LPIPS checkpoint at epoch ${G_REFERENCE_EPOCH}")
      ;;
    G_v4_warmstart_position_only_native_delta_prior)
      cmd+=(--checkpoint-provenance "surviving Stage-1 best-LPIPS checkpoint; the epoch-30 file used in the historical comparison was overwritten and the current gated default is epoch ${G_ABS_REFERENCE_EPOCH}")
      ;;
    A_warmstart)
      cmd+=(--checkpoint-provenance "K=3 A-style all-attribute prior warmstarted from the controlled framewise-attribute autoencoder; Stage-1 best-LPIPS checkpoint at epoch ${A_WARMSTART_REFERENCE_EPOCH}")
      ;;
    *)
      cmd+=(--checkpoint-provenance "fixed Stage-1 best-LPIPS checkpoint used by the referenced A/B comparison")
      ;;
  esac
  if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then cmd+=(--skip-perceptual); fi
  if [[ -n "${MAX_EPISODES}" ]]; then cmd+=(--max-episodes "${MAX_EPISODES}"); fi

  echo "[eval] ${label} device=${device} horizon=${horizon} slot=${slot_mode}"
  echo "[log] ${log}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[command]'; printf ' %q' "${cmd[@]}"; printf '\n'
  else
    "${cmd[@]}" >"${log}" 2>&1
  fi
}

TASK_INDEX=0
if [[ "${COMMON_H100_UPDATED}" -eq 1 ]]; then
  GENERATED_HORIZON=100
  GENERATED_OUTPUT_ROOT="${OUTPUT_ROOT}/common_h100_updated/evaluations/generated_h100"
  ORIGINAL_OUTPUT_ROOT="${OUTPUT_ROOT}/common_h100_updated/evaluations/original_test_h100"
elif [[ -n "${GENERATED_HORIZON_OVERRIDE}" ]]; then
  GENERATED_HORIZON="${GENERATED_HORIZON_OVERRIDE}"
  GENERATED_OUTPUT_ROOT="${OUTPUT_ROOT}/generated_h${GENERATED_HORIZON}"
  ORIGINAL_OUTPUT_ROOT="${OUTPUT_ROOT}/original_test_h100"
else
  GENERATED_HORIZON=960
  GENERATED_OUTPUT_ROOT="${OUTPUT_ROOT}/generated_h960"
  ORIGINAL_OUTPUT_ROOT="${OUTPUT_ROOT}/original_test_h100"
fi
for cohort in "${EVAL_COHORTS[@]}"; do
  for cell in "${EVAL_CELLS[@]}"; do
    device="$(device_for_index "${TASK_INDEX}")"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      run_eval \
        "${cohort}" "${cell}" "${GENERATED_DATA_ROOT}/${cohort}" \
        "${GENERATED_HORIZON}" 100 "${GENERATED_OUTPUT_ROOT}/${cohort}" "${device}"
    else
      wait_for_job_slot
      wait_for_device "${device}"
      run_eval \
        "${cohort}" \
        "${cell}" \
        "${GENERATED_DATA_ROOT}/${cohort}" \
        "${GENERATED_HORIZON}" \
        100 \
        "${GENERATED_OUTPUT_ROOT}/${cohort}" \
        "${device}" &
      DEVICE_PIDS["${device}"]="$!"
      DEVICE_LABELS["${device}"]="${cohort}/${cell}"
    fi
    TASK_INDEX=$((TASK_INDEX + 1))
  done
done

if [[ "${RUN_ORIGINAL_TEST}" -eq 1 ]]; then
for cell in "${EVAL_CELLS[@]}"; do
  device="$(device_for_index "${TASK_INDEX}")"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_eval \
      original_test "${cell}" "${ORIGINAL_DATA_ROOT}" \
      100 200 "${ORIGINAL_OUTPUT_ROOT}" "${device}"
  else
    wait_for_job_slot
    wait_for_device "${device}"
    run_eval \
      original_test \
      "${cell}" \
      "${ORIGINAL_DATA_ROOT}" \
      100 \
      200 \
      "${ORIGINAL_OUTPUT_ROOT}" \
      "${device}" &
    DEVICE_PIDS["${device}"]="$!"
    DEVICE_LABELS["${device}"]="original_test/${cell}"
  fi
  TASK_INDEX=$((TASK_INDEX + 1))
done
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  for device in "${!DEVICE_PIDS[@]}"; do wait_for_device "${device}"; done
fi
if [[ "${STATUS}" -ne 0 ]]; then exit "${STATUS}"; fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[done] dry run"
  exit 0
fi

if [[ "${SUMMARY_AFTER}" -eq 1 && "${COMMON_H100_UPDATED}" -eq 1 ]]; then
  "${PYTHON_BIN}" eval/summarize_variable_difficulty_common_h100_updated.py \
    --eval-root "${OUTPUT_ROOT}" \
    --updated-eval-root "${OUTPUT_ROOT}/common_h100_updated/evaluations" \
    --output-dir "${OUTPUT_ROOT}/common_h100_updated"
elif [[ "${SUMMARY_AFTER}" -eq 1 ]]; then
  for cohort in "${EVAL_COHORTS[@]}"; do
    "${PYTHON_BIN}" eval/summarize_ab_rollout.py \
      --eval-dir "${GENERATED_OUTPUT_ROOT}/${cohort}" \
      --cells "${ALL_CELLS[@]}" \
      --cell-label G_v4_warmstart=G \
      --cell-label G_v4_warmstart_position_only_native_delta_prior=G_absolute_position \
      --comparison-name "${cohort}_A_B_G_Gabspos_stage1_best_lpips_h${GENERATED_HORIZON}"
  done
  if [[ "${RUN_ORIGINAL_TEST}" -eq 1 ]]; then
  "${PYTHON_BIN}" eval/summarize_ab_rollout.py \
    --eval-dir "${OUTPUT_ROOT}/original_test_h100" \
    --cells "${ALL_CELLS[@]}" \
    --cell-label G_v4_warmstart=G \
    --cell-label G_v4_warmstart_position_only_native_delta_prior=G_absolute_position \
    --comparison-name original_test_A_B_G_Gabspos_stage1_best_lpips_h100
  fi

  if [[ "${GENERATED_HORIZON}" -eq 960 && "${RUN_ORIGINAL_TEST}" -eq 1 ]]; then
  "${PYTHON_BIN}" eval/summarize_variable_difficulty_rollout.py \
    --eval-root "${OUTPUT_ROOT}" \
    --generated-data-root "${GENERATED_DATA_ROOT}" \
    --original-data-root "${ORIGINAL_DATA_ROOT}" \
    --cells "${ALL_CELLS[@]}" \
    --oob-filter-cell G_v4_warmstart_position_only_native_delta_prior \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}"

  "${PYTHON_BIN}" eval/summarize_variable_difficulty_rollout.py \
    --eval-root "${OUTPUT_ROOT}" \
    --generated-data-root "${GENERATED_DATA_ROOT}" \
    --original-data-root "${ORIGINAL_DATA_ROOT}" \
    --cells "${ALL_CELLS[@]}" \
    --oob-filter-cell G_v4_warmstart \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
    --filtered-output-only
  fi
fi

echo "[done] variable-difficulty rollout evaluation"
