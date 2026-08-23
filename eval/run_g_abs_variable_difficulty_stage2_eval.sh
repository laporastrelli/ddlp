#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"

CELL="G_v4_warmstart_position_only_native_delta_prior"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
TRAINING_ROOT="${RUN_ROOT}/${CELL}/seed_0/stage2_variable_difficulty_loss_ablation"
DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_TRAIN_H100"
TEST_DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
OUTPUT_ROOT="${RUN_ROOT}/rollout_eval_g_abs_variable_difficulty_stage2_h100"
BASELINE_EVAL_ROOT=""
STAGE1_CHECKPOINT="${RUN_ROOT}/${CELL}/seed_0/stage1/saves/stage1_native_best_lpips.pth"
EXPECTED_SOURCE_SHA256="7b2aece1ce48bbb843d13177973c3445af4b5c7f943780ebaf2459671f333de3"

DATASETS=(
  easy_structured
  controlled_medium_speed3_tilted
  structured_parallel_staggered
  controlled_parallel_staggered_50_70
)
LOSSES=(latent_position native_delta_norm native_delta_squared_norm)
RUN_SEEDS=(0 1 2)
EPOCHS=(0 1 2 3 4)
CHECKPOINT_KIND="epoch"
STAGE2_HORIZON=5
DEVICES=(cuda:0)
JOBS=1
BATCH_SIZE=1
METRIC_BATCH_SIZE=16
BOOTSTRAP_SAMPLES=2000
MAX_EPISODES=""
SKIP_PERCEPTUAL=0
OVERWRITE=0
SUMMARY_AFTER=1
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: eval/run_g_abs_variable_difficulty_stage2_eval.sh [options]

Evaluates a completed dataset x 3-loss x 3-seed Stage-2 matrix on each matching
H100 validation set. By default, every epoch is evaluated and selected
by validation Position-MSE AUC. With --checkpoint-kinds best, only each run's
horizon-specific best checkpoint is evaluated. Selected checkpoints are then
evaluated with four Stage-1 baselines on held-out test episodes.

Options:
  --devices cuda:0 cuda:1
  --jobs N
  --datasets NAME...
  --losses MODE...
  --run-seeds N...
  --epochs N...
  --checkpoint-kinds epoch|best
                              Default: epoch. The best mode evaluates only
                              the horizon-specific best checkpoint from every run.
  --stage2-horizon N          Finetuning horizon to evaluate. Default: 5.
  --training-root PATH
  --data-root PATH
  --test-data-root PATH
  --output-root PATH
  --baseline-eval-root PATH   Reuse Stage-1 validation/test outputs from PATH.
  --stage1-checkpoint PATH
  --batch-size N
  --metric-batch-size N
  --bootstrap-samples N
  --max-episodes N          Debug-only cap; disables automatic summary.
  --skip-perceptual         Skip LPIPS and SSIM.
  --overwrite
  --no-summary             Run validation evaluations only.
  --dry-run
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --devices)
      shift; DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --datasets)
      shift; DATASETS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DATASETS+=("$1"); shift; done
      ;;
    --losses)
      shift; LOSSES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do LOSSES+=("$1"); shift; done
      ;;
    --run-seeds)
      shift; RUN_SEEDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do RUN_SEEDS+=("$1"); shift; done
      ;;
    --epochs)
      shift; EPOCHS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do EPOCHS+=("$1"); shift; done
      ;;
    --checkpoint-kinds)
      CHECKPOINT_KIND="$2"
      shift 2
      ;;
    --stage2-horizon) STAGE2_HORIZON="$2"; shift 2 ;;
    --training-root) TRAINING_ROOT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --test-data-root) TEST_DATA_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --baseline-eval-root) BASELINE_EVAL_ROOT="$2"; shift 2 ;;
    --stage1-checkpoint) STAGE1_CHECKPOINT="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --metric-batch-size) METRIC_BATCH_SIZE="$2"; shift 2 ;;
    --bootstrap-samples) BOOTSTRAP_SAMPLES="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; SUMMARY_AFTER=0; shift 2 ;;
    --skip-perceptual) SKIP_PERCEPTUAL=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --no-summary) SUMMARY_AFTER=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 || ${#DATASETS[@]} -eq 0 \
      || ${#LOSSES[@]} -eq 0 || ${#RUN_SEEDS[@]} -eq 0 \
      || ${#EPOCHS[@]} -eq 0 ]]; then
  echo "error: devices and matrix dimensions must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 || "${JOBS}" -gt "${#DEVICES[@]}" ]]; then
  echo "error: --jobs must be between 1 and the number of devices" >&2
  exit 2
fi
if [[ "${CHECKPOINT_KIND}" != "epoch" && "${CHECKPOINT_KIND}" != "best" ]]; then
  echo "error: --checkpoint-kinds must be exactly epoch or best" >&2
  exit 2
fi
if [[ ! "${STAGE2_HORIZON}" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: --stage2-horizon must be a positive integer" >&2
  exit 2
fi
if [[ ! -f "${STAGE1_CHECKPOINT}" ]]; then
  echo "error: missing Stage-1 checkpoint ${STAGE1_CHECKPOINT}" >&2
  exit 1
fi
for loss in "${LOSSES[@]}"; do
  case "${loss}" in
    latent_position|native_delta_norm|native_delta_squared_norm) ;;
    *) echo "error: unsupported loss ${loss}" >&2; exit 2 ;;
  esac
done

TRAINING_ROOT="$(realpath "${TRAINING_ROOT}")"
DATA_ROOT="$(realpath "${DATA_ROOT}")"
TEST_DATA_ROOT="$(realpath "${TEST_DATA_ROOT}")"
STAGE1_CHECKPOINT="$(realpath "${STAGE1_CHECKPOINT}")"
OUTPUT_ROOT="$(realpath -m "${OUTPUT_ROOT}")"
if [[ -n "${BASELINE_EVAL_ROOT}" ]]; then
  BASELINE_EVAL_ROOT="$(realpath "${BASELINE_EVAL_ROOT}")"
fi
LOG_DIR="${OUTPUT_ROOT}/logs"

reuse_stage1_output() {
  local phase="$1" dataset="$2" output="$3"
  if [[ -z "${BASELINE_EVAL_ROOT}" ]]; then
    return
  fi
  local source="${BASELINE_EVAL_ROOT}/${phase}/${dataset}/stage1"
  local summary="${source}/${CELL}/rollout_eval_summary.json"
  if [[ ! -f "${summary}" ]]; then
    echo "error: reusable Stage-1 output is incomplete: ${source}" >&2
    exit 1
  fi
  if [[ -e "${output}" || -L "${output}" ]]; then
    return
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[reuse-stage1] ${source} -> ${output}"
    return
  fi
  mkdir -p "$(dirname "${output}")"
  ln -s "${source}" "${output}"
}

actual_source_sha="$(sha256sum "${STAGE1_CHECKPOINT}" | cut -d' ' -f1)"
if [[ "${actual_source_sha}" != "${EXPECTED_SOURCE_SHA256}" ]]; then
  echo "error: Stage-1 SHA-256 ${actual_source_sha} != ${EXPECTED_SOURCE_SHA256}" >&2
  exit 1
fi

checkpoint_for() {
  local dataset="$1" loss="$2" seed="$3" kind="$4" epoch="${5:-}"
  local horizon_slug
  horizon_slug="$(printf 'h%03d' "${STAGE2_HORIZON}")"
  if [[ "${kind}" == "best" ]]; then
    printf '%s/%s/%s/%s/lr_1e-5/run_seed%s/saves/stage2_rollout_%s_best.pth' \
      "${TRAINING_ROOT}" "${dataset}" "${loss}" "${horizon_slug}" \
      "${seed}" "${horizon_slug}"
  else
    printf '%s/%s/%s/%s/lr_1e-5/run_seed%s/saves/stage2_rollout_%s_epoch%03d.pth' \
      "${TRAINING_ROOT}" "${dataset}" "${loss}" "${horizon_slug}" \
      "${seed}" "${horizon_slug}" "${epoch}"
  fi
}

candidate_output() {
  local dataset="$1" loss="$2" seed="$3" kind="$4" epoch="${5:-}"
  if [[ "${kind}" == "best" ]]; then
    printf '%s/validation/%s/%s/run_seed%s/best' \
      "${OUTPUT_ROOT}" "${dataset}" "${loss}" "${seed}"
  else
    printf '%s/validation/%s/%s/run_seed%s/epoch%03d' \
      "${OUTPUT_ROOT}" "${dataset}" "${loss}" "${seed}" "${epoch}"
  fi
}

test_output() {
  local dataset="$1" loss="$2" seed="$3" epoch="$4"
  if [[ "${loss}" == "stage1" ]]; then
    printf '%s/test/%s/stage1' "${OUTPUT_ROOT}" "${dataset}"
  else
    printf '%s/test/%s/%s/run_seed%s/selected_epoch%03d' \
      "${OUTPUT_ROOT}" "${dataset}" "${loss}" "${seed}" "${epoch}"
  fi
}

for dataset in "${DATASETS[@]}"; do
  if [[ ! -f "${DATA_ROOT}/${dataset}/val.hdf5" ]]; then
    echo "error: missing ${DATA_ROOT}/${dataset}/val.hdf5" >&2
    exit 1
  fi
  for loss in "${LOSSES[@]}"; do
    for seed in "${RUN_SEEDS[@]}"; do
      candidate_epochs=("${EPOCHS[@]}")
      if [[ "${CHECKPOINT_KIND}" == "best" ]]; then candidate_epochs=(""); fi
      for epoch in "${candidate_epochs[@]}"; do
        checkpoint="$(checkpoint_for "${dataset}" "${loss}" "${seed}" "${CHECKPOINT_KIND}" "${epoch}")"
        if [[ ! -f "${checkpoint}" ]]; then
          echo "error: missing checkpoint ${checkpoint}" >&2
          exit 1
        fi
      done
    done
  done
done

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0
TASK_INDEX=0

wait_for_global_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do sleep 3; done
}

wait_for_device() {
  local device="$1" pid="${DEVICE_PIDS[${device}]:-}"
  if [[ -n "${pid}" ]]; then
    if wait "${pid}"; then
      echo "[done] ${DEVICE_LABELS[${device}]}"
    else
      echo "[failed] ${DEVICE_LABELS[${device}]}" >&2
      STATUS=1
    fi
    unset "DEVICE_PIDS[${device}]" "DEVICE_LABELS[${device}]"
  fi
}

launch_eval() {
  local phase="$1" dataset="$2" kind="$3" loss="$4" seed="$5" epoch="$6"
  local checkpoint="$7" output="$8" data_root="$9" split="${10}"
  local expected_episodes="${11}"
  local device="${DEVICES[$((TASK_INDEX % ${#DEVICES[@]}))]}"
  local label
  if [[ "${kind}" == "stage1" ]]; then
    label="${phase}__${dataset}__stage1"
  elif [[ "${kind}" == "best" ]]; then
    label="${phase}__${dataset}__${loss}__seed${seed}__best"
  else
    label="${phase}__${dataset}__${loss}__seed${seed}__epoch$(printf '%03d' "${epoch}")"
  fi
  local summary="${output}/${CELL}/rollout_eval_summary.json"
  local log="${LOG_DIR}/${label}.log"
  if [[ "${OVERWRITE}" -ne 1 && -f "${summary}" ]]; then
    echo "[skip] ${label}"
    TASK_INDEX=$((TASK_INDEX + 1))
    return
  fi
  local expected_epoch=65
  local provenance="immutable Stage-1 source evaluated on ${dataset} ${phase}"
  if [[ "${kind}" == "best" ]]; then
    expected_epoch=""
    provenance="Stage-2 ${loss} best, finetune_horizon=${STAGE2_HORIZON}, dataset=${dataset}, run_seed=${seed}; immutable Stage-1 source SHA-256 ${EXPECTED_SOURCE_SHA256}"
  elif [[ "${kind}" != "stage1" ]]; then
    expected_epoch="${epoch}"
    provenance="Stage-2 ${loss}, finetune_horizon=${STAGE2_HORIZON}, dataset=${dataset}, run_seed=${seed}, epoch=${epoch}; immutable Stage-1 source SHA-256 ${EXPECTED_SOURCE_SHA256}"
  fi
  local cmd=(
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py
    --repo-dir "${REPO_DIR}"
    --run-root "${RUN_ROOT}"
    --cells "${CELL}"
    --stage stage1
    --checkpoint "${checkpoint}"
    --checkpoint-reference-epoch 65
    --checkpoint-provenance "${provenance}"
    --dataset-root "${data_root}/${dataset}"
    --split "${split}"
    --horizon 100
    --expected-episodes "${expected_episodes}"
    --cond-steps 10
    --batch-size "${BATCH_SIZE}"
    --metric-batch-size "${METRIC_BATCH_SIZE}"
    --n-active 3
    --slot-selection-mode direct
    --device "${device}"
    --output-dir "${output}"
    --stream-supervised-frame-metrics
    --save-supervised-episode-metrics
    --save-lite-arrays
    --no-save-arrays
    --skip-root-summary
  )
  if [[ -n "${expected_epoch}" ]]; then
    cmd+=(--expected-loaded-checkpoint-epoch "${expected_epoch}")
  fi
  local dataset_manifest="${data_root}/${dataset}/generation_metadata.json"
  if [[ "${split}" == "valid" ]]; then
    dataset_manifest="${data_root}/${dataset}/generation_metadata_val.json"
  fi
  if [[ -f "${dataset_manifest}" ]]; then
    cmd+=(--dataset-manifest "${dataset_manifest}")
  fi
  if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then cmd+=(--skip-perceptual); fi
  if [[ -n "${MAX_EPISODES}" ]]; then cmd+=(--max-episodes "${MAX_EPISODES}"); fi

  echo "[eval] ${label} device=${device}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[command]'; printf ' %q' "${cmd[@]}"; printf '\n'
  else
    mkdir -p "${output}"
    wait_for_global_slot
    wait_for_device "${device}"
    (cd "${REPO_DIR}" && "${cmd[@]}" >"${log}" 2>&1) &
    DEVICE_PIDS["${device}"]="$!"
    DEVICE_LABELS["${device}"]="${label}"
  fi
  TASK_INDEX=$((TASK_INDEX + 1))
}

if [[ "${DRY_RUN}" -eq 0 ]]; then mkdir -p "${LOG_DIR}"; fi
task_manifest="${OUTPUT_ROOT}/evaluation_tasks.tsv"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  printf 'phase\tdataset\tkind\tloss\trun_seed\tepoch\tcheckpoint\toutput_dir\n' >"${task_manifest}"
fi

for dataset in "${DATASETS[@]}"; do
  output="${OUTPUT_ROOT}/validation/${dataset}/stage1"
  reuse_stage1_output validation "${dataset}" "${output}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    printf 'validation\t%s\tstage1\t\t\t65\t%s\t%s\n' \
      "${dataset}" "${STAGE1_CHECKPOINT}" "${output}" >>"${task_manifest}"
  fi
  launch_eval validation "${dataset}" stage1 "" "" 65 \
    "${STAGE1_CHECKPOINT}" "${output}" "${DATA_ROOT}" valid 200
  for loss in "${LOSSES[@]}"; do
    for seed in "${RUN_SEEDS[@]}"; do
      candidate_epochs=("${EPOCHS[@]}")
      if [[ "${CHECKPOINT_KIND}" == "best" ]]; then candidate_epochs=(""); fi
      for epoch in "${candidate_epochs[@]}"; do
        checkpoint="$(checkpoint_for "${dataset}" "${loss}" "${seed}" "${CHECKPOINT_KIND}" "${epoch}")"
        output="$(candidate_output "${dataset}" "${loss}" "${seed}" "${CHECKPOINT_KIND}" "${epoch}")"
        if [[ "${DRY_RUN}" -eq 0 ]]; then
          printf 'validation\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${dataset}" "${CHECKPOINT_KIND}" "${loss}" "${seed}" "${epoch:-}" \
            "${checkpoint}" "${output}" >>"${task_manifest}"
        fi
        launch_eval validation "${dataset}" "${CHECKPOINT_KIND}" "${loss}" "${seed}" "${epoch}" \
          "${checkpoint}" "${output}" "${DATA_ROOT}" valid 200
      done
    done
  done
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  for device in "${!DEVICE_PIDS[@]}"; do wait_for_device "${device}"; done
fi
if [[ "${STATUS}" -ne 0 ]]; then exit "${STATUS}"; fi
echo "[done] ${TASK_INDEX} H100 validation evaluations"

if [[ "${DRY_RUN}" -eq 0 && "${SUMMARY_AFTER}" -eq 1 ]]; then
  "${PYTHON_BIN}" eval/summarize_g_abs_variable_difficulty_finetune.py \
    --eval-root "${OUTPUT_ROOT}" \
    --training-root "${TRAINING_ROOT}" \
    --data-root "${DATA_ROOT}" \
    --datasets "${DATASETS[@]}" \
    --losses "${LOSSES[@]}" \
    --run-seeds "${RUN_SEEDS[@]}" \
    --epochs "${EPOCHS[@]}" \
    --selection-kind "$( [[ "${CHECKPOINT_KIND}" == "best" ]] && echo best || echo all_epochs )" \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}"

  selected_manifest="${OUTPUT_ROOT}/selected_checkpoints.tsv"
  if [[ ! -f "${selected_manifest}" ]]; then
    echo "error: summarizer did not write ${selected_manifest}" >&2
    exit 1
  fi
  for dataset in "${DATASETS[@]}"; do
    if [[ ! -f "${TEST_DATA_ROOT}/${dataset}/test.hdf5" ]]; then
      echo "error: missing ${TEST_DATA_ROOT}/${dataset}/test.hdf5" >&2
      exit 1
    fi
    output="$(test_output "${dataset}" stage1 "" 65)"
    reuse_stage1_output test "${dataset}" "${output}"
    printf 'test\t%s\tstage1\t\t\t65\t%s\t%s\n' \
      "${dataset}" "${STAGE1_CHECKPOINT}" "${output}" >>"${task_manifest}"
    launch_eval test "${dataset}" stage1 "" "" 65 \
      "${STAGE1_CHECKPOINT}" "${output}" "${TEST_DATA_ROOT}" test 100
  done
  while IFS=$'\t' read -r dataset loss seed epoch checkpoint; do
    if [[ "${dataset}" == "dataset" ]]; then continue; fi
    output="$(test_output "${dataset}" "${loss}" "${seed}" "${epoch}")"
    printf 'test\t%s\tselected\t%s\t%s\t%s\t%s\t%s\n' \
      "${dataset}" "${loss}" "${seed}" "${epoch}" \
      "${checkpoint}" "${output}" >>"${task_manifest}"
    launch_eval test "${dataset}" selected "${loss}" "${seed}" "${epoch}" \
      "${checkpoint}" "${output}" "${TEST_DATA_ROOT}" test 100
  done <"${selected_manifest}"

  for device in "${!DEVICE_PIDS[@]}"; do wait_for_device "${device}"; done
  if [[ "${STATUS}" -ne 0 ]]; then exit "${STATUS}"; fi
  echo "[done] selected-checkpoint H100 test evaluations"

  "${PYTHON_BIN}" eval/summarize_g_abs_variable_difficulty_finetune.py \
    --eval-root "${OUTPUT_ROOT}" \
    --training-root "${TRAINING_ROOT}" \
    --data-root "${DATA_ROOT}" \
    --test-data-root "${TEST_DATA_ROOT}" \
    --datasets "${DATASETS[@]}" \
    --losses "${LOSSES[@]}" \
    --run-seeds "${RUN_SEEDS[@]}" \
    --epochs "${EPOCHS[@]}" \
    --selection-kind "$( [[ "${CHECKPOINT_KIND}" == "best" ]] && echo best || echo all_epochs )" \
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \
    --include-test
fi
