#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
DATA_ROOT="/data2/users/lr4617/ddlp/data/BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
OUTPUT_ROOT="${RUN_ROOT}/G_v4_warmstart_position_only_native_delta_prior_first_step_residual_scaling_variable_difficulty"
OOB_MANIFEST="${RUN_ROOT}/rollout_eval_variable_difficulty/common_h100_augmented/paired_union_oob_filter_manifest.json"
CELL="G_v4_warmstart_position_only_native_delta_prior"
CHECKPOINT="${RUN_ROOT}/${CELL}/seed_0/stage1/saves/stage1_native_best_lpips.pth"
EXPECTED_EPOCH=65
DEVICES=(cuda:0)
JOBS=1
BATCH_SIZE=1
BOOTSTRAP_SAMPLES=300
MAX_EPISODES=""
OVERWRITE=0
DRY_RUN=0

COHORTS=(
  easy_structured
  structured_parallel_staggered
  structured_crossing_collision_free
  generated_not_delayed_le10
  controlled_medium_speed3_tilted
  controlled_parallel_staggered_50_70
  controlled_crossing_50_70
  generated_delayed_11_20
)
EVAL_COHORTS=("${COHORTS[@]}")

usage() {
  cat <<'EOF'
Usage: eval/run_g_abs_variable_difficulty_first_step_residual_scaling.sh [options]

Runs the position-only first-step posterior-residual scaling diagnostic for
G absolute position on all eight generated variable-difficulty cohorts.

Options:
  --devices DEVICE [DEVICE ...]  Devices used round-robin. Default: cuda:0
  --cohorts NAME [NAME ...]      Optional subset for debugging/resume.
  --jobs N                       Maximum concurrent cohort workflows.
  --batch-size N                 Direct-intervention rollout batch size.
  --bootstrap-samples N          Bootstrap replicates per cohort.
  --data-root DIR                Root containing the eight generated cohorts.
  --output-root DIR              Diagnostic output root.
  --oob-manifest PATH            Existing cohort-local paired OOB manifest.
  --checkpoint PATH              Stage-1 checkpoint path.
  --expected-epoch N             Required checkpoint epoch. Default: 65
  --max-episodes N               Debug-only episode cap.
  --overwrite                    Recompute existing numerical outputs.
  --dry-run                      Print commands without executing them.
  -h, --help                     Show this help.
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
    --cohorts)
      shift
      EVAL_COHORTS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        EVAL_COHORTS+=("$1")
        shift
      done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --bootstrap-samples) BOOTSTRAP_SAMPLES="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --oob-manifest) OOB_MANIFEST="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --expected-epoch) EXPECTED_EPOCH="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 || ${#EVAL_COHORTS[@]} -eq 0 || "$JOBS" -lt 1 ]]; then
  echo "--devices/--cohorts must be non-empty and --jobs must be at least one" >&2
  exit 2
fi
for cohort in "${EVAL_COHORTS[@]}"; do
  case " ${COHORTS[*]} " in
    *" ${cohort} "*) ;;
    *) echo "Unsupported cohort: $cohort" >&2; exit 2 ;;
  esac
done

cd "$REPO_DIR"
DATA_ROOT="$(realpath "$DATA_ROOT")"
OUTPUT_ROOT="$(realpath -m "$OUTPUT_ROOT")"
OOB_MANIFEST="$(realpath "$OOB_MANIFEST")"
CHECKPOINT="$(realpath "$CHECKPOINT")"
mkdir -p "$OUTPUT_ROOT/logs"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi
if [[ ! -f "$OOB_MANIFEST" ]]; then
  echo "OOB manifest not found: $OOB_MANIFEST" >&2
  exit 1
fi

excluded_ids_for_cohort() {
  "$PYTHON_BIN" -c '
import json
import sys

with open(sys.argv[1]) as handle:
    payload = json.load(handle)
values = payload.get("removed_episode_ids_by_cohort", {}).get(sys.argv[2], [])
print(",".join(str(int(value)) for value in values))
' "$OOB_MANIFEST" "$1"
}

print_command() {
  printf '[command]'
  printf ' %q' "$@"
  printf '\n'
}

run_cohort() {
  local cohort="$1"
  local device="$2"
  local dataset_root="${DATA_ROOT}/${cohort}"
  local dataset_manifest="${dataset_root}/generation_metadata.json"
  local cohort_root="${OUTPUT_ROOT}/${cohort}"
  local input_dir="${cohort_root}/inputs"
  local residual_input="${input_dir}/${CELL}_residuals.npz"
  local residual_metadata="${input_dir}/${CELL}_residuals_metadata.json"
  local rollout_dir="${cohort_root}/rollout_eval"
  local comparison="${cohort_root}/comparison/scaled_response_curves.csv"
  local filtered="${cohort_root}/comparison_oob_filtered/scaled_response_curves.csv"
  local exclusions
  exclusions="$(excluded_ids_for_cohort "$cohort")"

  for required in "${dataset_root}/test.hdf5" "$dataset_manifest"; do
    if [[ ! -f "$required" ]]; then
      echo "Required cohort input not found: $required" >&2
      return 1
    fi
  done
  if [[ "$OVERWRITE" -eq 0 && -f "$comparison" && -f "$filtered" ]]; then
    echo "[skip] $cohort is complete"
    return 0
  fi
  mkdir -p "$input_dir" "$rollout_dir"

  local eval_command=(
    "$PYTHON_BIN" eval/eval_ab_prior_rollout.py
    --repo-dir "$REPO_DIR"
    --run-root "$RUN_ROOT"
    --cells "$CELL"
    --stage stage1
    --checkpoint "$CHECKPOINT"
    --expected-loaded-checkpoint-epoch "$EXPECTED_EPOCH"
    --checkpoint-reference-epoch "$EXPECTED_EPOCH"
    --checkpoint-provenance "fixed Stage-1 best-LPIPS G absolute-position checkpoint"
    --dataset-root "$dataset_root"
    --dataset-manifest "$dataset_manifest"
    --expected-episodes 100
    --split test
    --horizon 100
    --cond-steps 10
    --batch-size "$BATCH_SIZE"
    --n-active 3
    --slot-selection-mode direct
    --device "$device"
    --output-dir "$rollout_dir"
    --save-perturbation-inputs
    --perturbation-input-dir "$input_dir"
    --no-save-arrays
    --skip-perceptual
    --skip-root-summary
  )
  if [[ -n "$MAX_EPISODES" ]]; then
    eval_command+=(--max-episodes "$MAX_EPISODES")
  fi

  if [[ "$OVERWRITE" -eq 1 || ! -f "$residual_input" || ! -f "$residual_metadata" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      print_command env PYTHONNOUSERSITE=1 "${eval_command[@]}"
    else
      echo "[residuals] $cohort on $device"
      PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
        "${eval_command[@]}"
    fi
  else
    echo "[reuse residuals] $cohort"
  fi

  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$PYTHON_BIN" -c '
import json
import pathlib
import sys

metadata_path, cell, dataset_root, checkpoint, expected_epoch = sys.argv[1:]
with open(metadata_path) as handle:
    metadata = json.load(handle)
expected = {
    "cell": cell,
    "checkpoint_epoch": int(expected_epoch),
    "split": "test",
    "horizon": 100,
    "cond_steps": 10,
    "n_active": 3,
    "slot_selection_mode": "direct",
}
for key, value in expected.items():
    if metadata.get(key) != value:
        raise SystemExit(
            f"Residual metadata {key}={metadata.get(key)!r}, expected {value!r}"
        )
if pathlib.Path(metadata["evaluation_dataset_root"]).resolve() != pathlib.Path(dataset_root).resolve():
    raise SystemExit("Residual bundle evaluation dataset does not match cohort")
if pathlib.Path(metadata["checkpoint"]).resolve() != pathlib.Path(checkpoint).resolve():
    raise SystemExit("Residual bundle checkpoint does not match requested Stage-1 checkpoint")
' "$residual_metadata" "$CELL" "$dataset_root" "$CHECKPOINT" "$EXPECTED_EPOCH"
  fi

  local scale_command=(
    bash eval/run_g_first_step_residual_scaling.sh
    --cell "$CELL"
    --checkpoint "$CHECKPOINT"
    --expected-loaded-checkpoint-epoch "$EXPECTED_EPOCH"
    --checkpoint-reference-epoch "$EXPECTED_EPOCH"
    --checkpoint-provenance "fixed Stage-1 best-LPIPS G absolute-position checkpoint"
    --split test
    --dataset-root "$dataset_root"
    --dataset-manifest "$dataset_manifest"
    --expected-episodes 100
    --device "$device"
    --batch-size "$BATCH_SIZE"
    --inputs-dir "$input_dir"
    --residual-input "$residual_input"
    --output-root "$cohort_root"
    --bootstrap-samples "$BOOTSTRAP_SAMPLES"
    --qualitative-episodes ""
    --position-only
    --first-step-only
  )
  if [[ -n "$MAX_EPISODES" ]]; then
    scale_command+=(--max-episodes "$MAX_EPISODES")
  fi
  if [[ "$OVERWRITE" -eq 1 ]]; then
    scale_command+=(--overwrite)
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    print_command "${scale_command[@]}"
    return 0
  fi
  echo "[scale] $cohort on $device"
  "${scale_command[@]}"

  echo "[filter] $cohort exclusions=${exclusions:-none}"
  PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
    "$PYTHON_BIN" eval/summarize_g_first_step_residual_scaling.py \
    --simulator-dir "$cohort_root/simulator" \
    --direct-dir "$cohort_root/direct_g_intervention" \
    --residual-input "$residual_input" \
    --output-dir "$cohort_root/comparison_oob_filtered" \
    --cell "$CELL" \
    --source posterior_residual \
    --mode position_only \
    --anchor 10 \
    --exclude-episode-ids "$exclusions" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES"
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  for index in "${!EVAL_COHORTS[@]}"; do
    run_cohort "${EVAL_COHORTS[$index]}" "${DEVICES[$((index % ${#DEVICES[@]}))]}"
  done
  exit 0
fi

declare -A DEVICE_PIDS=()
declare -A DEVICE_COHORTS=()
STATUS=0

wait_for_device() {
  local device="$1"
  local pid="${DEVICE_PIDS[$device]:-}"
  if [[ -n "$pid" ]]; then
    if wait "$pid"; then
      echo "[done] ${DEVICE_COHORTS[$device]}"
    else
      echo "[failed] ${DEVICE_COHORTS[$device]}" >&2
      STATUS=1
    fi
    unset "DEVICE_PIDS[$device]"
    unset "DEVICE_COHORTS[$device]"
  fi
}

wait_for_job_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "$JOBS" ]]; do
    sleep 5
  done
}

for index in "${!EVAL_COHORTS[@]}"; do
  cohort="${EVAL_COHORTS[$index]}"
  device="${DEVICES[$((index % ${#DEVICES[@]}))]}"
  wait_for_job_slot
  wait_for_device "$device"
  log_path="${OUTPUT_ROOT}/logs/${cohort}.log"
  echo "[start] $cohort device=$device log=$log_path"
  run_cohort "$cohort" "$device" >"$log_path" 2>&1 &
  DEVICE_PIDS["$device"]="$!"
  DEVICE_COHORTS["$device"]="$cohort"
done

for device in "${!DEVICE_PIDS[@]}"; do
  wait_for_device "$device"
done
if [[ "$STATUS" -ne 0 ]]; then
  echo "At least one cohort workflow failed; combined plots were not generated." >&2
  exit "$STATUS"
fi

if [[ ${#EVAL_COHORTS[@]} -eq ${#COHORTS[@]} ]]; then
  PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
    "$PYTHON_BIN" eval/summarize_g_abs_variable_difficulty_residual_scaling.py \
    --experiment-root "$OUTPUT_ROOT"
else
  echo "[info] Skipping the 2x4 summary for a partial cohort selection."
fi

echo "[done] variable-difficulty first-step residual scaling: $OUTPUT_ROOT"
