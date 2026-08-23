#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
INPUT_ROOT="${RUN_ROOT}/G_v4_warmstart_position_only_native_delta_prior_first_step_residual_scaling_variable_difficulty"
OUTPUT_ROOT="${RUN_ROOT}/G_v4_warmstart_position_only_native_delta_prior_first_step_residual_scaling_variable_difficulty_residual_modes"
OOB_MANIFEST="${RUN_ROOT}/rollout_eval_variable_difficulty/common_h100_augmented/paired_union_oob_filter_manifest.json"
CELL="G_v4_warmstart_position_only_native_delta_prior"
MODES=(momentum_only position_velocity)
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
JOBS=2
BOOTSTRAP_SAMPLES=300
OVERWRITE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: eval/run_g_abs_variable_difficulty_residual_modes.sh [options]

Reuses the eight saved G-absolute-position residual bundles and learned-prior
rollouts to evaluate anchor momentum-only, pre-anchor causal momentum, and
joint position-velocity first-step posterior-residual injection over alpha in
{0,1/32,1/16,1/8,1/4,1/2,3/4,1}.

Options:
  --modes MODE [MODE ...]       momentum_only, pre_anchor_momentum, and/or
                                position_velocity.
  --cohorts NAME [NAME ...]     Optional cohort subset for resume/debugging.
  --jobs N                      Maximum concurrent CPU workflows. Default: 2
  --bootstrap-samples N         Bootstrap replicates. Default: 300
  --input-root DIR              Existing position-only experiment root.
  --output-root DIR             New mode-specific output root.
  --oob-manifest PATH           Cohort-local paired OOB exclusions.
  --overwrite                   Recompute simulator arrays and summaries.
  --dry-run                     Print commands without executing them.
  -h, --help                    Show this help.
EOF
}

EVAL_COHORTS=("${COHORTS[@]}")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --modes)
      shift
      MODES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        MODES+=("$1")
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
    --bootstrap-samples) BOOTSTRAP_SAMPLES="$2"; shift 2 ;;
    --input-root) INPUT_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --oob-manifest) OOB_MANIFEST="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#MODES[@]} -eq 0 || ${#EVAL_COHORTS[@]} -eq 0 || "$JOBS" -lt 1 ]]; then
  echo "--modes/--cohorts must be non-empty and --jobs must be at least one" >&2
  exit 2
fi
for mode in "${MODES[@]}"; do
  if [[ "$mode" != "momentum_only" \
        && "$mode" != "pre_anchor_momentum" \
        && "$mode" != "position_velocity" ]]; then
    echo "Unsupported mode: $mode" >&2
    exit 2
  fi
done
for cohort in "${EVAL_COHORTS[@]}"; do
  case " ${COHORTS[*]} " in
    *" ${cohort} "*) ;;
    *) echo "Unsupported cohort: $cohort" >&2; exit 2 ;;
  esac
done

cd "$REPO_DIR"
INPUT_ROOT="$(realpath "$INPUT_ROOT")"
OUTPUT_ROOT="$(realpath -m "$OUTPUT_ROOT")"
OOB_MANIFEST="$(realpath "$OOB_MANIFEST")"
mkdir -p "$OUTPUT_ROOT/logs"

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

run_one() {
  local mode="$1"
  local cohort="$2"
  local source_root="${INPUT_ROOT}/${cohort}"
  local residual_input="${source_root}/inputs/${CELL}_residuals.npz"
  local direct_dir="${source_root}/direct_g_intervention"
  local result_root="${OUTPUT_ROOT}/${mode}/${cohort}"
  local simulator_dir="${result_root}/simulator"
  local exclusions
  exclusions="$(excluded_ids_for_cohort "$cohort")"

  for required in "$residual_input" "${direct_dir}/direct_g_scaled_rollouts.npz"; do
    if [[ ! -f "$required" ]]; then
      echo "Required input not found: $required" >&2
      return 1
    fi
  done
  if [[ "$OVERWRITE" -eq 0 \
        && -f "${result_root}/comparison/scaled_response_curves.csv" \
        && -f "${result_root}/comparison_oob_filtered/scaled_response_curves.csv" ]]; then
    echo "[skip] mode=$mode cohort=$cohort"
    return 0
  fi
  mkdir -p "$simulator_dir"

  local simulator_command=(
    "$PYTHON_BIN" eval/run_balls_perturbation_amplification.py
    --inputs-dir "${source_root}/inputs"
    --output-dir "$simulator_dir"
    --cells "$CELL"
    --anchors 10
    --comparison-steps 90
    --modes oracle_replay "$mode"
    --residual-scales 0,0.03125,0.0625,0.125,0.25,0.5,0.75,1
    --perturbation-source posterior_residual
    --fd-endpoint-tolerance 1e-6
  )
  if [[ "$OVERWRITE" -eq 1 ]]; then
    simulator_command+=(--overwrite)
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    print_command env PYTHONNOUSERSITE=1 "${simulator_command[@]}"
    return 0
  fi

  echo "[simulate] mode=$mode cohort=$cohort"
  PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
    "${simulator_command[@]}"

  local view output_dir exclude_ids
  for view in comparison comparison_oob_filtered; do
    output_dir="${result_root}/${view}"
    exclude_ids=""
    if [[ "$view" == "comparison_oob_filtered" ]]; then
      exclude_ids="$exclusions"
    fi
    PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
      "$PYTHON_BIN" eval/summarize_g_first_step_residual_scaling.py \
      --simulator-dir "$simulator_dir" \
      --direct-dir "$direct_dir" \
      --residual-input "$residual_input" \
      --output-dir "$output_dir" \
      --cell "$CELL" \
      --source posterior_residual \
      --mode "$mode" \
      --anchor 10 \
      --exclude-episode-ids "$exclude_ids" \
      --bootstrap-samples "$BOOTSTRAP_SAMPLES"
  done
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  for mode in "${MODES[@]}"; do
    for cohort in "${EVAL_COHORTS[@]}"; do
      run_one "$mode" "$cohort"
    done
  done
  exit 0
fi

PIDS=()
LABELS=()
STATUS=0
wait_for_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "$JOBS" ]]; do
    sleep 3
  done
}

for mode in "${MODES[@]}"; do
  for cohort in "${EVAL_COHORTS[@]}"; do
    wait_for_slot
    log_path="${OUTPUT_ROOT}/logs/${mode}_${cohort}.log"
    echo "[start] mode=$mode cohort=$cohort log=$log_path"
    run_one "$mode" "$cohort" >"$log_path" 2>&1 &
    PIDS+=("$!")
    LABELS+=("$mode/$cohort")
  done
done

for index in "${!PIDS[@]}"; do
  if wait "${PIDS[$index]}"; then
    echo "[done] ${LABELS[$index]}"
  else
    echo "[failed] ${LABELS[$index]}" >&2
    STATUS=1
  fi
done
if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi

if [[ ${#EVAL_COHORTS[@]} -eq ${#COHORTS[@]} ]]; then
  for mode in "${MODES[@]}"; do
    PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
      "$PYTHON_BIN" eval/summarize_g_abs_variable_difficulty_residual_scaling.py \
      --experiment-root "${OUTPUT_ROOT}/${mode}"
  done
else
  echo "[info] Combined 2x4 plots skipped for a partial cohort selection."
fi

echo "[done] residual modes: $OUTPUT_ROOT"
