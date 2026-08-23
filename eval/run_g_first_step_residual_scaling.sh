#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
RUN_ROOT="outputs/matrix_a_g/balls"
CELL="G_v4_warmstart"
CHECKPOINT="best_lpips"
EXPECTED_LOADED_EPOCH=""
CHECKPOINT_REFERENCE_EPOCH=""
CHECKPOINT_PROVENANCE=""
ROOT=""
INPUT_DIR="outputs/matrix_a_g/balls/rollout_eval_g_v4_warmstart/perturbation_baseline_inputs"
RESIDUAL_INPUT=""
SPLIT="valid"
DATASET_ROOT=""
DATASET_MANIFEST=""
EXPECTED_EPISODES=""
SCALES="0,0.03125,0.0625,0.125,0.25,0.5,0.75,1"
DEVICE="cuda:0"
BATCH_SIZE="1"
MAX_EPISODES=""
QUALITATIVE_EPISODES="0,1,2"
BOOTSTRAP_SAMPLES="300"
EXCLUDE_EPISODES=""
EXCLUSION_MANIFEST=""
MAIN_MODE="position_velocity"
SUMMARY_MODES=(position_only momentum_only position_velocity)
SIMULATOR_MODES=(oracle_replay position_only momentum_only position_velocity norm_matched_random)
FIRST_STEP_ONLY=0
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cell)
      CELL="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --expected-loaded-checkpoint-epoch)
      EXPECTED_LOADED_EPOCH="$2"
      shift 2
      ;;
    --checkpoint-reference-epoch)
      CHECKPOINT_REFERENCE_EPOCH="$2"
      shift 2
      ;;
    --checkpoint-provenance)
      CHECKPOINT_PROVENANCE="$2"
      shift 2
      ;;
    --split)
      SPLIT="$2"
      shift 2
      ;;
    --dataset-root)
      DATASET_ROOT="$2"
      shift 2
      ;;
    --dataset-manifest)
      DATASET_MANIFEST="$2"
      shift 2
      ;;
    --expected-episodes)
      EXPECTED_EPISODES="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --output-root)
      ROOT="$2"
      shift 2
      ;;
    --inputs-dir)
      INPUT_DIR="$2"
      shift 2
      ;;
    --residual-input)
      RESIDUAL_INPUT="$2"
      shift 2
      ;;
    --max-episodes)
      MAX_EPISODES="$2"
      shift 2
      ;;
    --qualitative-episodes)
      QUALITATIVE_EPISODES="$2"
      shift 2
      ;;
    --bootstrap-samples)
      BOOTSTRAP_SAMPLES="$2"
      shift 2
      ;;
    --exclude-episode-ids)
      EXCLUDE_EPISODES="$2"
      shift 2
      ;;
    --exclusion-manifest)
      EXCLUSION_MANIFEST="$2"
      shift 2
      ;;
    --main-mode)
      MAIN_MODE="$2"
      shift 2
      ;;
    --position-only)
      MAIN_MODE="position_only"
      SUMMARY_MODES=(position_only)
      SIMULATOR_MODES=(oracle_replay position_only)
      shift
      ;;
    --first-step-only)
      FIRST_STEP_ONLY=1
      shift
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$MAIN_MODE" != "position_only" && "$MAIN_MODE" != "momentum_only" && "$MAIN_MODE" != "position_velocity" ]]; then
  echo "--main-mode must be position_only, momentum_only, or position_velocity" >&2
  exit 2
fi
if [[ -n "$EXCLUSION_MANIFEST" && -n "$EXCLUDE_EPISODES" ]]; then
  echo "Use only one of --exclusion-manifest and --exclude-episode-ids" >&2
  exit 2
fi

cd "$REPO_DIR"
if [[ -z "$ROOT" ]]; then
  ROOT="$RUN_ROOT/${CELL}_first_step_residual_scaling"
fi
if [[ -z "$RESIDUAL_INPUT" ]]; then
  RESIDUAL_INPUT="$INPUT_DIR/${CELL}_residuals.npz"
fi
if [[ ! -f "$RESIDUAL_INPUT" ]]; then
  echo "Residual input not found: $RESIDUAL_INPUT" >&2
  exit 1
fi
if [[ -n "$EXCLUSION_MANIFEST" ]]; then
  if [[ ! -f "$EXCLUSION_MANIFEST" ]]; then
    echo "Exclusion manifest not found: $EXCLUSION_MANIFEST" >&2
    exit 1
  fi
  EXCLUDE_EPISODES="$("$PYTHON" -c '
import json
import sys

path, cell = sys.argv[1:]
with open(path) as handle:
    manifest = json.load(handle)
paired = set(manifest.get("paired_across_cells", []))
if cell != manifest.get("filter_cell") and cell not in paired:
    raise SystemExit(f"Cell {cell!r} is not covered by exclusion manifest {path}")
ids = [int(value) for value in manifest.get("removed_episode_ids", [])]
if len(ids) != int(manifest.get("removed_samples", len(ids))):
    raise SystemExit("Exclusion manifest removed_samples does not match removed_episode_ids")
print(",".join(str(value) for value in ids))
' "$EXCLUSION_MANIFEST" "$CELL")"
fi

mkdir -p \
  "$ROOT/simulator" \
  "$ROOT/direct_g_intervention" \
  "$ROOT/direct_g_every_step_intervention" \
  "$ROOT/comparison"

COMMON_EPISODE_ARGS=()
if [[ -n "$MAX_EPISODES" ]]; then
  COMMON_EPISODE_ARGS+=(--max-episodes "$MAX_EPISODES")
fi
EXCLUSION_ARGS=()
if [[ -n "$EXCLUDE_EPISODES" ]]; then
  EXCLUSION_ARGS+=(--exclude-episode-ids "$EXCLUDE_EPISODES")
fi
OVERWRITE_ARGS=()
if [[ "$OVERWRITE" == "1" ]]; then
  OVERWRITE_ARGS+=(--overwrite)
fi
QUALITATIVE_ARGS=()
if [[ -n "$QUALITATIVE_EPISODES" ]]; then
  QUALITATIVE_ARGS+=(--qualitative-episodes "$QUALITATIVE_EPISODES")
fi
DIRECT_DATASET_ARGS=(--split "$SPLIT")
if [[ -n "$DATASET_ROOT" ]]; then
  DIRECT_DATASET_ARGS+=(--dataset-root "$DATASET_ROOT")
fi
if [[ -n "$DATASET_MANIFEST" ]]; then
  DIRECT_DATASET_ARGS+=(--dataset-manifest "$DATASET_MANIFEST")
fi
if [[ -n "$EXPECTED_EPISODES" ]]; then
  DIRECT_DATASET_ARGS+=(--expected-episodes "$EXPECTED_EPISODES")
fi
CHECKPOINT_ARGS=()
if [[ -n "$EXPECTED_LOADED_EPOCH" ]]; then
  CHECKPOINT_ARGS+=(--expected-loaded-checkpoint-epoch "$EXPECTED_LOADED_EPOCH")
fi
if [[ -n "$CHECKPOINT_REFERENCE_EPOCH" ]]; then
  CHECKPOINT_ARGS+=(--checkpoint-reference-epoch "$CHECKPOINT_REFERENCE_EPOCH")
fi
if [[ -n "$CHECKPOINT_PROVENANCE" ]]; then
  CHECKPOINT_ARGS+=(--checkpoint-provenance "$CHECKPOINT_PROVENANCE")
fi

echo "cell=$CELL checkpoint=$CHECKPOINT exclusions=${EXCLUDE_EPISODES:-none}"

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/run_balls_perturbation_amplification.py \
  --inputs-dir "$INPUT_DIR" \
  --output-dir "$ROOT/simulator" \
  --cells "$CELL" \
  --anchors 10 \
  --comparison-steps 90 \
  --modes "${SIMULATOR_MODES[@]}" \
  --residual-scales "$SCALES" \
  --perturbation-source posterior_residual \
  --fd-endpoint-tolerance 1e-6 \
  "${COMMON_EPISODE_ARGS[@]}" \
  "${EXCLUSION_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}" &
SIMULATOR_PID=$!

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/eval_g_scaled_first_step_intervention.py \
  --repo-dir "$REPO_DIR" \
  --run-root "$RUN_ROOT" \
  --cell "$CELL" \
  --stage stage1 \
  --checkpoint "$CHECKPOINT" \
  "${CHECKPOINT_ARGS[@]}" \
  "${DIRECT_DATASET_ARGS[@]}" \
  --horizon 100 \
  --cond-steps 10 \
  --batch-size "$BATCH_SIZE" \
  --device "$DEVICE" \
  --residual-input "$RESIDUAL_INPUT" \
  --residual-scales "$SCALES" \
  --intervention-schedule first_step \
  --exclude-episode-ids "$EXCLUDE_EPISODES" \
  --output-dir "$ROOT/direct_g_intervention" \
  "${COMMON_EPISODE_ARGS[@]}" \
  "${QUALITATIVE_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}" &
DIRECT_PID=$!

status=0
wait "$SIMULATOR_PID" || status=$?
wait "$DIRECT_PID" || status=$?
if [[ "$status" != "0" ]]; then
  echo "A residual-scaling worker failed with status $status" >&2
  exit "$status"
fi

if [[ "$FIRST_STEP_ONLY" == "0" ]]; then
  PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
    "$PYTHON" eval/eval_g_scaled_first_step_intervention.py \
    --repo-dir "$REPO_DIR" \
    --run-root "$RUN_ROOT" \
    --cell "$CELL" \
    --stage stage1 \
    --checkpoint "$CHECKPOINT" \
    "${CHECKPOINT_ARGS[@]}" \
    "${DIRECT_DATASET_ARGS[@]}" \
    --horizon 100 \
    --cond-steps 10 \
    --batch-size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --residual-input "$RESIDUAL_INPUT" \
    --residual-scales "$SCALES" \
    --intervention-schedule every_step \
    --exclude-episode-ids "$EXCLUDE_EPISODES" \
    --output-dir "$ROOT/direct_g_every_step_intervention" \
    "${COMMON_EPISODE_ARGS[@]}" \
    "${OVERWRITE_ARGS[@]}"
fi

for MODE in "${SUMMARY_MODES[@]}"; do
  if [[ "$MODE" == "$MAIN_MODE" ]]; then
    COMPARISON_DIR="$ROOT/comparison"
  else
    COMPARISON_DIR="$ROOT/comparison_mode=$MODE"
  fi
  SUMMARY_ARGS=(
    --simulator-dir "$ROOT/simulator"
    --direct-dir "$ROOT/direct_g_intervention"
    --residual-input "$RESIDUAL_INPUT"
    --output-dir "$COMPARISON_DIR"
    --cell "$CELL"
    --source posterior_residual
    --mode "$MODE"
    --anchor 10
    --exclude-episode-ids "$EXCLUDE_EPISODES"
    --bootstrap-samples "$BOOTSTRAP_SAMPLES"
  )
  if [[ "$FIRST_STEP_ONLY" == "0" ]]; then
    SUMMARY_ARGS+=(
      --direct-every-step-dir "$ROOT/direct_g_every_step_intervention"
    )
  fi
  PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
    "$PYTHON" eval/summarize_g_first_step_residual_scaling.py \
    "${SUMMARY_ARGS[@]}"
done

echo "Wrote scaled residual experiment to $ROOT"
