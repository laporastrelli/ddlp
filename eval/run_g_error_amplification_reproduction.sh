#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
RUN_ROOT="outputs/matrix_a_g/balls"
CELL="G_v4_warmstart_position_only_native_delta_prior"
CHECKPOINT="best_lpips"
INPUT_DIR="outputs/matrix_a_g/balls/rollout_eval_g_v4_warmstart/perturbation_baseline_inputs"
EXCLUSION_MANIFEST="outputs/matrix_a_g/balls/rollout_eval_g_v4_warmstart/A_B_G_Gabspos_stage1_best_lpips_h100_oob_filtered_manifest.json"
DEVICE="cuda:0"
BATCH_SIZE="1"
MAX_EPISODES=""
QUALITATIVE_EPISODES="0,1,2"
BOOTSTRAP_SAMPLES="300"
STRATIFIED_ROOT=""
SCALING_ROOT=""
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
    --inputs-dir)
      INPUT_DIR="$2"
      shift 2
      ;;
    --exclusion-manifest)
      EXCLUSION_MANIFEST="$2"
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
    --stratified-output-root)
      STRATIFIED_ROOT="$2"
      shift 2
      ;;
    --scaling-output-root)
      SCALING_ROOT="$2"
      shift 2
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

cd "$REPO_DIR"
RESIDUAL_INPUT="$INPUT_DIR/${CELL}_residuals.npz"
METADATA_INPUT="$INPUT_DIR/${CELL}_residuals_metadata.json"
if [[ -z "$STRATIFIED_ROOT" ]]; then
  STRATIFIED_ROOT="$RUN_ROOT/perturbation_amplification_${CELL}_posterior_residual_stratified"
fi
if [[ -z "$SCALING_ROOT" ]]; then
  SCALING_ROOT="$RUN_ROOT/${CELL}_first_step_residual_scaling"
fi

for REQUIRED_FILE in "$RESIDUAL_INPUT" "$METADATA_INPUT" "$EXCLUSION_MANIFEST"; do
  if [[ ! -f "$REQUIRED_FILE" ]]; then
    echo "Required input not found: $REQUIRED_FILE" >&2
    exit 1
  fi
done

EXCLUDE_EPISODES="$("$PYTHON" -c '
import json
import sys

metadata_path, manifest_path, cell = sys.argv[1:]
with open(metadata_path) as handle:
    metadata = json.load(handle)
with open(manifest_path) as handle:
    manifest = json.load(handle)
metadata_cell = metadata.get("cell")
if metadata_cell != cell:
    raise SystemExit(f"Residual metadata cell {metadata_cell!r} != {cell!r}")
expected = {"split": "valid", "horizon": 100, "cond_steps": 10, "n_active": 3}
for key, value in expected.items():
    if metadata.get(key) != value:
        raise SystemExit(f"Residual metadata {key}={metadata.get(key)!r}, expected {value!r}")
if metadata.get("slot_selection_mode") != "direct":
    raise SystemExit("Residual metadata must use direct slot selection")
paired = set(manifest.get("paired_across_cells", []))
if cell != manifest.get("filter_cell") and cell not in paired:
    raise SystemExit(f"Cell {cell!r} is not covered by exclusion manifest")
ids = [int(value) for value in manifest.get("removed_episode_ids", [])]
removed_samples = int(manifest.get("removed_samples", len(ids)))
if len(ids) != removed_samples:
    raise SystemExit("Exclusion manifest removed_samples does not match removed_episode_ids")
num_episodes = int(metadata["array_shapes"]["episode_indices"][0])
if int(manifest.get("total_samples", num_episodes)) != num_episodes:
    raise SystemExit("Exclusion manifest and residual bundle episode counts differ")
if int(manifest.get("retained_samples", num_episodes - len(ids))) != num_episodes - len(ids):
    raise SystemExit("Exclusion manifest retained_samples is inconsistent")
print(",".join(str(value) for value in ids))
' "$METADATA_INPUT" "$EXCLUSION_MANIFEST" "$CELL")"

COMMON_EPISODE_ARGS=()
if [[ -n "$MAX_EPISODES" ]]; then
  COMMON_EPISODE_ARGS+=(--max-episodes "$MAX_EPISODES")
fi
OVERWRITE_ARGS=()
if [[ "$OVERWRITE" == "1" ]]; then
  OVERWRITE_ARGS+=(--overwrite)
fi

mkdir -p "$STRATIFIED_ROOT" "$SCALING_ROOT"
echo "Validated residual bundle for $CELL; excluding episode IDs $EXCLUDE_EPISODES"

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/run_balls_perturbation_amplification.py \
  --inputs-dir "$INPUT_DIR" \
  --output-dir "$STRATIFIED_ROOT" \
  --cells "$CELL" \
  --anchors 11,15,20,25,30 \
  --comparison-steps 70 \
  --modes oracle_replay position_only momentum_only position_velocity norm_matched_random \
  --perturbation-source posterior_residual \
  --fd-endpoint-tolerance 1e-6 \
  --exclude-episode-ids "$EXCLUDE_EPISODES" \
  "${COMMON_EPISODE_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}"

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/summarize_balls_perturbation_amplification.py \
  --eval-dir "$STRATIFIED_ROOT" \
  --cells "$CELL" \
  --main-mode position_only \
  --plot-modes position_only momentum_only position_velocity \
  --perturbation-source posterior_residual \
  --comparison-name "${CELL}_posterior_residual_stratified"

SCALING_ARGS=(
  --cell "$CELL"
  --checkpoint "$CHECKPOINT"
  --device "$DEVICE"
  --batch-size "$BATCH_SIZE"
  --inputs-dir "$INPUT_DIR"
  --residual-input "$RESIDUAL_INPUT"
  --output-root "$SCALING_ROOT"
  --exclusion-manifest "$EXCLUSION_MANIFEST"
  --qualitative-episodes "$QUALITATIVE_EPISODES"
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"
  --main-mode position_only
)
if [[ -n "$MAX_EPISODES" ]]; then
  SCALING_ARGS+=(--max-episodes "$MAX_EPISODES")
fi
if [[ "$OVERWRITE" == "1" ]]; then
  SCALING_ARGS+=(--overwrite)
fi
bash eval/run_g_first_step_residual_scaling.sh "${SCALING_ARGS[@]}"

echo "Stratified results: $STRATIFIED_ROOT"
echo "Scaled residual results: $SCALING_ROOT"
