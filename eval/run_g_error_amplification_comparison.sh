#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
OUTPUT_ROOT="outputs/matrix_a_g/balls/G_v4_warmstart_vs_native_delta_error_amplification"
BOOTSTRAP_SAMPLES="1000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --bootstrap-samples)
      BOOTSTRAP_SAMPLES="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

cd "$REPO_DIR"
mkdir -p "$OUTPUT_ROOT"

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/compare_g_stratified_error_amplification.py \
  --output-root "$OUTPUT_ROOT" \
  --mode position_velocity \
  --exclude-episode-ids 116,194,195 \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/compare_g_scaled_residual_response.py \
  --output-root "$OUTPUT_ROOT" \
  --episode-manifest "$OUTPUT_ROOT/paired_episode_manifest.json" \
  --mode position_velocity \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

echo "Wrote error-amplification checkpoint comparison to $OUTPUT_ROOT"
