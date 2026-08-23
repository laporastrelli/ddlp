#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
BALLS_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
POSITION_ROOT="${BALLS_ROOT}/G_v4_warmstart_position_only_native_delta_prior_first_step_residual_scaling_variable_difficulty"
MODE_ROOT="${BALLS_ROOT}/G_v4_warmstart_position_only_native_delta_prior_first_step_residual_scaling_variable_difficulty_residual_modes"

cd "$REPO_DIR"

summarize_mode() {
  local label="$1"
  local root="$2"
  local output_dir="${root}/comparison_all_cohorts_regime_stratified"
  local required="${root}/easy_structured/comparison_oob_filtered/scaled_response_curves.csv"
  if [[ ! -f "$required" ]]; then
    echo "Missing saved residual-scaling results for ${label}: ${required}" >&2
    return 1
  fi
  echo "[summarize] ${label}"
  PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
    "$PYTHON_BIN" eval/summarize_g_abs_variable_difficulty_residual_scaling.py \
    --experiment-root "$root" \
    --output-dir "$output_dir" \
    --views comparison_oob_filtered \
    --state-subsets free_flight collision_conditioned
}

summarize_mode position_only "$POSITION_ROOT"
summarize_mode momentum_only "${MODE_ROOT}/momentum_only"
summarize_mode pre_anchor_momentum "${MODE_ROOT}/pre_anchor_momentum"
summarize_mode position_velocity "${MODE_ROOT}/position_velocity"

echo "[done] regime-stratified summaries written for all four modes"
