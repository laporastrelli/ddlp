#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"

EVAL_DIR="${REPO_DIR}/outputs/matrix_a_g/balls/rollout_eval_long_horizon_960"
SAMPLES_DIR="${EVAL_DIR}/diagnostic_samples_k12"
HORIZON=960
SPLIT=test
COND_STEPS=10
K=12
DIAGNOSTIC_DEVICES=(cuda:0)
DIAGNOSTIC_JOBS=1
RENDER_DEVICE=cuda:0
COMPUTE_DIAGNOSTICS=0
OVERWRITE_DIAGNOSTICS=0
RENDER_SLOTS=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  eval/run_abg_long_horizon_diagnostic_samples.sh [options]

Selects k=12 metric-diagnostic A/B/G episodes and renders full-horizon
dashboard videos for each selected episode.

Options:
  --compute-diagnostics       Re-run A/B/G long-horizon eval with per-episode diagnostics.
  --devices cuda:0 cuda:2     Devices for the optional diagnostics pass.
  --jobs N                    Concurrent jobs for the optional diagnostics pass.
  --render-device cuda:0      Device for selected-sample rendering. Default: cuda:0.
  --eval-dir DIR              Long-horizon eval directory.
  --samples-dir DIR           Diagnostic sample output directory.
  --horizon N                 Rollout horizon. Default: 960.
  --split test|valid|train    Dataset split. Default: test.
  --cond-steps N              Conditioning frames. Default: 10.
  --render-slots 1,2,3        Optional subset of selected slots to render.
  --overwrite-diagnostics     Recompute existing long-horizon cell summaries.
  --dry-run                   Print what would run.
  -h, --help                  Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --compute-diagnostics) COMPUTE_DIAGNOSTICS=1; shift ;;
    --devices)
      shift
      DIAGNOSTIC_DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DIAGNOSTIC_DEVICES+=("$1"); shift; done
      ;;
    --jobs) DIAGNOSTIC_JOBS="$2"; shift 2 ;;
    --render-device) RENDER_DEVICE="$2"; shift 2 ;;
    --eval-dir) EVAL_DIR="$2"; shift 2 ;;
    --samples-dir) SAMPLES_DIR="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --cond-steps) COND_STEPS="$2"; shift 2 ;;
    --render-slots) RENDER_SLOTS="$2"; shift 2 ;;
    --overwrite-diagnostics) OVERWRITE_DIAGNOSTICS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${REPO_DIR}"
mkdir -p "${SAMPLES_DIR}"

echo "[info] eval_dir=${EVAL_DIR}"
echo "[info] samples_dir=${SAMPLES_DIR}"
echo "[info] horizon=${HORIZON}"
echo "[info] split=${SPLIT}"

if [[ "${COMPUTE_DIAGNOSTICS}" -eq 1 ]]; then
  cmd=(
    bash eval/run_abg_long_horizon_unsupervised_rollout.sh
    --output-dir "${EVAL_DIR}"
    --horizon "${HORIZON}"
    --split "${SPLIT}"
    --cond-steps "${COND_STEPS}"
    --jobs "${DIAGNOSTIC_JOBS}"
    --devices "${DIAGNOSTIC_DEVICES[@]}"
    --save-episode-diagnostics
  )
  if [[ "${OVERWRITE_DIAGNOSTICS}" -eq 1 ]]; then cmd+=(--overwrite); fi
  echo "[diagnostics] ${cmd[*]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then "${cmd[@]}"; fi
fi

select_cmd=(
  "${PYTHON_BIN}" eval/select_abg_long_horizon_diagnostic_samples.py
  --eval-dir "${EVAL_DIR}"
  --output-dir "${SAMPLES_DIR}"
  --k "${K}"
)
echo "[select] ${select_cmd[*]}"
if [[ "${DRY_RUN}" -eq 0 ]]; then "${select_cmd[@]}"; fi

render_cmd=(
  "${PYTHON_BIN}" eval/render_abg_long_horizon_diagnostic_dashboards.py
  --eval-dir "${EVAL_DIR}"
  --samples-dir "${SAMPLES_DIR}"
  --horizon "${HORIZON}"
  --split "${SPLIT}"
  --cond-steps "${COND_STEPS}"
  --device "${RENDER_DEVICE}"
)
if [[ -n "${RENDER_SLOTS}" ]]; then render_cmd+=(--slots "${RENDER_SLOTS}"); fi
if [[ "${DRY_RUN}" -eq 1 ]]; then render_cmd+=(--dry-run); fi
echo "[render] ${render_cmd[*]}"
if [[ "${DRY_RUN}" -eq 0 ]]; then "${render_cmd[@]}"; fi

echo "[done] diagnostic sample workflow"
