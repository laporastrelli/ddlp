#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
OUTPUT_DIR="${REPO_DIR}/outputs/matrix_a_g/balls/rollout_eval"
CELLS=(A B)
STAGE="stage1"
CHECKPOINT="last"
SPLIT="valid"
HORIZON="100"
COND_STEPS="10"
BATCH_SIZE="1"
DEVICE="cuda:0"
DEVICES=()
METRIC_BATCH_SIZE="16"
MAX_EPISODES=""
N_ACTIVE="3"
SLOT_NMS_DISTANCE_PX="8.0"
RADIUS_PX="4.0"
CONTACT_MARGIN_PX="1.0"
SKIP_PERCEPTUAL=0
NO_SAVE_ARRAYS=0
DRY_RUN=0
RUN_PARALLEL=1
EXTRA_EVAL_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  eval/run_ab_prior_rollout_eval.sh [options]

Runs eval/eval_ab_prior_rollout.py and then eval/summarize_ab_rollout.py
against the same output directory.

Common options:
  --cells A B                 Cells to evaluate and summarize. Default: A B
  --checkpoint last           Checkpoint alias/path. Default: last
  --horizon 100               Rollout horizon. Use "full" for full split length. Default: 100
  --cond-steps 10             Number of conditioning frames. Default: 10
  --batch-size 1              Evaluation dataloader batch size. Default: 1
  --device cuda:0             Device for rollout evaluation. Default: cuda:0
  --devices cuda:2 cuda:3     Optional per-cell devices for parallel evaluation.
  --metric-batch-size 16      Batch size for frame perceptual metrics. Default: 16
  --output-dir PATH           Evaluation output directory.
  --run-root PATH             Matrix run root containing A/B folders.
  --stage stage1              Stage subfolder under each seed. Default: stage1
  --max-episodes N            Optional cap for debugging.
  --skip-perceptual           Skip SSIM/LPIPS computation.
  --no-save-arrays            Do not save rollout_arrays.npz.
  --sequential                Evaluate cells one after another instead of in parallel.
  --dry-run                   Resolve configs/checkpoints only.
  -h, --help                  Show this help.

Environment:
  PYTHON_BIN=/path/to/python   Override Python executable.

Example:
  cd /data2/users/lr4617/ddlp_minimal_equivariant
  eval/run_ab_prior_rollout_eval.sh --cells A B --checkpoint last --horizon 100 --device cuda:0
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cells)
      shift
      CELLS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        CELLS+=("$1")
        shift
      done
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --horizon)
      HORIZON="$2"
      shift 2
      ;;
    --cond-steps)
      COND_STEPS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        DEVICES+=("$1")
        shift
      done
      ;;
    --metric-batch-size)
      METRIC_BATCH_SIZE="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --split)
      SPLIT="$2"
      shift 2
      ;;
    --max-episodes)
      MAX_EPISODES="$2"
      shift 2
      ;;
    --n-active)
      N_ACTIVE="$2"
      shift 2
      ;;
    --slot-nms-distance-px)
      SLOT_NMS_DISTANCE_PX="$2"
      shift 2
      ;;
    --radius-px)
      RADIUS_PX="$2"
      shift 2
      ;;
    --contact-margin-px)
      CONTACT_MARGIN_PX="$2"
      shift 2
      ;;
    --skip-perceptual)
      SKIP_PERCEPTUAL=1
      shift
      ;;
    --no-save-arrays)
      NO_SAVE_ARRAYS=1
      shift
      ;;
    --sequential)
      RUN_PARALLEL=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_EVAL_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#CELLS[@]} -eq 0 ]]; then
  echo "error: --cells must include at least one cell" >&2
  exit 2
fi

COMMON_EVAL_ARGS=(
  --repo-dir "${REPO_DIR}"
  --run-root "${RUN_ROOT}"
  --stage "${STAGE}"
  --checkpoint "${CHECKPOINT}"
  --split "${SPLIT}"
  --cond-steps "${COND_STEPS}"
  --batch-size "${BATCH_SIZE}"
  --n-active "${N_ACTIVE}"
  --slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}"
  --radius-px "${RADIUS_PX}"
  --contact-margin-px "${CONTACT_MARGIN_PX}"
  --metric-batch-size "${METRIC_BATCH_SIZE}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ "${HORIZON}" != "full" ]]; then
  COMMON_EVAL_ARGS+=(--horizon "${HORIZON}")
fi
if [[ -n "${MAX_EPISODES}" ]]; then
  COMMON_EVAL_ARGS+=(--max-episodes "${MAX_EPISODES}")
fi
if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then
  COMMON_EVAL_ARGS+=(--skip-perceptual)
fi
if [[ "${NO_SAVE_ARRAYS}" -eq 1 ]]; then
  COMMON_EVAL_ARGS+=(--no-save-arrays)
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  COMMON_EVAL_ARGS+=(--dry-run)
fi
if [[ ${#EXTRA_EVAL_ARGS[@]} -gt 0 ]]; then
  COMMON_EVAL_ARGS+=("${EXTRA_EVAL_ARGS[@]}")
fi

SUMMARY_CMD=(
  "${PYTHON_BIN}" eval/summarize_ab_rollout.py
  --eval-dir "${OUTPUT_DIR}"
  --cells "${CELLS[@]}"
)

cd "${REPO_DIR}"

cell_device() {
  local idx="$1"
  if [[ ${#DEVICES[@]} -gt 0 ]]; then
    echo "${DEVICES[$((idx % ${#DEVICES[@]}))]}"
  else
    echo "${DEVICE}"
  fi
}

run_cell_eval() {
  local cell="$1"
  local device="$2"
  local cmd=(
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py
    "${COMMON_EVAL_ARGS[@]}"
    --cells "${cell}"
    --device "${device}"
  )
  echo "[eval:${cell}] ${cmd[*]}"
  "${cmd[@]}"
}

if [[ "${RUN_PARALLEL}" -eq 1 && ${#CELLS[@]} -gt 1 ]]; then
  pids=()
  pid_cells=()
  for idx in "${!CELLS[@]}"; do
    cell="${CELLS[$idx]}"
    device="$(cell_device "${idx}")"
    run_cell_eval "${cell}" "${device}" &
    pids+=("$!")
    pid_cells+=("${cell}")
  done

  status=0
  for idx in "${!pids[@]}"; do
    if wait "${pids[$idx]}"; then
      echo "[eval:${pid_cells[$idx]}] completed"
    else
      echo "[eval:${pid_cells[$idx]}] failed" >&2
      status=1
    fi
  done
  if [[ "${status}" -ne 0 ]]; then
    exit "${status}"
  fi
else
  for idx in "${!CELLS[@]}"; do
    run_cell_eval "${CELLS[$idx]}" "$(cell_device "${idx}")"
  done
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[done] dry run completed; summary skipped because metric files were not generated"
  exit 0
fi

echo "[summary] ${SUMMARY_CMD[*]}"
"${SUMMARY_CMD[@]}"

echo "[done] results written to ${OUTPUT_DIR}"
