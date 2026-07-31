#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-ddlp}}"
mkdir -p "${MPLCONFIGDIR}"
RUN_ROOT="${REPO_DIR}/outputs/matrix_a_g/balls"
BASELINE_DIR="${RUN_ROOT}/rollout_eval_best_lpips"
SWEEP_ROOT="${RUN_ROOT}/rollout_eval_finetune_sweep"
MANIFEST=""
MANIFEST_TSV=""
CELLS=(A B)
STAGE_GLOBS=()
CHECKPOINT_KINDS=()
DEVICES=(cuda:0)
JOBS=1
HORIZON="100"
COND_STEPS="10"
BATCH_SIZE="1"
METRIC_BATCH_SIZE="16"
MAX_EPISODES=""
EPISODE_IDS_FILE=""
N_ACTIVE="3"
SLOT_SELECTION_MODE="nms"
SLOT_NMS_DISTANCE_PX="8.0"
RADIUS_PX="4.0"
CONTACT_MARGIN_PX="1.0"
SKIP_PERCEPTUAL=0
NO_SAVE_ARRAYS=1
DRY_RUN=0
OVERWRITE=0
RANK_AFTER=1
AUGMENT_AFTER=1
COPY_BEST=0
HASH_CHECKPOINTS=0
EXTRA_EVAL_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  eval/run_ab_finetune_rollout_eval_sweep.sh [options]

Evaluates every available A/B checkpoint produced by Stage-2 multi-step
rollout fine-tuning from the Stage-1 best-LPIPS checkpoints, ranks the
results against rollout_eval_best_lpips, and augments that baseline directory
with the selected finetuned-best A/B evaluations.

Common options:
  --devices cuda:0 cuda:1     Devices used round-robin. Default: cuda:0
  --jobs N                    Max concurrent evaluations. Default: 1
  --cells A B                 Cells to sweep. Default: A B
  --stage-glob GLOB           Stage glob under <cell>/seed_0; repeatable.
                              Supports recursive ** patterns.
  --checkpoint-kinds KINDS    Filter to init, entry, epoch, best, and/or last.
                              Default: evaluate every available kind.
  --hash-checkpoints          Record checkpoint SHA-256 values in the manifest.
  --horizon 100|full          Evaluation horizon. Default: 100
  --cond-steps 10             Conditioning frames. Default: 10
  --batch-size 1              Evaluation dataloader batch size. Default: 1
  --metric-batch-size 16      Frame metric batch size. Default: 16
  --max-episodes N            Optional debug cap.
  --episode-ids-file PATH     Fixed dataset episode cohort JSON/text file.
  --n-active N                Number of active objects. Default: 3
  --slot-selection-mode MODE  nms|direct. Default: nms
  --skip-perceptual           Skip SSIM/LPIPS computation.
  --save-arrays               Save rollout_arrays.npz for every checkpoint.
  --no-save-arrays            Do not save rollout_arrays.npz. Default.
  --overwrite                 Recompute existing candidate eval outputs.
  --no-rank                   Do not run final ranking summary.
  --no-augment                Do not add A_finetuned_best/B_finetuned_best links.
  --copy-best                 Copy selected best dirs instead of symlinking them.
  --dry-run                   Build manifest and print eval commands only.
  -h, --help                  Show this help.

Outputs:
  outputs/matrix_a_g/balls/rollout_eval_finetune_sweep/
  outputs/matrix_a_g/balls/rollout_eval_best_lpips/A_finetuned_best
  outputs/matrix_a_g/balls/rollout_eval_best_lpips/B_finetuned_best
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
      CELLS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do CELLS+=("$1"); shift; done
      ;;
    --stage-glob) STAGE_GLOBS+=("$2"); shift 2 ;;
    --checkpoint-kinds)
      shift
      CHECKPOINT_KINDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        case "$1" in
          init|entry|epoch|best|last) CHECKPOINT_KINDS+=("$1") ;;
          *)
            echo "error: unsupported checkpoint kind $1" >&2
            exit 2
            ;;
        esac
        shift
      done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --cond-steps) COND_STEPS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --metric-batch-size) METRIC_BATCH_SIZE="$2"; shift 2 ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --episode-ids-file) EPISODE_IDS_FILE="$2"; shift 2 ;;
    --n-active) N_ACTIVE="$2"; shift 2 ;;
    --slot-selection-mode) SLOT_SELECTION_MODE="$2"; shift 2 ;;
    --slot-nms-distance-px) SLOT_NMS_DISTANCE_PX="$2"; shift 2 ;;
    --radius-px) RADIUS_PX="$2"; shift 2 ;;
    --contact-margin-px) CONTACT_MARGIN_PX="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --baseline-dir) BASELINE_DIR="$2"; shift 2 ;;
    --sweep-root) SWEEP_ROOT="$2"; shift 2 ;;
    --skip-perceptual) SKIP_PERCEPTUAL=1; shift ;;
    --save-arrays) NO_SAVE_ARRAYS=0; shift ;;
    --no-save-arrays) NO_SAVE_ARRAYS=1; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --no-rank) RANK_AFTER=0; shift ;;
    --no-augment) AUGMENT_AFTER=0; shift ;;
    --copy-best) COPY_BEST=1; shift ;;
    --hash-checkpoints) HASH_CHECKPOINTS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_EVAL_ARGS+=("$1"); shift ;;
  esac
done

if [[ ${#CELLS[@]} -eq 0 || ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: --cells and --devices must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 ]]; then
  echo "error: --jobs must be >= 1" >&2
  exit 2
fi

RUN_ROOT="$(realpath "${RUN_ROOT}")"
BASELINE_DIR="$(realpath "${BASELINE_DIR}")"
mkdir -p "${SWEEP_ROOT}"
SWEEP_ROOT="$(realpath "${SWEEP_ROOT}")"
MANIFEST="${SWEEP_ROOT}/finetune_checkpoint_manifest.json"
MANIFEST_TSV="${SWEEP_ROOT}/finetune_checkpoint_manifest.tsv"
LOG_DIR="${SWEEP_ROOT}/logs"
mkdir -p "${LOG_DIR}"

cd "${REPO_DIR}"

echo "[manifest] ${MANIFEST}"
manifest_cmd=(
  "${PYTHON_BIN}" eval/build_ab_finetune_checkpoint_manifest.py
  --run-root "${RUN_ROOT}"
  --sweep-root "${SWEEP_ROOT}"
  --cells "${CELLS[@]}"
  --write-manifest "${MANIFEST}"
  --write-tsv "${MANIFEST_TSV}"
)
for stage_glob in "${STAGE_GLOBS[@]}"; do
  manifest_cmd+=(--stage-glob "${stage_glob}")
done
if [[ "${#CHECKPOINT_KINDS[@]}" -gt 0 ]]; then
  manifest_cmd+=(--checkpoint-kinds "${CHECKPOINT_KINDS[@]}")
fi
if [[ "${HASH_CHECKPOINTS}" -eq 1 ]]; then
  manifest_cmd+=(--hash-checkpoints)
fi
"${manifest_cmd[@]}"

device_for_index() {
  local idx="$1"
  echo "${DEVICES[$((idx % ${#DEVICES[@]}))]}"
}

wait_for_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${JOBS}" ]]; do
    sleep 5
  done
}

declare -A DEVICE_PIDS=()
declare -A DEVICE_LABELS=()
STATUS=0

wait_for_device_slot() {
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

wait_for_all_devices() {
  local device
  for device in "${!DEVICE_PIDS[@]}"; do
    wait_for_device_slot "${device}"
  done
}

run_eval_entry() {
  local label="$1"
  local cell="$2"
  local stage="$3"
  local checkpoint="$4"
  local output_dir="$5"
  local device="$6"
  local summary="${output_dir}/${cell}/rollout_eval_summary.json"
  local log="${LOG_DIR}/${label}.log"

  if [[ "${OVERWRITE}" -ne 1 && -f "${summary}" ]]; then
    echo "[skip] ${label} already has ${summary}"
    return 0
  fi

  cmd=(
    "${PYTHON_BIN}" eval/eval_ab_prior_rollout.py
    --repo-dir "${REPO_DIR}"
    --run-root "${RUN_ROOT}"
    --cells "${cell}"
    --stage "${stage}"
    --checkpoint "${checkpoint}"
    --split valid
    --cond-steps "${COND_STEPS}"
    --batch-size "${BATCH_SIZE}"
    --n-active "${N_ACTIVE}"
    --slot-selection-mode "${SLOT_SELECTION_MODE}"
    --slot-nms-distance-px "${SLOT_NMS_DISTANCE_PX}"
    --radius-px "${RADIUS_PX}"
    --contact-margin-px "${CONTACT_MARGIN_PX}"
    --metric-batch-size "${METRIC_BATCH_SIZE}"
    --device "${device}"
    --output-dir "${output_dir}"
  )
  if [[ "${HORIZON}" != "full" ]]; then cmd+=(--horizon "${HORIZON}"); fi
  if [[ -n "${MAX_EPISODES}" ]]; then cmd+=(--max-episodes "${MAX_EPISODES}"); fi
  if [[ -n "${EPISODE_IDS_FILE}" ]]; then
    cmd+=(--episode-ids-file "${EPISODE_IDS_FILE}")
  fi
  if [[ "${SKIP_PERCEPTUAL}" -eq 1 ]]; then cmd+=(--skip-perceptual); fi
  if [[ "${NO_SAVE_ARRAYS}" -eq 1 ]]; then cmd+=(--no-save-arrays); fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then cmd+=(--dry-run); fi
  if [[ ${#EXTRA_EVAL_ARGS[@]} -gt 0 ]]; then cmd+=("${EXTRA_EVAL_ARGS[@]}"); fi

  echo "[eval] ${label} device=${device}"
  echo "[log] ${log}"
  echo "[command] ${cmd[*]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "${cmd[@]}" >"${log}" 2>&1
  fi
}

idx=0
while IFS=$'\t' read -r label cell stage checkpoint output_dir; do
  [[ -n "${label}" ]] || continue
  device="$(device_for_index "${idx}")"
  wait_for_slot
  wait_for_device_slot "${device}"
  run_eval_entry "${label}" "${cell}" "${stage}" "${checkpoint}" "${output_dir}" "${device}" &
  DEVICE_PIDS["${device}"]="$!"
  DEVICE_LABELS["${device}"]="${label}"
  idx=$((idx + 1))
done < "${MANIFEST_TSV}"

wait_for_all_devices
if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[done] dry run completed; ranking skipped because metric files were not generated"
  exit 0
fi

if [[ "${RANK_AFTER}" -eq 1 ]]; then
  rank_cmd=(
    "${PYTHON_BIN}" eval/summarize_ab_finetune_checkpoint_sweep.py
    --manifest "${MANIFEST}"
    --sweep-root "${SWEEP_ROOT}"
    --baseline-dir "${BASELINE_DIR}"
    --cells "${CELLS[@]}"
  )
  if [[ "${AUGMENT_AFTER}" -eq 1 ]]; then
    rank_cmd+=(--augment-dir "${BASELINE_DIR}")
  else
    rank_cmd+=(--no-augment)
  fi
  if [[ "${COPY_BEST}" -eq 1 ]]; then rank_cmd+=(--copy-best); fi
  if [[ "${OVERWRITE}" -eq 1 ]]; then rank_cmd+=(--overwrite-augment); fi

  echo "[rank] ${rank_cmd[*]}"
  "${rank_cmd[@]}"
fi

echo "[done] finetune rollout evaluation sweep"
