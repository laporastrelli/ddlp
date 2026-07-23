#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/outputs/matrix_a_g}"
CHECKPOINT_ALIAS="best"
SEED=0
DEVICES=(cuda:0)
JOBS=1
NUM_EPOCHS=""
GENERATE_ONLY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_g_prior_representation_ablation.sh [options]

Generates and trains the first G/A representation-prior ablation set:
  1. G_v4_warmstart_position_only_native_delta_prior
  2. A_k3_g_warmstart_legacy_prior
  3. G_v4_end_to_end

Options:
  --seed N                    Seed/config to generate. Default: 0
  --checkpoint-alias NAME     G warmstart checkpoint alias: best, best_lpips, or last. Default: best
  --devices cuda:0 cuda:2     Devices used round-robin. Default: cuda:0
  --jobs N                    Max concurrent trainings. Default: 1
  --num-epochs N              Override num_epochs for train_ddlp.py.
  --output-root DIR           Output root containing balls/<variant>/seed_N/stage1.
  --generate-only             Generate configs/registries only.
  --dry-run                   Print commands after generating configs.
  -h, --help                  Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --checkpoint-alias) CHECKPOINT_ALIAS="$2"; shift 2 ;;
    --devices)
      shift
      DEVICES=()
      while [[ $# -gt 0 && "$1" != --* ]]; do DEVICES+=("$1"); shift; done
      ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ${#DEVICES[@]} -eq 0 ]]; then
  echo "error: --devices must be non-empty" >&2
  exit 2
fi
if [[ "${JOBS}" -lt 1 ]]; then
  echo "error: --jobs must be >= 1" >&2
  exit 2
fi

OUTPUT_ROOT="$(realpath "${OUTPUT_ROOT}")"
cd "${REPO_DIR}"

VARIANTS=(
  G_v4_warmstart_position_only_native_delta_prior
  A_k3_g_warmstart_legacy_prior
  G_v4_end_to_end
)
PRIOR_TYPES=(
  position_only_native_delta
  legacy
  free_collision
)
DISABLE_WARMSTART=(
  0
  0
  1
)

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

run_variant() {
  local variant="$1"
  local prior_type="$2"
  local disable_warmstart="$3"
  local device="$4"
  local run_dir="${OUTPUT_ROOT}/balls/${variant}/seed_${SEED}"
  local log="${run_dir}/ablation_runner.log"
  mkdir -p "${run_dir}"

  gen_cmd=(
    "${PYTHON_BIN}" experiments/generate_row_g_v4_warmstart_config.py
    --variant-name "${variant}"
    --position-prior-type "${prior_type}"
    --checkpoint-alias "${CHECKPOINT_ALIAS}"
    --seed "${SEED}"
    --output-root "${OUTPUT_ROOT}"
  )
  if [[ "${disable_warmstart}" -eq 1 ]]; then
    gen_cmd+=(--disable-warmstart)
  fi

  echo "[generate] ${variant} prior=${prior_type} disable_warmstart=${disable_warmstart}"
  echo "[command] ${gen_cmd[*]}"
  local config
  config="$("${gen_cmd[@]}")"
  echo "[config] ${config}"

  if [[ "${GENERATE_ONLY}" -eq 1 ]]; then
    return 0
  fi

  train_cmd=("${PYTHON_BIN}" train_ddlp.py -d "${config}")
  if [[ -n "${NUM_EPOCHS}" ]]; then
    train_cmd+=(--num-epochs "${NUM_EPOCHS}")
  fi
  echo "[train] ${variant} device=${device}"
  echo "[log] ${log}"
  echo "[command] DDLP_DEVICE=${device} ${train_cmd[*]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    DDLP_DEVICE="${device}" "${train_cmd[@]}" >"${log}" 2>&1
  fi
}

for idx in "${!VARIANTS[@]}"; do
  device="$(device_for_index "${idx}")"
  wait_for_slot
  wait_for_device_slot "${device}"
  run_variant \
    "${VARIANTS[$idx]}" \
    "${PRIOR_TYPES[$idx]}" \
    "${DISABLE_WARMSTART[$idx]}" \
    "${device}" &
  DEVICE_PIDS["${device}"]="$!"
  DEVICE_LABELS["${device}"]="${VARIANTS[$idx]}"
done

wait_for_all_devices
if [[ "${STATUS}" -ne 0 ]]; then
  exit "${STATUS}"
fi

echo "[done] G prior/representation ablation setup"
