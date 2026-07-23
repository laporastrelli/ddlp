#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
DATASET_LABEL="stage2_balls_size1p5_vel1p5_dyn3"
BASE_CONFIG="${REPO_DIR}/configs/balls.json"
DATA_ROOT="${REPO_DIR}/data/stage2_balls_size1p5_vel1p5_dyn3_hdf5"
AE_CONFIG_ROOT="${REPO_DIR}/configs/experiments/stage2_deterministic_ae_controlled"
AE_OUTPUT_ROOT="${REPO_DIR}/outputs/stage2_deterministic_ae_controlled"
AB_CONFIG_ROOT="${REPO_DIR}/configs/experiments/matrix_ab_k5_framewise_warmstart"
AB_OUTPUT_ROOT="${REPO_DIR}/outputs/matrix_ab_k5_framewise_warmstart"
PHASE="ae"
SEED=0
GENERATE_ONLY=0
DEVICE_GROUPS=("0,1" "2,3")

FIXED_VARIANT="ae_k5_fixed_attributes_controlled"
FRAMEWISE_VARIANT="ae_k5_framewise_attributes"

usage() {
  cat <<'EOF'
Usage: experiments/run_k5_attribute_temporality_pipeline.sh [options]

Options:
  --phase ae|ab             Train the sibling AEs or warmstarted A/B. Default: ae
  --device-groups G1 G2     Two comma-separated CUDA groups. Default: 0,1 2,3
  --seed N                  Default: 0
  --generate-only           Generate configs without training
  --data-root PATH
  --ae-output-root PATH
  --ab-output-root PATH
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --device-groups) DEVICE_GROUPS=("$2" "$3"); shift 3 ;;
    --seed) SEED="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --ae-output-root) AE_OUTPUT_ROOT="$2"; shift 2 ;;
    --ab-output-root) AB_OUTPUT_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${PHASE}" != "ae" && "${PHASE}" != "ab" ]]; then
  echo "--phase must be ae or ab" >&2
  exit 2
fi

cd "${REPO_DIR}"

generate_ae() {
  local mode="$1"
  local variant="$2"
  "${PYTHON_BIN}" experiments/generate_stage2_deterministic_ae_config.py \
    --base-config "${BASE_CONFIG}" \
    --config-root "${AE_CONFIG_ROOT}" \
    --output-root "${AE_OUTPUT_ROOT}" \
    --data-root "${DATA_ROOT}" \
    --dataset-label "${DATASET_LABEL}" \
    --ds-name stage2_balls \
    --n-kp-enc 5 \
    --num-dynamic-objects 3 \
    --proposal-scale-head-init 0.20 \
    --scale-min 0.10 \
    --scale-max 0.35 \
    --num-static-frames 10 \
    --timestep-horizon 30 \
    --cond-steps 30 \
    --attribute-mode "${mode}" \
    --variant-name "${variant}" \
    --proposal-freeze-epoch 30 \
    --train-window-mode sliding \
    --batch-size 16 \
    --num-epochs 150 \
    --seed "${SEED}"
}

launch_ddp() {
  local config="$1"
  local output_dir="$2"
  local group="$3"
  local count
  count="$(awk -F, '{print NF}' <<<"${group}")"
  mkdir -p "${output_dir}"
  echo "[launch] GPUs=${group} config=${config}"
  CUDA_VISIBLE_DEVICES="${group}" "${ACCELERATE_BIN}" launch \
    --num_processes "${count}" \
    train_ddlp_accelerate.py -d "${config}" \
    >"${output_dir}/pipeline_driver.log" 2>&1 &
  LAUNCHED_PID=$!
}

if [[ "${PHASE}" == "ae" ]]; then
  FIXED_CONFIG="$(generate_ae fixed "${FIXED_VARIANT}")"
  FRAMEWISE_CONFIG="$(generate_ae framewise "${FRAMEWISE_VARIANT}")"
  "${PYTHON_BIN}" experiments/validate_k5_attribute_temporality_pipeline.py \
    --fixed-config "${FIXED_CONFIG}" \
    --framewise-config "${FRAMEWISE_CONFIG}"
  echo "[fixed-config] ${FIXED_CONFIG}"
  echo "[framewise-config] ${FRAMEWISE_CONFIG}"
  if ((GENERATE_ONLY)); then
    exit 0
  fi
  FIXED_DIR="${AE_OUTPUT_ROOT}/${DATASET_LABEL}/${FIXED_VARIANT}/seed_${SEED}"
  FRAMEWISE_DIR="${AE_OUTPUT_ROOT}/${DATASET_LABEL}/${FRAMEWISE_VARIANT}/seed_${SEED}"
  launch_ddp "${FIXED_CONFIG}" "${FIXED_DIR}" "${DEVICE_GROUPS[0]}"
  fixed_pid="${LAUNCHED_PID}"
  launch_ddp "${FRAMEWISE_CONFIG}" "${FRAMEWISE_DIR}" "${DEVICE_GROUPS[1]}"
  framewise_pid="${LAUNCHED_PID}"
  fixed_status=0
  framewise_status=0
  wait "${fixed_pid}" || fixed_status=$?
  wait "${framewise_pid}" || framewise_status=$?
  if ((fixed_status != 0 || framewise_status != 0)); then
    echo "AE training failed: fixed=${fixed_status}, framewise=${framewise_status}" >&2
    exit 1
  fi
  echo "[done] controlled fixed/framewise AE pair"
  exit 0
fi

FRAMEWISE_CONFIG="${AE_CONFIG_ROOT}/${DATASET_LABEL}/${FRAMEWISE_VARIANT}/seed_${SEED}.json"
FRAMEWISE_CHECKPOINT="${AE_OUTPUT_ROOT}/${DATASET_LABEL}/${FRAMEWISE_VARIANT}/seed_${SEED}/saves/stage1_native_best_lpips.pth"
if [[ ! -f "${FRAMEWISE_CONFIG}" ]]; then
  echo "missing framewise AE config: ${FRAMEWISE_CONFIG}" >&2
  exit 1
fi
if [[ ! -f "${FRAMEWISE_CHECKPOINT}" && "${GENERATE_ONLY}" -eq 0 ]]; then
  echo "missing trained framewise AE checkpoint: ${FRAMEWISE_CHECKPOINT}" >&2
  exit 1
fi

"${PYTHON_BIN}" experiments/generate_ab_k5_framewise_warmstart_configs.py \
  --ae-config "${FRAMEWISE_CONFIG}" \
  --ae-checkpoint "${FRAMEWISE_CHECKPOINT}" \
  --config-root "${AB_CONFIG_ROOT}" \
  --output-root "${AB_OUTPUT_ROOT}" \
  --seed "${SEED}" \
  --num-epochs 75

A_CELL="A_k5_framewise_ae_warmstart"
B_CELL="B_k5_framewise_ae_warmstart"
A_CONFIG="${AB_CONFIG_ROOT}/${DATASET_LABEL}/${A_CELL}/seed_${SEED}.json"
B_CONFIG="${AB_CONFIG_ROOT}/${DATASET_LABEL}/${B_CELL}/seed_${SEED}.json"
VALIDATE_ARGS=(
  --fixed-config "${AE_CONFIG_ROOT}/${DATASET_LABEL}/${FIXED_VARIANT}/seed_${SEED}.json"
  --framewise-config "${FRAMEWISE_CONFIG}"
  --a-config "${A_CONFIG}"
  --b-config "${B_CONFIG}"
)
if [[ -f "${FRAMEWISE_CHECKPOINT}" ]]; then
  VALIDATE_ARGS+=(--checkpoint "${FRAMEWISE_CHECKPOINT}")
fi
"${PYTHON_BIN}" experiments/validate_k5_attribute_temporality_pipeline.py \
  "${VALIDATE_ARGS[@]}"

if ((GENERATE_ONLY)); then
  exit 0
fi

A_DIR="${AB_OUTPUT_ROOT}/${DATASET_LABEL}/${A_CELL}/seed_${SEED}/stage1"
B_DIR="${AB_OUTPUT_ROOT}/${DATASET_LABEL}/${B_CELL}/seed_${SEED}/stage1"
launch_ddp "${A_CONFIG}" "${A_DIR}" "${DEVICE_GROUPS[0]}"
a_pid="${LAUNCHED_PID}"
launch_ddp "${B_CONFIG}" "${B_DIR}" "${DEVICE_GROUPS[1]}"
b_pid="${LAUNCHED_PID}"
a_status=0
b_status=0
wait "${a_pid}" || a_status=$?
wait "${b_pid}" || b_status=$?
if ((a_status != 0 || b_status != 0)); then
  echo "A/B training failed: A=${a_status}, B=${b_status}" >&2
  exit 1
fi
echo "[done] K=5 framewise-AE warmstarted A/B pair"
