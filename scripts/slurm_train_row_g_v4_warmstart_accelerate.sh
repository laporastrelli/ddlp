#!/bin/bash
#SBATCH --job-name=ddlp_balls_Gv4_accel
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_balls_Gv4_warmstart_accel_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="/vol/bitbucket/lr4617/ddlp_minimal_equivariant"
PYTHON="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
ACCELERATE="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate"
DATA_ROOT="${DATA_ROOT:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant/data/BALLS_INTERACTION}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
NUM_EPOCHS="${NUM_EPOCHS:-150}"
SEED="${SEED:-0}"
CHECKPOINT_ALIAS="${CHECKPOINT_ALIAS:-best}"
CONFIG_ROOT="${CONFIG_ROOT:-${REPO}/outputs/slurm_configs/matrix_a_g_row_g_v4_warmstart}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO}/outputs/matrix_a_g}"

WARMSTART_SOURCE_RUN="${WARMSTART_SOURCE_RUN:-${REPO}/outputs/matrix_a_g_deterministic_v4/balls/ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_freeze_heatmap_warmup20/seed_0}"
case "${CHECKPOINT_ALIAS}" in
  best) WARMSTART_CHECKPOINT_NAME="stage1_native_best.pth" ;;
  best_lpips) WARMSTART_CHECKPOINT_NAME="stage1_native_best_lpips.pth" ;;
  last) WARMSTART_CHECKPOINT_NAME="stage1_native_last.pth" ;;
  *)
    echo "Unknown CHECKPOINT_ALIAS=${CHECKPOINT_ALIAS}; expected best, best_lpips, or last." >&2
    exit 2
    ;;
esac
WARMSTART_CHECKPOINT="${WARMSTART_CHECKPOINT:-${WARMSTART_SOURCE_RUN}/saves/${WARMSTART_CHECKPOINT_NAME}}"

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MASTER_PORT="${MASTER_PORT:-$((12000 + RANDOM % 20000))}"

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=eno1np0
export GLOO_SOCKET_IFNAME=eno1np0
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_ASYNC_ERROR_HANDLING=1

if [ -f /vol/cuda/12.0.0/setup.sh ]; then
  source /vol/cuda/12.0.0/setup.sh
fi

if [ ! -d "${REPO}" ]; then
  echo "Repository not found: ${REPO}" >&2
  exit 2
fi
if [ ! -x "${PYTHON}" ]; then
  echo "Python executable not found: ${PYTHON}" >&2
  exit 2
fi
if [ ! -x "${ACCELERATE}" ]; then
  echo "Accelerate executable not found: ${ACCELERATE}" >&2
  exit 2
fi
if [ ! -d "${DATA_ROOT}" ]; then
  echo "Dataset root not found: ${DATA_ROOT}" >&2
  echo "Set DATA_ROOT=/path/to/BALLS_INTERACTION before sbatch." >&2
  exit 2
fi

mkdir -p "${REPO}/slurm"
cd "${REPO}"

CONFIG="$("${PYTHON}" experiments/generate_row_g_v4_warmstart_config.py \
  --base-config "${REPO}/configs/experiments/matrix_a_g/balls/G/seed_0.json" \
  --config-root "${CONFIG_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --source-run "${WARMSTART_SOURCE_RUN}" \
  --checkpoint-path "${WARMSTART_CHECKPOINT}" \
  --checkpoint-alias "${CHECKPOINT_ALIAS}" \
  --dataset-root "${DATA_ROOT}" \
  --seed "${SEED}")"

echo "[config] ${CONFIG}"

if [ ! -f "${WARMSTART_CHECKPOINT}" ]; then
  echo "Warm-start checkpoint not found: ${WARMSTART_CHECKPOINT}" >&2
  exit 2
fi

nvidia-smi || true

COMMAND=("${ACCELERATE}" launch)
if [ "${NUM_PROCESSES}" -gt 1 ]; then
  COMMAND+=(--multi_gpu)
fi
COMMAND+=(--num_processes "${NUM_PROCESSES}")
COMMAND+=("${REPO}/train_ddlp_accelerate.py" -d "${CONFIG}")
if [ -n "${NUM_EPOCHS}" ]; then
  COMMAND+=(--num-epochs "${NUM_EPOCHS}")
fi

echo "[command] ${COMMAND[*]}"
exec "${COMMAND[@]}"
