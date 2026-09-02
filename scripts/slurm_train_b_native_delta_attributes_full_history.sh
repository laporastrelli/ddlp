#!/usr/bin/env bash
#SBATCH --job-name=ddlp_B_nd_attrH10
#SBATCH --partition=a30,a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_B_nd_attrH10_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
CONFIG="${CONFIG:-${REPO}/configs/experiments/matrix_b_native_delta_attribute_history/balls/B_native_delta_no_depth_no_transparency_full_history/seed_0.json}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
NUM_EPOCHS="${NUM_EPOCHS:-75}"
EXPECTED_POSITION_PRIOR="${EXPECTED_POSITION_PRIOR:-position_only_native_delta}"
EXPECTED_HISTORY="${EXPECTED_HISTORY:-10}"

if [[ ! -d "${REPO}" || ! -f "${CONFIG}" ]]; then
  echo "Repository or config is missing: REPO=${REPO} CONFIG=${CONFIG}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" || ! -x "${ACCELERATE_BIN}" ]]; then
  echo "DDLP Python or Accelerate executable is unavailable" >&2
  exit 2
fi

readarray -t CONTRACT < <(
  "${PYTHON_BIN}" -c '
import json
import sys

config = json.load(open(sys.argv[1]))
print(config["position_prior_type"])
print(config["attribute_prior_type"])
print(config["attribute_dynamics_history_length"])
print(config["use_depth"])
print(config["use_transparency"])
print(config["num_epochs"])
print(config["load_model"])
print(config.get("pretrained_path"))
print(config.get("max_train_steps"))
print(config.get("accelerate_num_processes"))
' "${CONFIG}"
)
if [[ "${CONTRACT[0]}" != "${EXPECTED_POSITION_PRIOR}" \
   || "${CONTRACT[1]}" != "all_native" \
   || "${CONTRACT[2]}" != "${EXPECTED_HISTORY}" \
   || "${CONTRACT[3]}" != "False" \
   || "${CONTRACT[4]}" != "False" \
   || "${CONTRACT[5]}" != "75" \
   || "${CONTRACT[6]}" != "False" \
   || "${CONTRACT[7]}" != "None" \
   || "${CONTRACT[8]}" != "None" \
   || "${CONTRACT[9]}" != "${NUM_PROCESSES}" \
   || "${NUM_EPOCHS}" != "75" ]]; then
  echo "Config does not satisfy the 75-epoch scratch contract" >&2
  exit 2
fi

if [[ -f /vol/cuda/12.0.0/setup.sh ]]; then
  source /vol/cuda/12.0.0/setup.sh
fi
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export MASTER_PORT="${MASTER_PORT:-$((12000 + RANDOM % 20000))}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
ALLOCATED_CPUS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$((ALLOCATED_CPUS / NUM_PROCESSES))"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

if [[ "${NUM_PROCESSES}" -gt 1 ]]; then
  export NCCL_IB_DISABLE=1
  export NCCL_P2P_DISABLE=1
  export NCCL_SHM_DISABLE=1
  DISTRIBUTED_IFNAME="$(
    "${PYTHON_BIN}" "${REPO}/experiments/select_distributed_interface.py"
  )"
  export NCCL_SOCKET_IFNAME="${DISTRIBUTED_IFNAME}"
  export GLOO_SOCKET_IFNAME="${DISTRIBUTED_IFNAME}"
  echo "[distributed] socket_interface=${DISTRIBUTED_IFNAME}"
fi

mkdir -p "${REPO}/slurm"
cd "${REPO}"
nvidia-smi

COMMAND=("${ACCELERATE_BIN}" launch)
if [[ "${NUM_PROCESSES}" -gt 1 ]]; then
  COMMAND+=(--multi_gpu)
fi
COMMAND+=(
  --num_processes "${NUM_PROCESSES}"
  "${REPO}/train_ddlp_accelerate.py"
  -d "${CONFIG}"
  --num-epochs "${NUM_EPOCHS}"
)
echo "[config] ${CONFIG}"
echo "[command] ${COMMAND[*]}"
exec "${COMMAND[@]}"
