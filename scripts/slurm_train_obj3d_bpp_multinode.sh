#!/usr/bin/env bash
#SBATCH --job-name=ddlp_obj3d_Bpp
#SBATCH --partition=a30
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_obj3d_Bpp_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
CONFIG="${CONFIG:-${REPO}/configs/experiments/matrix_ab_obj3d128/Bpp_temporal_all_fg_pair_bias_depth_transparency_full_history/seed_0.json}"
export REPO PYTHON_BIN ACCELERATE_BIN CONFIG

if [[ "${SLURM_NNODES:-0}" != "2" || "${SLURM_NTASKS:-0}" != "2" ]]; then
  echo "This launcher requires exactly two nodes and two total tasks" >&2
  exit 2
fi
if [[ ! -d "${REPO}" || ! -f "${CONFIG}" ]]; then
  echo "Repository or config is missing: REPO=${REPO} CONFIG=${CONFIG}" >&2
  exit 2
fi

readarray -t CONTRACT < <(
  PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN}" -c '
import json
import pathlib
import sys

config = json.load(open(sys.argv[1]))
assert config["experiment_cell"] == "Bpp_temporal_all_fg_pair_bias_depth_transparency_full_history"
assert config["position_prior_type"] == "temporal_all_foreground_pair_bias_native_delta"
assert config["dynamics_prior_type"] == "temporal_all_foreground_pair_bias_native_delta"
assert config["attribute_prior_type"] == "all_native"
assert config["attribute_dynamics_history_length"] == 10
assert config["start_dyn_epoch"] == 15
assert config["accelerate_num_processes"] == 2
assert config["accelerate_preserve_global_batch_size"] is True
global_batch_size = int(config["batch_size"])
gradient_accumulation_steps = int(
    config.get("gradient_accumulation_steps", 1)
)
batch_divisor = (
    int(config["accelerate_num_processes"])
    * gradient_accumulation_steps
)
assert global_batch_size > 0
assert gradient_accumulation_steps > 0
assert global_batch_size % batch_divisor == 0
assert config["use_depth"] is True
assert config["use_transparency"] is True
assert config["dynamics_pair_bias_symmetric"] is True
assert config["dynamics_pair_bias_num_layers"] == config["pint_layers"]
assert config["dynamics_pair_bias_max_abs"] == 1.0
assert config["dynamics_pair_bias_directional_max_abs"] == 1.0
assert config["dynamics_pair_bias_detach_static"] is True
assert config["dynamics_pair_bias_content_norm"] == "layernorm"
for split in ("train", "val", "test"):
    assert (pathlib.Path(config["root"]) / split).is_dir()
print(config["output_dir"])
print(config.get("load_model"))
print(global_batch_size)
print(global_batch_size // batch_divisor)
' "${CONFIG}"
)
OUTPUT_DIR="${CONTRACT[0]}"
GLOBAL_BATCH_SIZE="${CONTRACT[2]}"
PER_PROCESS_BATCH_SIZE="${CONTRACT[3]}"
if [[ "${CONTRACT[1]}" == "False" && -d "${OUTPUT_DIR}" ]] \
   && find "${OUTPUT_DIR}" -mindepth 1 -print -quit | grep -q . \
   && [[ "${ALLOW_NONEMPTY_OUTPUT:-0}" != "1" ]]; then
  echo "Refusing scratch launch into non-empty output: ${OUTPUT_DIR}" >&2
  exit 2
fi

if [[ -f /vol/cuda/12.0.0/setup.sh ]]; then
  source /vol/cuda/12.0.0/setup.sh
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${OMP_NUM_THREADS}}"

readarray -t ALLOCATED_HOSTS < <(
  scontrol show hostnames "${SLURM_JOB_NODELIST}"
)
MASTER_ADDR="${ALLOCATED_HOSTS[0]}"
MASTER_PORT="${MASTER_PORT:-$((15000 + SLURM_JOB_ID % 20000))}"
export MASTER_ADDR MASTER_PORT

cd "${REPO}"
mkdir -p "${OUTPUT_DIR}/provenance"
git rev-parse HEAD > "${OUTPUT_DIR}/provenance/git_commit.txt"
git status --short > "${OUTPUT_DIR}/provenance/git_status.txt"
git diff --binary > "${OUTPUT_DIR}/provenance/tracked_source.patch"
cp "${CONFIG}" "${OUTPUT_DIR}/provenance/launch_config.json"
cp "$0" "${OUTPUT_DIR}/provenance/launcher.sh"
echo "[job] ${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST}"
echo "[rendezvous] ${MASTER_ADDR}:${MASTER_PORT}"
echo "[config] ${CONFIG}"
echo "[output] ${OUTPUT_DIR}"
echo "[batch] global=${GLOBAL_BATCH_SIZE} per_process=${PER_PROCESS_BATCH_SIZE}"

srun --kill-on-bad-exit=1 --export=ALL bash -lc '
  set -euo pipefail
  if [[ -n "${DISTRIBUTED_IFNAME_OVERRIDE:-}" ]]; then
    IFACE="$("${PYTHON_BIN}" \
      "${REPO}/experiments/select_distributed_interface.py" \
      --override "${DISTRIBUTED_IFNAME_OVERRIDE}")"
  else
    IFACE="$("${PYTHON_BIN}" \
      "${REPO}/experiments/select_distributed_interface.py")"
  fi
  export NCCL_SOCKET_IFNAME="${IFACE}"
  export GLOO_SOCKET_IFNAME="${IFACE}"
  echo "[rank ${SLURM_NODEID}] host=$(hostname) interface=${IFACE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total \
    --format=csv,noheader

  exec "${ACCELERATE_BIN}" launch \
    --multi_gpu \
    --same_network \
    --num_machines "${SLURM_NNODES}" \
    --num_processes "${SLURM_NTASKS}" \
    --machine_rank "${SLURM_NODEID}" \
    --main_process_ip "${MASTER_ADDR}" \
    --main_process_port "${MASTER_PORT}" \
    "${REPO}/train_ddlp_accelerate.py" \
    -d "${CONFIG}"
'
