#!/bin/bash
#SBATCH --job-name=ddlp_balls_B_resume_accel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_balls_B_resume_accel_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="/vol/bitbucket/lr4617/ddlp_minimal_equivariant"
PYTHON="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
ACCELERATE="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate"
DATA_ROOT="${DATA_ROOT:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant/data/BALLS_INTERACTION}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-}"
SEED="${SEED:-0}"
DRY_RUN="${DRY_RUN:-0}"

BASE_CONFIG="${BASE_CONFIG:-${REPO}/configs/experiments/matrix_a_g_resume/balls/B/seed_${SEED}.json}"
DEFAULT_CHECKPOINT="${REPO}/outputs/matrix_a_g/balls/B/seed_${SEED}/stage1/saves/stage1_native_last.pth"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-${CHECKPOINT:-${DEFAULT_CHECKPOINT}}}"
CONFIG_ROOT="${CONFIG_ROOT:-${REPO}/outputs/slurm_configs/matrix_B_resume_accelerate}"

if [ -z "${OUTPUT_DIR:-}" ]; then
  CHECKPOINT_PARENT="$(dirname "${RESUME_CHECKPOINT}")"
  if [ "$(basename "${CHECKPOINT_PARENT}")" = "saves" ]; then
    OUTPUT_DIR="$(dirname "${CHECKPOINT_PARENT}")"
  else
    OUTPUT_DIR="${REPO}/outputs/matrix_a_g/balls/B/seed_${SEED}/stage1"
  fi
fi

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# Avoid default-port collisions if two distributed jobs land on the same node.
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
  # Recommended by the DoC GPU-cluster examples; harmless if CUDA is already configured.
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
  echo "Set DATA_ROOT=/path/to/BALLS_INTERACTION before sbatch, or copy the dataset there." >&2
  exit 2
fi
if [ ! -f "${BASE_CONFIG}" ]; then
  echo "Base config not found: ${BASE_CONFIG}" >&2
  exit 2
fi
if [ ! -f "${RESUME_CHECKPOINT}" ]; then
  echo "Resume checkpoint not found: ${RESUME_CHECKPOINT}" >&2
  echo "Set RESUME_CHECKPOINT=/path/to/full_checkpoint.pth before sbatch." >&2
  exit 2
fi

mkdir -p "${REPO}/slurm" "${CONFIG_ROOT}/balls/B"
cd "${REPO}"

CONFIG="${CONFIG_ROOT}/balls/B/seed_${SEED}.json"
"${PYTHON}" - "${BASE_CONFIG}" "${CONFIG}" "${DATA_ROOT}" "${RESUME_CHECKPOINT}" "${OUTPUT_DIR}" "${NUM_EPOCHS}" <<'PY'
import json
import sys
from pathlib import Path

base_config, output_config, data_root, checkpoint, output_dir, num_epochs = sys.argv[1:]
config = json.loads(Path(base_config).read_text())
config["root"] = str(Path(data_root).expanduser().resolve())
config["load_model"] = True
config["pretrained_path"] = str(Path(checkpoint).expanduser().resolve())
config["checkpoint_load_mode"] = "resume"
config["output_dir"] = str(Path(output_dir).expanduser().resolve())
config["resume_from_checkpoint"] = config["pretrained_path"]
if num_epochs:
    num_epochs = int(num_epochs)
    if num_epochs <= 0:
        raise SystemExit("NUM_EPOCHS must be positive when set")
    config["num_epochs"] = num_epochs
output_path = Path(output_config)
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(config, indent=2) + "\n")
print(output_path)
PY

"${PYTHON}" - "${RESUME_CHECKPOINT}" <<'PY'
import sys
import torch

checkpoint_path = sys.argv[1]
try:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
required = ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch")
missing = [key for key in required if not isinstance(checkpoint, dict) or key not in checkpoint]
if missing:
    raise SystemExit(
        "Checkpoint is not a full training checkpoint; missing "
        + ", ".join(missing)
        + ". Use a stage1_native_last/best checkpoint saved with optimizer and scheduler state."
    )
epoch = checkpoint["epoch"]
iteration = checkpoint.get("iteration", None)
print(f"[checkpoint] {checkpoint_path}")
print(f"[checkpoint] epoch={epoch}; train_ddlp_accelerate.py will resume at epoch {int(epoch) + 1}")
if iteration is not None:
    print(f"[checkpoint] iteration={iteration}")
PY

echo "[config] ${CONFIG}"
echo "[checkpoint] ${RESUME_CHECKPOINT}"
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
if [ "${DRY_RUN}" = "1" ]; then
  exit 0
fi
exec "${COMMAND[@]}"
