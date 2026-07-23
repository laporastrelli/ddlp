#!/bin/bash
#SBATCH --job-name=ddlp_balls_B_resume
#SBATCH --gres=gpu:2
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
NUM_PROCESSES="${NUM_PROCESSES:-2}"
# Total target epochs, not additional epochs. Empty means use the config value.
NUM_EPOCHS="${NUM_EPOCHS:-150}"
SEED="${SEED:-0}"
BASE_CONFIG="${BASE_CONFIG:-${REPO}/configs/experiments/matrix_a_g_resume/balls/B/seed_${SEED}.json}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-${REPO}/outputs/matrix_a_g/balls/B/seed_${SEED}/stage1/saves/stage1_native_last.pth}"
RESUME_CONFIG="${RESUME_CONFIG:-${REPO}/outputs/slurm_configs/matrix_B_resume/balls/B/seed_${SEED}.json}"
DRY_RUN="${DRY_RUN:-0}"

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
  echo "Set DATA_ROOT=/path/to/BALLS_INTERACTION before sbatch." >&2
  exit 2
fi
if [ ! -f "${BASE_CONFIG}" ]; then
  echo "Base resume config not found: ${BASE_CONFIG}" >&2
  exit 2
fi
if [ ! -f "${RESUME_CHECKPOINT}" ]; then
  echo "Resume checkpoint not found: ${RESUME_CHECKPOINT}" >&2
  echo "Set RESUME_CHECKPOINT=/path/to/full_stage1_checkpoint.pth before sbatch." >&2
  exit 2
fi

mkdir -p "${REPO}/slurm"
cd "${REPO}"

CONFIG="$("${PYTHON}" -c '
import json
import sys
from pathlib import Path

import torch

base_config = Path(sys.argv[1]).expanduser().resolve()
resume_checkpoint = Path(sys.argv[2]).expanduser().resolve()
resume_config = Path(sys.argv[3]).expanduser().resolve()
data_root = Path(sys.argv[4]).expanduser().resolve()
repo = Path(sys.argv[5]).expanduser().resolve()

checkpoint = torch.load(resume_checkpoint, map_location="cpu")
if not isinstance(checkpoint, dict):
    raise SystemExit(
        f"{resume_checkpoint} is not a full training checkpoint dictionary"
    )
required = ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch")
missing = [key for key in required if key not in checkpoint]
if missing:
    raise SystemExit(
        "checkpoint is missing resume state "
        f"{missing}; use a full stage1 checkpoint, not weights-only"
    )
training_stage = checkpoint.get("training_stage", "native_ddlp")
if training_stage != "native_ddlp":
    raise SystemExit(
        f"checkpoint training_stage={training_stage!r}; expected native_ddlp"
    )

config = json.loads(base_config.read_text())
for key in ("output_dir", "stage2_output_dir"):
    value = config.get(key)
    marker = "/ddlp_minimal_equivariant/"
    if isinstance(value, str) and marker in value and not Path(value).exists():
        config[key] = str(repo / value.split(marker, 1)[1])

config["root"] = str(data_root)
config["load_model"] = True
config["pretrained_path"] = str(resume_checkpoint)
config["checkpoint_load_mode"] = "resume"
config["training_stage"] = training_stage
config["resume_from_checkpoint_epoch"] = int(checkpoint["epoch"])
config["resume_from_checkpoint_iteration"] = checkpoint.get("iteration")

resume_config.parent.mkdir(parents=True, exist_ok=True)
resume_config.write_text(json.dumps(config, indent=2) + "\n")
checkpoint_epoch = checkpoint["epoch"]
checkpoint_iteration = checkpoint.get("iteration")
print(
    f"[resume] checkpoint epoch={checkpoint_epoch}, "
    f"iteration={checkpoint_iteration}, "
    f"stage={training_stage}",
    file=sys.stderr,
)
print(resume_config)
' "${BASE_CONFIG}" "${RESUME_CHECKPOINT}" "${RESUME_CONFIG}" "${DATA_ROOT}" "${REPO}")"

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
