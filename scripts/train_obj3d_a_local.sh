#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
CONFIG="${CONFIG:-${REPO}/configs/experiments/matrix_ab_obj3d128/A_legacy_depth_transparency_matched/seed_0.json}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"
MASTER_PORT="${MASTER_PORT:-19621}"
export CUDA_VISIBLE_DEVICES MASTER_PORT

if [[ ! -d "${REPO}" || ! -f "${CONFIG}" ]]; then
  echo "Repository or config is missing: REPO=${REPO} CONFIG=${CONFIG}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" || ! -x "${ACCELERATE_BIN}" ]]; then
  echo "DDLP Python or Accelerate executable is unavailable" >&2
  exit 2
fi

readarray -t CONTRACT < <(
  PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN}" -c '
import json
import pathlib
import sys

config = json.load(open(sys.argv[1]))
assert config["experiment_cell"] == "A_legacy_depth_transparency_matched"
assert config["position_prior_type"] == "legacy"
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

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# This PCIe-only A6000 host stalls in the initial collective when NCCL P2P is
# enabled. Keep shared-memory transport available, but disable direct P2P.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${OMP_NUM_THREADS}}"

cd "${REPO}"
mkdir -p "${OUTPUT_DIR}/provenance"
git rev-parse HEAD > "${OUTPUT_DIR}/provenance/git_commit.txt"
git status --short > "${OUTPUT_DIR}/provenance/git_status.txt"
git diff --binary > "${OUTPUT_DIR}/provenance/tracked_source.patch"
cp "${CONFIG}" "${OUTPUT_DIR}/provenance/launch_config.json"
cp "$0" "${OUTPUT_DIR}/provenance/launcher.sh"
echo "[config] ${CONFIG}"
echo "[output] ${OUTPUT_DIR}"
echo "[batch] global=${GLOBAL_BATCH_SIZE} per_process=${PER_PROCESS_BATCH_SIZE}"
echo "[visible GPUs] ${CUDA_VISIBLE_DEVICES}"
echo "[NCCL] P2P_DISABLE=${NCCL_P2P_DISABLE}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader

exec "${ACCELERATE_BIN}" launch \
  --multi_gpu \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MASTER_PORT}" \
  "${REPO}/train_ddlp_accelerate.py" \
  -d "${CONFIG}"
