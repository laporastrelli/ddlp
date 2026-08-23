#!/usr/bin/env bash
#SBATCH --time=3-00:00:00
#SBATCH --mail-type=END,FAIL

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
CONFIG=""
MODE="fresh"
EXPECTED_PARTITION=""
SOURCE_REVISION=""
SOURCE_DIFF_SHA256=""
RUNTIME_ROOT=""

usage() {
  cat <<'EOF'
Usage: scripts/slurm_train_ab_warmstart_2x4.sh [options]

Required:
  --config PATH
  --mode fresh|resume
  --source-revision REV
  --source-diff-sha256 SHA

Options:
  --repo PATH
  --expected-partition NAME
  --runtime-root PATH
  --python-bin PATH
  --accelerate-bin PATH
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --expected-partition) EXPECTED_PARTITION="$2"; shift 2 ;;
    --source-revision) SOURCE_REVISION="$2"; shift 2 ;;
    --source-diff-sha256) SOURCE_DIFF_SHA256="$2"; shift 2 ;;
    --runtime-root) RUNTIME_ROOT="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --accelerate-bin) ACCELERATE_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${CONFIG}" || -z "${SOURCE_REVISION}" || -z "${SOURCE_DIFF_SHA256}" ]]; then
  echo "--config, --source-revision and --source-diff-sha256 are required" >&2
  exit 2
fi
case "${MODE}" in
  fresh|resume) ;;
  *) echo "--mode must be fresh or resume" >&2; exit 2 ;;
esac
if [[ -n "${EXPECTED_PARTITION}" && "${SLURM_JOB_PARTITION:-}" != "${EXPECTED_PARTITION}" ]]; then
  echo "expected partition ${EXPECTED_PARTITION}; received ${SLURM_JOB_PARTITION:-unset}" >&2
  exit 2
fi

RUNTIME_ROOT="${RUNTIME_ROOT:-${REPO}/outputs/runtime_configs/matrix_ab_ae_warmstart_2x4}"
if [[ ! -d "${REPO}" || ! -f "${CONFIG}" ]]; then
  echo "repository or canonical config is missing" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" || ! -x "${ACCELERATE_BIN}" ]]; then
  echo "DDLP Python or Accelerate executable is unavailable" >&2
  exit 2
fi
EXPECTED_GPUS="$("${PYTHON_BIN}" -c '
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
print(config["accelerate_num_processes"])
' "${CONFIG}")"
case "${EXPECTED_GPUS}" in
  1) MIN_TOTAL_CPUS=8 ;;
  2) MIN_TOTAL_CPUS=12 ;;
  *) echo "config requests unsupported process count: ${EXPECTED_GPUS}" >&2; exit 2 ;;
esac
MIN_MEMORY_MB=65536
ALLOCATED_CPUS="${SLURM_CPUS_ON_NODE:-${SLURM_JOB_CPUS_PER_NODE:-${SLURM_CPUS_PER_TASK:-0}}}"
ALLOCATED_CPUS="${ALLOCATED_CPUS%%(*}"
ALLOCATED_CPUS="${ALLOCATED_CPUS%%,*}"
if [[ ! "${ALLOCATED_CPUS}" =~ ^[0-9]+$ || "${ALLOCATED_CPUS}" -lt "${MIN_TOTAL_CPUS}" ]]; then
  echo "at least ${MIN_TOTAL_CPUS} allocated CPUs are required" >&2
  exit 2
fi
if [[ "${SLURM_MEM_PER_NODE:-0}" -lt "${MIN_MEMORY_MB}" ]]; then
  echo "at least ${MIN_MEMORY_MB} MB node memory is required" >&2
  exit 2
fi
if [[ -f /vol/cuda/12.0.0/setup.sh ]]; then
  source /vol/cuda/12.0.0/setup.sh
fi
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export MASTER_PORT="${MASTER_PORT:-$((12000 + RANDOM % 20000))}"
export OMP_NUM_THREADS="$((ALLOCATED_CPUS / EXPECTED_GPUS))"
if [[ "${OMP_NUM_THREADS}" -lt 1 ]]; then
  OMP_NUM_THREADS=1
fi
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
if [[ "${EXPECTED_GPUS}" -gt 1 ]]; then
  # Match the transport settings used by the known-working multi-A30 jobs on
  # gpucluster. The default NCCL transports can hang on the first collective.
  export NCCL_IB_DISABLE=1
  export NCCL_P2P_DISABLE=1
  export NCCL_SHM_DISABLE=1
  INTERFACE_ARGS=()
  if [[ -n "${DDLP_DISTRIBUTED_IFNAME:-}" ]]; then
    INTERFACE_ARGS+=(--override "${DDLP_DISTRIBUTED_IFNAME}")
  fi
  DISTRIBUTED_IFNAME="$(
    "${PYTHON_BIN}" "${REPO}/experiments/select_distributed_interface.py" \
      "${INTERFACE_ARGS[@]}"
  )"
  export NCCL_SOCKET_IFNAME="${DISTRIBUTED_IFNAME}"
  export GLOO_SOCKET_IFNAME="${DISTRIBUTED_IFNAME}"
  export NCCL_DEBUG=INFO
  export TORCH_DISTRIBUTED_DEBUG=DETAIL
  echo "[distributed] socket_interface=${DISTRIBUTED_IFNAME}"
fi

cd "${REPO}"
"${PYTHON_BIN}" experiments/source_provenance.py   --repo-dir "${REPO}"   --expect-revision "${SOURCE_REVISION}"   --expect-diff-sha256 "${SOURCE_DIFF_SHA256}"

VISIBLE_GPUS="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if [[ "${VISIBLE_GPUS}" -ne "${EXPECTED_GPUS}" ]]; then
  echo "expected ${EXPECTED_GPUS} visible GPU(s), found ${VISIBLE_GPUS}" >&2
  exit 2
fi

RUNTIME_CONFIG="$("${PYTHON_BIN}"   experiments/prepare_ab_warmstart_runtime_config.py   --canonical-config "${CONFIG}"   --mode "${MODE}"   --runtime-root "${RUNTIME_ROOT}"   --source-revision "${SOURCE_REVISION}"   --source-diff-sha256 "${SOURCE_DIFF_SHA256}")"

echo "[job] ${SLURM_JOB_ID:-unset} mode=${MODE}"
echo "[config] ${RUNTIME_CONFIG}"
echo "[resources] GPUs=${VISIBLE_GPUS} CPUs=${ALLOCATED_CPUS} RAM_MB=${SLURM_MEM_PER_NODE} OMP=${OMP_NUM_THREADS}"
nvidia-smi

LAUNCH=("${ACCELERATE_BIN}" launch)
if [[ "${EXPECTED_GPUS}" -gt 1 ]]; then
  LAUNCH+=(--multi_gpu)
fi
LAUNCH+=(--num_processes "${EXPECTED_GPUS}" "${REPO}/train_ddlp_accelerate.py" -d "${RUNTIME_CONFIG}")
exec "${LAUNCH[@]}"
