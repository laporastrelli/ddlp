#!/usr/bin/env bash
#SBATCH --time=00:30:00
#SBATCH --mail-type=FAIL

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
CONFIG=""
EXPECTED_PARTITION=""
BATCH_SIZE=16
EPOCH=5
SOURCE_REVISION=""
SOURCE_DIFF_SHA256=""

while (($#)); do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --expected-partition) EXPECTED_PARTITION="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --epoch) EPOCH="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --source-revision) SOURCE_REVISION="$2"; shift 2 ;;
    --source-diff-sha256) SOURCE_DIFF_SHA256="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --config PATH --expected-partition NAME --source-revision REV --source-diff-sha256 SHA"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${CONFIG}" || -z "${SOURCE_REVISION}" || -z "${SOURCE_DIFF_SHA256}" ]]; then
  echo "config and source provenance are required" >&2
  exit 2
fi
if [[ -n "${EXPECTED_PARTITION}" && "${SLURM_JOB_PARTITION:-}" != "${EXPECTED_PARTITION}" ]]; then
  echo "partition mismatch" >&2
  exit 2
fi
if [[ ! -f "${CONFIG}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "config or Python executable is missing" >&2
  exit 2
fi

if [[ -f /vol/cuda/12.0.0/setup.sh ]]; then
  source /vol/cuda/12.0.0/setup.sh
fi
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

cd "${REPO}"
"${PYTHON_BIN}" experiments/source_provenance.py   --repo-dir "${REPO}"   --expect-revision "${SOURCE_REVISION}"   --expect-diff-sha256 "${SOURCE_DIFF_SHA256}"
VISIBLE_GPUS="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if [[ "${VISIBLE_GPUS}" -ne 1 ]]; then
  echo "smoke job requires exactly one visible GPU" >&2
  exit 2
fi
nvidia-smi
exec "${PYTHON_BIN}" experiments/smoke_ab_warmstart_2x4.py   --config "${CONFIG}"   --epoch "${EPOCH}"   --batch-size "${BATCH_SIZE}"   --device cuda
