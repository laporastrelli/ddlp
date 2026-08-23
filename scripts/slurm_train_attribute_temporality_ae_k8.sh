#!/bin/bash
#SBATCH --time=3-00:00:00
#SBATCH --mail-type=END,FAIL

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
TARGET_PROFILE="${TARGET_PROFILE:-stage2_k8}"
ATTRIBUTE_MODE="${ATTRIBUTE_MODE:-framewise}"
SEED="${SEED:-0}"
NUM_EPOCHS="${NUM_EPOCHS:-150}"
RESUME_MODE="${RESUME_MODE:-auto}"
SOURCE_REVISION="${SOURCE_REVISION:-}"
SOURCE_DIFF_SHA256="${SOURCE_DIFF_SHA256:-}"
CONFIG_ROOT="${CONFIG_ROOT:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"

usage() {
  cat <<'EOF'
Usage: scripts/slurm_train_attribute_temporality_ae_k8.sh [options]

Trains a deterministic AE slot-count ablation. Each target reuses its
dataset's original profile and changes only n_kp_enc plus derived identity.

Options:
  --profile stage2_k8|balls_k6
  --attribute-mode fixed|framewise
  --seed N
  --num-epochs N
  --resume auto|never|required
  --repo PATH
  --source-revision REVISION
  --source-diff-sha256 HASH
  --config-root PATH
  --output-root PATH
  --python-bin PATH
  --accelerate-bin PATH
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --profile) TARGET_PROFILE="$2"; shift 2 ;;
    --attribute-mode) ATTRIBUTE_MODE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --resume) RESUME_MODE="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --source-revision) SOURCE_REVISION="$2"; shift 2 ;;
    --source-diff-sha256) SOURCE_DIFF_SHA256="$2"; shift 2 ;;
    --config-root) CONFIG_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --accelerate-bin) ACCELERATE_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${SOURCE_REVISION}" || -z "${SOURCE_DIFF_SHA256}" ]]; then
  echo "--source-revision and --source-diff-sha256 are required" >&2
  exit 2
fi
CONFIG_ROOT="${CONFIG_ROOT:-${REPO}/outputs/runtime_configs/deterministic_ae_attribute_temporality}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO}/outputs/deterministic_ae_attribute_temporality}"

case "${TARGET_PROFILE}" in
  stage2_k8)
    BASE_PROFILE="stage2_k5"
    PROFILE_LABEL="stage2_k8"
    N_KP_ENC=8
    EXPECTED_PARTITION="a40"
    EXPECTED_GPUS=2
    MIN_TOTAL_CPUS=12
    MIN_MEMORY_MB=65536
    ;;
  balls_k6)
    BASE_PROFILE="balls_k3"
    PROFILE_LABEL="balls_k6"
    N_KP_ENC=6
    EXPECTED_PARTITION="a30"
    EXPECTED_GPUS=1
    MIN_TOTAL_CPUS=8
    MIN_MEMORY_MB=32768
    ;;
  *)
    echo "--profile must be stage2_k8 or balls_k6" >&2
    exit 2
    ;;
esac

if [[ "${SLURM_JOB_PARTITION:-}" != "${EXPECTED_PARTITION}" ]]; then
  echo "profile ${PROFILE_LABEL} requires partition ${EXPECTED_PARTITION}; " \
       "received ${SLURM_JOB_PARTITION:-unset}" >&2
  exit 2
fi

# On multi-GPU A40 allocations, this cluster exposes SLURM_CPUS_PER_TASK as
# CPUs per launched process. Validate and divide the total node allocation.
ALLOCATED_CPUS="${SLURM_CPUS_ON_NODE:-${SLURM_JOB_CPUS_PER_NODE:-${SLURM_CPUS_PER_TASK:-0}}}"
ALLOCATED_CPUS="${ALLOCATED_CPUS%%(*}"
ALLOCATED_CPUS="${ALLOCATED_CPUS%%,*}"
if [[ ! "${ALLOCATED_CPUS}" =~ ^[0-9]+$ ]]; then
  echo "could not resolve total Slurm CPU allocation: ${ALLOCATED_CPUS}" >&2
  exit 2
fi
echo "[slurm-cpus] total=${ALLOCATED_CPUS} per_task=${SLURM_CPUS_PER_TASK:-unset} job_cpus_per_node=${SLURM_JOB_CPUS_PER_NODE:-unset}"
if [[ "${ALLOCATED_CPUS}" -lt "${MIN_TOTAL_CPUS}" ]]; then
  echo "profile ${PROFILE_LABEL} requires at least ${MIN_TOTAL_CPUS} total CPUs; " \
       "received ${ALLOCATED_CPUS}" >&2
  exit 2
fi
if [[ "${SLURM_MEM_PER_NODE:-0}" -lt "${MIN_MEMORY_MB}" ]]; then
  echo "profile ${PROFILE_LABEL} requires at least ${MIN_MEMORY_MB} MB RAM" >&2
  exit 2
fi
if [[ ! -d "${REPO}" || ! -x "${PYTHON_BIN}" || ! -x "${ACCELERATE_BIN}" ]]; then
  echo "repository or ddlp executables are unavailable" >&2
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

cd "${REPO}"
"${PYTHON_BIN}" experiments/source_provenance.py \
  --repo-dir "${REPO}" \
  --expect-revision "${SOURCE_REVISION}" \
  --expect-diff-sha256 "${SOURCE_DIFF_SHA256}"

VISIBLE_GPUS="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if [[ "${VISIBLE_GPUS}" -ne "${EXPECTED_GPUS}" ]]; then
  echo "profile ${PROFILE_LABEL} expected ${EXPECTED_GPUS} visible GPUs; " \
       "found ${VISIBLE_GPUS}" >&2
  exit 2
fi

echo "[job] ${SLURM_JOB_ID} profile=${PROFILE_LABEL} partition=${SLURM_JOB_PARTITION}"
echo "[resources] GPUs=${VISIBLE_GPUS} CPUs=${ALLOCATED_CPUS} RAM_MB=${SLURM_MEM_PER_NODE} OMP_THREADS=${OMP_NUM_THREADS}"
nvidia-smi

exec "${REPO}/experiments/run_attribute_temporality_ae_pipeline.sh" \
  --profile "${BASE_PROFILE}" \
  --n-kp-enc "${N_KP_ENC}" \
  --profile-label "${PROFILE_LABEL}" \
  --attribute-mode "${ATTRIBUTE_MODE}" \
  --trainer accelerate \
  --num-processes "${EXPECTED_GPUS}" \
  --seed "${SEED}" \
  --num-epochs "${NUM_EPOCHS}" \
  --resume "${RESUME_MODE}" \
  --config-root "${CONFIG_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --source-revision "${SOURCE_REVISION}" \
  --source-diff-sha256 "${SOURCE_DIFF_SHA256}"
