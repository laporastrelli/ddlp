#!/usr/bin/env bash
#SBATCH --job-name=ddlp_B_nd_attr_75
#SBATCH --array=0-1
#SBATCH --partition=a30
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_B_nd_attr_75_%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
export REPO
export NUM_PROCESSES=2
export NUM_EPOCHS=75

TASK_ID="${SLURM_ARRAY_TASK_ID:-}"
if [[ -z "${TASK_ID}" ]]; then
  echo "Submit this runner with sbatch so SLURM_ARRAY_TASK_ID is defined" >&2
  exit 2
fi

case "${TASK_ID}" in
  0)
    RUNNER="${REPO}/scripts/slurm_train_b_native_delta_attributes_full_history.sh"
    ;;
  1)
    RUNNER="${REPO}/scripts/slurm_train_b_native_delta_attributes_markov1.sh"
    ;;
  *)
    echo "Unexpected array task ${TASK_ID}; expected 0 or 1" >&2
    exit 2
    ;;
esac

echo "[array-task] ${TASK_ID} runner=${RUNNER}"
exec bash "${RUNNER}"
