#!/usr/bin/env bash
#SBATCH --job-name=ddlp_A_legacy_75
#SBATCH --partition=a30
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_A_legacy_75_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
export REPO
export CONFIG="${REPO}/configs/experiments/matrix_b_native_delta_attribute_history/balls/A_legacy_no_depth_no_transparency_matched/seed_0.json"
export EXPECTED_POSITION_PRIOR=legacy
export EXPECTED_HISTORY=10
export NUM_PROCESSES=2
export NUM_EPOCHS=75
RUNNER="${REPO}/scripts/slurm_train_b_native_delta_attributes_full_history.sh"

echo "[matched-cell-a] runner=${RUNNER} config=${CONFIG}"
exec bash "${RUNNER}"
