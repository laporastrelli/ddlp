#!/usr/bin/env bash
#SBATCH --job-name=ddlp_B_pvnd_attrH10
#SBATCH --partition=a30,a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_B_pvnd_attrH10_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617

set -euo pipefail

REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
export REPO
export CONFIG="${CONFIG:-${REPO}/configs/experiments/matrix_b_native_delta_attribute_history/balls/B_position_velocity_native_delta_no_depth_no_transparency_full_history/seed_0.json}"
export EXPECTED_POSITION_PRIOR="position_velocity_native_delta"
export EXPECTED_HISTORY=10
export NUM_PROCESSES=2
export NUM_EPOCHS=75

exec bash "${REPO}/scripts/slurm_train_b_native_delta_attributes_full_history.sh"
