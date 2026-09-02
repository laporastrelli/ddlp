#!/usr/bin/env bash
#SBATCH --job-name=ddlp_B_pvnd_attrH10_resume
#SBATCH --partition=a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/vol/bitbucket/lr4617/ddlp_minimal_equivariant/slurm/ddlp_B_pvnd_attrH10_resume_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lr4617
#SBATCH --export=NIL

set -euo pipefail

# Slurm's NIL export mode avoids the failing --get-user-env path.  Define a
# complete batch environment here, then allow child processes to inherit it.
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export SLURM_EXPORT_ENV=ALL

REPO="/vol/bitbucket/lr4617/ddlp_minimal_equivariant"
BASE_CONFIG="${REPO}/configs/experiments/matrix_b_native_delta_attribute_history/balls/B_position_velocity_native_delta_no_depth_no_transparency_full_history/seed_0.json"
RESUME_CHECKPOINT="${REPO}/outputs/matrix_a_g/balls/B_position_velocity_native_delta_no_depth_no_transparency_full_history/seed_0/stage1/saves/stage1_native_last.pth"
OUTPUT_DIR="${REPO}/outputs/matrix_a_g/balls/B_position_velocity_native_delta_no_depth_no_transparency_full_history/seed_0/stage1"
CONFIG_ROOT="${REPO}/outputs/slurm_configs/B_position_velocity_native_delta_no_depth_no_transparency_full_history_resume"
DATA_ROOT="${REPO}/data/BALLS_INTERACTION"
RESUME_LAUNCHER="${REPO}/scripts/slurm_train_matrix_B_accelerate_resume.sh"

for required_path in \
  "${BASE_CONFIG}" \
  "${RESUME_CHECKPOINT}" \
  "${RESUME_LAUNCHER}"; do
  if [[ ! -f "${required_path}" ]]; then
    echo "Required file is missing: ${required_path}" >&2
    exit 2
  fi
done
if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Dataset directory is missing: ${DATA_ROOT}" >&2
  exit 2
fi

export BASE_CONFIG
export RESUME_CHECKPOINT
export OUTPUT_DIR
export CONFIG_ROOT
export DATA_ROOT
export NUM_EPOCHS=75
export NUM_PROCESSES=1
export SEED=0
export DRY_RUN="${DRY_RUN:-0}"

exec /bin/bash "${RESUME_LAUNCHER}"
