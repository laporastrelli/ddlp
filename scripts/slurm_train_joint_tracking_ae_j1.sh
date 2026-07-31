#!/bin/bash
#SBATCH --time=3-00:00:00
#SBATCH --mail-type=END,FAIL

set -euo pipefail

RUNNER_REPO="${REPO:-/vol/bitbucket/lr4617/ddlp_minimal_equivariant}"
EXPECT_REPO_VALUE=0
for ARG in "$@"; do
  if ((EXPECT_REPO_VALUE)); then
    RUNNER_REPO="${ARG}"
    break
  fi
  if [[ "${ARG}" == "--repo" ]]; then
    EXPECT_REPO_VALUE=1
  fi
done
COMMON_RUNNER="${RUNNER_REPO}/scripts/slurm_train_joint_tracking_ae_common.sh"
if [[ ! -x "${COMMON_RUNNER}" ]]; then
  echo "joint-tracking common runner is unavailable: ${COMMON_RUNNER}" >&2
  exit 2
fi
export JOINT_TRACKING_CELL=J1
exec "${COMMON_RUNNER}" "$@"
