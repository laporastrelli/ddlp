#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
CELL=""
SEED=0
NUM_EPOCHS=150
RESUME_MODE="never"
PROFILE_SELECTION="both"
DRY_RUN=0
MAIL_USER="${SLURM_MAIL_USER:-lr4617}"
CONFIG_ROOT="${REPO}/outputs/runtime_configs/deterministic_ae_joint_tracking"
OUTPUT_ROOT="${REPO}/outputs/deterministic_ae_joint_tracking"

unset SBATCH_GET_USER_ENV
unset SBATCH_EXPORT
unset SBATCH_EXPORT_ENV
unset SLURM_GET_USER_ENV
unset SLURM_EXPORT_ENV

usage() {
  cat <<'EOF'
Usage: experiments/submit_joint_tracking_ae_jobs.sh [options]

Required:
  --cell J0|J1

By default, submits the selected cell on both datasets:
  Stage-2 K=5: 2xA40, 12 CPUs, 64G RAM
  Balls K=3:   1xA30, 8 CPUs, 32G RAM

Options:
  --profile both|stage2_k5|balls_k3
  --seed N
  --num-epochs N
  --resume auto|never|required      Default: never
  --config-root PATH
  --output-root PATH
  --mail-user ADDRESS
  --dry-run
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --cell) CELL="$2"; shift 2 ;;
    --profile) PROFILE_SELECTION="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --resume) RESUME_MODE="$2"; shift 2 ;;
    --config-root) CONFIG_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --mail-user) MAIL_USER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${CELL}" in
  J0|J1) ;;
  *) echo "--cell must be J0 or J1" >&2; exit 2 ;;
esac
case "${PROFILE_SELECTION}" in
  both|stage2_k5|balls_k3) ;;
  *) echo "unsupported --profile ${PROFILE_SELECTION}" >&2; exit 2 ;;
esac
case "${RESUME_MODE}" in
  auto|never|required) ;;
  *) echo "--resume must be auto, never, or required" >&2; exit 2 ;;
esac

RUNNER="${REPO}/scripts/slurm_train_joint_tracking_ae_${CELL,,}.sh"
cd "${REPO}"
mkdir -p slurm "${CONFIG_ROOT}" "${OUTPUT_ROOT}"
mapfile -t SOURCE_STATE < <(
  "${PYTHON_BIN}" experiments/source_provenance.py \
    --repo-dir "${REPO}" --format lines
)
SOURCE_REVISION="${SOURCE_STATE[0]}"
SOURCE_DIFF_SHA256="${SOURCE_STATE[1]}"
echo "[source] revision=${SOURCE_REVISION}"
echo "[source] diff_sha256=${SOURCE_DIFF_SHA256}"

submit_profile() {
  local profile="$1"
  local partition="$2"
  local gpus="$3"
  local cpus="$4"
  local memory="$5"
  local job_name="$6"
  local log_name="$7"

  local command=(
    sbatch
    --parsable
    --partition="${partition}"
    --job-name="${job_name}"
    --gres="gpu:${gpus}"
    --cpus-per-task="${cpus}"
    --mem="${memory}"
    --time="3-00:00:00"
    --output="${REPO}/slurm/${log_name}_%j.out"
  )
  if [[ -n "${MAIL_USER}" ]]; then
    command+=(--mail-type=END,FAIL --mail-user="${MAIL_USER}")
  fi
  command+=(
    "${RUNNER}"
    --profile "${profile}"
    --seed "${SEED}"
    --num-epochs "${NUM_EPOCHS}"
    --resume "${RESUME_MODE}"
    --repo "${REPO}"
    --source-revision "${SOURCE_REVISION}"
    --source-diff-sha256 "${SOURCE_DIFF_SHA256}"
    --config-root "${CONFIG_ROOT}"
    --output-root "${OUTPUT_ROOT}"
  )

  if ((DRY_RUN)); then
    printf '[dry-run]'
    printf ' %q' "${command[@]}"
    printf '\n'
    return
  fi
  local job_id
  job_id="$("${command[@]}")"
  echo "[submitted] ${CELL} ${profile} time=3-00:00:00 job_id=${job_id}"
}

if [[ "${PROFILE_SELECTION}" == "both" || "${PROFILE_SELECTION}" == "stage2_k5" ]]; then
  submit_profile \
    stage2_k5 a40 2 12 64G "ddlp_${CELL,,}_s2k5" \
    "joint_${CELL,,}_stage2_k5"
fi
if [[ "${PROFILE_SELECTION}" == "both" || "${PROFILE_SELECTION}" == "balls_k3" ]]; then
  submit_profile \
    balls_k3 a30 1 8 32G "ddlp_${CELL,,}_ballsk3" \
    "joint_${CELL,,}_balls_k3"
fi
