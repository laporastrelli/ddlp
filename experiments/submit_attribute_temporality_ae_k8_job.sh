#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
SEED=0
NUM_EPOCHS=150
RESUME_MODE="auto"
PROFILE_SELECTION="both"
DRY_RUN=0
MAIL_USER="${SLURM_MAIL_USER:-lr4617}"
CONFIG_ROOT="${REPO}/outputs/runtime_configs/deterministic_ae_attribute_temporality"
OUTPUT_ROOT="${REPO}/outputs/deterministic_ae_attribute_temporality"

# Keep compute-node environment reconstruction independent of the submit shell.
unset SBATCH_GET_USER_ENV
unset SBATCH_EXPORT
unset SBATCH_EXPORT_ENV
unset SLURM_GET_USER_ENV
unset SLURM_EXPORT_ENV

usage() {
  cat <<'EOF'
Usage: experiments/submit_attribute_temporality_ae_k8_job.sh [options]

By default, submits exactly two controlled framewise deterministic AE jobs:
  Stage-2 K=8:          2xA40, 12 CPUs, 64 GiB
  BALLS_INTERACTION K=6: 1xA30, 8 CPUs, 32 GiB

Options:
  --profile both|stage2_k8|balls_k6
  --seed N
  --num-epochs N             Default: 150
  --resume auto|never|required
  --config-root PATH
  --output-root PATH
  --mail-user ADDRESS        Empty string disables email options
  --dry-run
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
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

case "${PROFILE_SELECTION}" in
  both|stage2_k8|balls_k6) ;;
  *)
    echo "--profile must be both, stage2_k8, or balls_k6" >&2
    exit 2
    ;;
esac
case "${RESUME_MODE}" in
  auto|never|required) ;;
  *) echo "--resume must be auto, never, or required" >&2; exit 2 ;;
esac
if [[ ! "${SEED}" =~ ^[0-9]+$ || ! "${NUM_EPOCHS}" =~ ^[0-9]+$ || "${NUM_EPOCHS}" -lt 1 ]]; then
  echo "--seed must be non-negative and --num-epochs must be positive" >&2
  exit 2
fi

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
    --time=3-00:00:00
    --output="${REPO}/slurm/${log_name}_%j.out"
  )
  if [[ -n "${MAIL_USER}" ]]; then
    command+=(--mail-type=END,FAIL --mail-user="${MAIL_USER}")
  fi
  command+=(
    "${REPO}/scripts/slurm_train_attribute_temporality_ae_k8.sh"
    --profile "${profile}"
    --attribute-mode framewise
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
  echo "[submitted] ${profile} time=3-00:00:00 job_id=${job_id}"
}

if [[ "${PROFILE_SELECTION}" == "both" || "${PROFILE_SELECTION}" == "stage2_k8" ]]; then
  submit_profile \
    stage2_k8 a40 2 12 64G ddlp_ae_s2k8 ae_stage2_k8_framewise
fi
if [[ "${PROFILE_SELECTION}" == "both" || "${PROFILE_SELECTION}" == "balls_k6" ]]; then
  submit_profile \
    balls_k6 a30 1 8 32G ddlp_ae_ballsk6 ae_balls_k6_framewise
fi
