#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
VALIDATOR="${ATTRIBUTE_AE_VALIDATOR:-${REPO}/experiments/validate_k5_attribute_temporality_pipeline.py}"
SUBMITTER="${ATTRIBUTE_AE_SUBMITTER:-${REPO}/experiments/submit_attribute_temporality_ae_jobs.sh}"
CONFIG_ROOT="${REPO}/outputs/runtime_configs/deterministic_ae_attribute_temporality"
OUTPUT_ROOT="${REPO}/outputs/deterministic_ae_attribute_temporality"
MAIL_USER="${SLURM_MAIL_USER:-lr4617}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: experiments/resume_interrupted_attribute_temporality_ae_jobs.sh [options]

Resumes both interrupted framewise AE runs from their required complete-state
stage1_native_last.pth checkpoints:
  Stage-2 K=5 framewise AE: 2xA40
  Balls K=3 framewise AE:   1xA30

Options:
  --config-root PATH
  --output-root PATH
  --mail-user ADDRESS        Empty string disables email options
  --dry-run
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --config-root) CONFIG_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --mail-user) MAIL_USER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

validate_resume_run() {
  local profile="$1"
  local run_dir="$2"
  local checkpoint="${run_dir}/saves/stage1_native_last.pth"
  local hparams="${run_dir}/hparams.json"

  if [[ ! -s "${checkpoint}" ]]; then
    echo "required resume checkpoint is missing or empty: ${checkpoint}" >&2
    exit 2
  fi
  if [[ ! -s "${hparams}" ]]; then
    echo "original run configuration is missing or empty: ${hparams}" >&2
    exit 2
  fi
  "${PYTHON_BIN}" "${VALIDATOR}" \
    --config "${hparams}" \
    --profile "${profile}" \
    --attribute-mode framewise
  echo "[resume-input] profile=${profile} checkpoint=${checkpoint}"
}

BALLS_RUN="${OUTPUT_ROOT}/balls/ae_k3_framewise_attributes_controlled/seed_0"
STAGE2_RUN="${OUTPUT_ROOT}/stage2_balls_size1p5_vel1p5_dyn3/ae_k5_framewise_attributes_controlled/seed_0"

validate_resume_run balls_k3 "${BALLS_RUN}"
validate_resume_run stage2_k5 "${STAGE2_RUN}"

COMMAND=(
  "${SUBMITTER}"
  --profile both
  --seed 0
  --num-epochs 150
  --resume required
  --config-root "${CONFIG_ROOT}"
  --output-root "${OUTPUT_ROOT}"
  --mail-user "${MAIL_USER}"
)
if ((DRY_RUN)); then
  COMMAND+=(--dry-run)
fi

exec "${COMMAND[@]}"
