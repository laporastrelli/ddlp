#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
GENERATOR="${AB_MATRIX_GENERATOR:-${REPO}/experiments/generate_ab_warmstart_2x4_configs.py}"
VALIDATOR="${AB_MATRIX_VALIDATOR:-${REPO}/experiments/validate_ab_warmstart_2x4.py}"
PREPARER="${AB_RUNTIME_PREPARER:-${REPO}/experiments/prepare_ab_warmstart_runtime_config.py}"
RESUME_INSPECTOR="${AB_RESUME_INSPECTOR:-${REPO}/experiments/inspect_ab_warmstart_resume_checkpoint.py}"
PROVENANCE="${AB_SOURCE_PROVENANCE:-${REPO}/experiments/source_provenance.py}"
SBATCH_BIN="${SBATCH_BIN:-sbatch}"
MANIFEST="${REPO}/experiments/ab_warmstart_2x4_manifest.json"
CONFIG_ROOT=""
OUTPUT_ROOT=""
RUNTIME_ROOT="${REPO}/outputs/runtime_configs/matrix_ab_ae_warmstart_2x4"
DATASET_FILTER="all"
K_FILTER="all"
CELL_FILTER="all"
MODE="fresh"
VALIDATION="full"
SEED=0
DRY_RUN=0
MAIL_USER="${SLURM_MAIL_USER:-lr4617}"

unset SBATCH_GET_USER_ENV
unset SBATCH_EXPORT
unset SBATCH_EXPORT_ENV
unset SLURM_GET_USER_ENV
unset SLURM_EXPORT_ENV

usage() {
  cat <<'EOF'
Usage: experiments/submit_ab_warmstart_2x4_jobs.sh [options]

Defaults to validating and submitting all eight fresh 2x4 matrix jobs.

Options:
  --dataset all|balls|stage2
  --k all|3|5|6|8
  --cell all|A_warmstart|B_warmstart
  --mode fresh|resume
  --validation full|quick       Full is required before real submission
  --seed N
  --manifest PATH
  --config-root PATH
  --output-root PATH
  --runtime-root PATH
  --mail-user ADDRESS           Empty disables email
  --dry-run
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --dataset) DATASET_FILTER="$2"; shift 2 ;;
    --k) K_FILTER="$2"; shift 2 ;;
    --cell) CELL_FILTER="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --validation) VALIDATION="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --config-root) CONFIG_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --runtime-root) RUNTIME_ROOT="$2"; shift 2 ;;
    --mail-user) MAIL_USER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${DATASET_FILTER}" in all|balls|stage2) ;; *) echo "invalid --dataset" >&2; exit 2 ;; esac
case "${K_FILTER}" in all|3|5|6|8) ;; *) echo "invalid --k" >&2; exit 2 ;; esac
case "${CELL_FILTER}" in all|A_warmstart|B_warmstart) ;; *) echo "invalid --cell" >&2; exit 2 ;; esac
case "${MODE}" in fresh|resume) ;; *) echo "invalid --mode" >&2; exit 2 ;; esac
case "${VALIDATION}" in full|quick) ;; *) echo "invalid --validation" >&2; exit 2 ;; esac
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "--seed must be non-negative" >&2
  exit 2
fi
if ((DRY_RUN == 0)) && [[ "${VALIDATION}" != "full" ]]; then
  echo "real submission requires --validation full" >&2
  exit 2
fi

cd "${REPO}"
CONFIG_ROOT="${CONFIG_ROOT:-$(jq -r '.config_root' "${MANIFEST}")}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$(jq -r '.output_root' "${MANIFEST}")}"
mkdir -p "${REPO}/slurm" "${CONFIG_ROOT}" "${RUNTIME_ROOT}"

REGISTRY="$("${PYTHON_BIN}" "${GENERATOR}"   --manifest "${MANIFEST}"   --config-root "${CONFIG_ROOT}"   --output-root "${OUTPUT_ROOT}"   --seed "${SEED}"   --skip-checkpoint-hashes)"

VALIDATE_ARGS=(
  --manifest "${MANIFEST}"
  --registry "${REGISTRY}"
  --report "${CONFIG_ROOT}/validation_report.json"
)
if [[ "${VALIDATION}" == "quick" ]]; then
  VALIDATE_ARGS+=(--skip-checkpoint-hashes --skip-checkpoint-tensors)
fi
"${PYTHON_BIN}" "${VALIDATOR}" "${VALIDATE_ARGS[@]}" >/dev/null
echo "[validation] ${VALIDATION} passed"

mapfile -t SOURCE_STATE < <(
  "${PYTHON_BIN}" "${PROVENANCE}"     --repo-dir "${REPO}" --format lines
)
SOURCE_REVISION="${SOURCE_STATE[0]}"
SOURCE_DIFF_SHA256="${SOURCE_STATE[1]}"
echo "[source] revision=${SOURCE_REVISION}"
echo "[source] diff_sha256=${SOURCE_DIFF_SHA256}"

selected=0
while IFS=$'\t' read -r column dataset k cell config output_dir processes; do
  [[ "${DATASET_FILTER}" == "all" || "${dataset}" == "${DATASET_FILTER}" ]] || continue
  [[ "${K_FILTER}" == "all" || "${k}" == "${K_FILTER}" ]] || continue
  [[ "${CELL_FILTER}" == "all" || "${cell}" == "${CELL_FILTER}" ]] || continue

  if [[ "${dataset}" == "stage2" ]]; then
    partition="a40"
    short_dataset="s2"
  else
    partition="a30"
    short_dataset="balls"
  fi
  if [[ "${processes}" -eq 2 ]]; then
    cpus=12
  elif [[ "${processes}" -eq 1 ]]; then
    cpus=8
  else
    echo "unsupported Accelerate process count: ${processes}" >&2
    exit 2
  fi
  if [[ "${MODE}" == "resume" ]]; then
    "${PYTHON_BIN}" "${RESUME_INSPECTOR}" --config "${config}"
  fi
  runtime_config="$("${PYTHON_BIN}" "${PREPARER}"     --canonical-config "${config}"     --mode "${MODE}"     --runtime-root "${RUNTIME_ROOT}"     --source-revision "${SOURCE_REVISION}"     --source-diff-sha256 "${SOURCE_DIFF_SHA256}")"
  echo "[runtime-config] ${runtime_config}"

  cell_short="${cell%%_*}"
  command=(
    "${SBATCH_BIN}"
    --parsable
    --partition="${partition}"
    --job-name="ab_${short_dataset}_k${k}_${cell_short}"
    --gres="gpu:${processes}"
    --cpus-per-task="${cpus}"
    --mem=64G
    --time=3-00:00:00
    --output="${REPO}/slurm/ab_${column}_${cell}_${MODE}_%j.out"
  )
  if [[ -n "${MAIL_USER}" ]]; then
    command+=(--mail-type=END,FAIL --mail-user="${MAIL_USER}")
  fi
  command+=(
    "${REPO}/scripts/slurm_train_ab_warmstart_2x4.sh"
    --config "${config}"
    --mode "${MODE}"
    --repo "${REPO}"
    --expected-partition "${partition}"
    --runtime-root "${RUNTIME_ROOT}"
    --source-revision "${SOURCE_REVISION}"
    --source-diff-sha256 "${SOURCE_DIFF_SHA256}"
  )

  if ((DRY_RUN)); then
    printf '[dry-run]'
    printf ' %q' "${command[@]}"
    printf '\n'
  else
    job_id="$("${command[@]}")"
    echo "[submitted] ${column} ${cell} mode=${MODE} job_id=${job_id}"
  fi
  selected=$((selected + 1))
done < <(
  jq -r '.runs[] | [.column, .dataset, (.k|tostring), .cell, .config, .output_dir, (.accelerate_num_processes|tostring)] | @tsv' "${REGISTRY}"
)

if ((selected == 0)); then
  echo "filters selected no matrix runs" >&2
  exit 2
fi
echo "[selection] ${selected} run(s)"
