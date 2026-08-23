#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/accelerate}"
PROFILE=""
N_KP_ENC=""
PROFILE_LABEL=""
ATTRIBUTE_MODE="framewise"
TRAINER="accelerate"
SEED=0
NUM_EPOCHS=150
NUM_PROCESSES=1
GENERATE_ONLY=0
RESUME_MODE="auto"
DATA_ROOT=""
CONFIG_ROOT="${REPO_DIR}/outputs/runtime_configs/deterministic_ae_attribute_temporality"
OUTPUT_ROOT="${REPO_DIR}/outputs/deterministic_ae_attribute_temporality"
SOURCE_REVISION="${SOURCE_REVISION:-}"
SOURCE_DIFF_SHA256="${SOURCE_DIFF_SHA256:-}"

usage() {
  cat <<'EOF'
Usage: experiments/run_attribute_temporality_ae_pipeline.sh [options]

Required:
  --profile stage2_k5|balls_k3

Options:
  --attribute-mode fixed|framewise  Default: framewise
  --n-kp-enc N                     Controlled override of profile slot count
  --profile-label LABEL            Run/config label for an override
  --trainer accelerate|native       Default: accelerate
  --num-processes N                 Default: 1
  --seed N                          Default: 0
  --num-epochs N                    Default: 150
  --resume auto|never|required      Default: auto
  --data-root PATH                  Override the profile's repo-local dataset
  --config-root PATH                Runtime configs; defaults below outputs/
  --output-root PATH                Training outputs
  --source-revision REV
  --source-diff-sha256 SHA
  --generate-only                   Generate, preflight, and print config
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --n-kp-enc) N_KP_ENC="$2"; shift 2 ;;
    --profile-label) PROFILE_LABEL="$2"; shift 2 ;;
    --attribute-mode) ATTRIBUTE_MODE="$2"; shift 2 ;;
    --trainer) TRAINER="$2"; shift 2 ;;
    --num-processes) NUM_PROCESSES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --resume) RESUME_MODE="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --config-root) CONFIG_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --source-revision) SOURCE_REVISION="$2"; shift 2 ;;
    --source-diff-sha256) SOURCE_DIFF_SHA256="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${PROFILE}" in
  stage2_k5|balls_k3) ;;
  *) echo "--profile must be stage2_k5 or balls_k3" >&2; exit 2 ;;
esac
case "${ATTRIBUTE_MODE}" in
  fixed|framewise) ;;
  *) echo "--attribute-mode must be fixed or framewise" >&2; exit 2 ;;
esac
case "${TRAINER}" in
  accelerate|native) ;;
  *) echo "--trainer must be accelerate or native" >&2; exit 2 ;;
esac
case "${RESUME_MODE}" in
  auto|never|required) ;;
  *) echo "--resume must be auto, never, or required" >&2; exit 2 ;;
esac
if [[ "${NUM_PROCESSES}" -lt 1 || "${NUM_EPOCHS}" -lt 1 ]]; then
  echo "--num-processes and --num-epochs must be positive" >&2
  exit 2
fi
if [[ -n "${N_KP_ENC}" && ( ! "${N_KP_ENC}" =~ ^[0-9]+$ || "${N_KP_ENC}" -lt 1 ) ]]; then
  echo "--n-kp-enc must be positive" >&2
  exit 2
fi
if [[ -n "${N_KP_ENC}" && -z "${PROFILE_LABEL}" ]]; then
  echo "--profile-label is required with --n-kp-enc" >&2
  exit 2
fi
if [[ -z "${N_KP_ENC}" && -n "${PROFILE_LABEL}" ]]; then
  echo "--profile-label requires --n-kp-enc" >&2
  exit 2
fi
if [[ "${TRAINER}" == "native" && "${NUM_PROCESSES}" -ne 1 ]]; then
  echo "the native trainer supports exactly one process" >&2
  exit 2
fi

cd "${REPO_DIR}"
if [[ -z "${SOURCE_REVISION}" || -z "${SOURCE_DIFF_SHA256}" ]]; then
  mapfile -t SOURCE_STATE < <(
    "${PYTHON_BIN}" experiments/source_provenance.py \
      --repo-dir "${REPO_DIR}" --format lines
  )
  SOURCE_REVISION="${SOURCE_STATE[0]}"
  SOURCE_DIFF_SHA256="${SOURCE_STATE[1]}"
fi

GENERATE_ARGS=(
  --repo-dir "${REPO_DIR}"
  --profile "${PROFILE}"
  --attribute-mode "${ATTRIBUTE_MODE}"
  --config-root "${CONFIG_ROOT}"
  --output-root "${OUTPUT_ROOT}"
  --seed "${SEED}"
  --num-epochs "${NUM_EPOCHS}"
  --resume "${RESUME_MODE}"
  --source-revision "${SOURCE_REVISION}"
  --source-diff-sha256 "${SOURCE_DIFF_SHA256}"
)
VALIDATE_OVERRIDE_ARGS=()
if [[ -n "${N_KP_ENC}" ]]; then
  GENERATE_ARGS+=(
    --n-kp-enc "${N_KP_ENC}"
    --profile-label "${PROFILE_LABEL}"
  )
  VALIDATE_OVERRIDE_ARGS=(
    --n-kp-enc "${N_KP_ENC}"
    --profile-label "${PROFILE_LABEL}"
  )
fi
VALIDATE_DATA_ARGS=()
if [[ -n "${DATA_ROOT}" ]]; then
  GENERATE_ARGS+=(--data-root "${DATA_ROOT}")
  VALIDATE_DATA_ARGS=(--data-root "${DATA_ROOT}")
fi
CONFIG="$("${PYTHON_BIN}" \
  experiments/generate_attribute_temporality_ae_profile_config.py \
  "${GENERATE_ARGS[@]}")"

"${PYTHON_BIN}" experiments/validate_k5_attribute_temporality_pipeline.py \
  --config "${CONFIG}" \
  --profile "${PROFILE}" \
  --attribute-mode "${ATTRIBUTE_MODE}" \
  "${VALIDATE_OVERRIDE_ARGS[@]}" \
  "${VALIDATE_DATA_ARGS[@]}" >&2

RUN_DIR="$("${PYTHON_BIN}" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["output_dir"])' \
  "${CONFIG}")"
echo "[profile] ${PROFILE_LABEL:-${PROFILE}}" >&2
echo "[config] ${CONFIG}" >&2
echo "[output] ${RUN_DIR}" >&2
if ((GENERATE_ONLY)); then
  printf '%s\n' "${CONFIG}"
  exit 0
fi

mkdir -p "${RUN_DIR}"
if [[ "${TRAINER}" == "native" ]]; then
  exec "${PYTHON_BIN}" train_ddlp.py -d "${CONFIG}" \
    --num-epochs "${NUM_EPOCHS}"
fi

COMMAND=("${ACCELERATE_BIN}" launch)
if [[ "${NUM_PROCESSES}" -gt 1 ]]; then
  COMMAND+=(--multi_gpu)
fi
COMMAND+=(--num_processes "${NUM_PROCESSES}")
COMMAND+=("${REPO_DIR}/train_ddlp_accelerate.py" -d "${CONFIG}")
COMMAND+=(--num-epochs "${NUM_EPOCHS}")
echo "[command] ${COMMAND[*]}" >&2
exec "${COMMAND[@]}"
