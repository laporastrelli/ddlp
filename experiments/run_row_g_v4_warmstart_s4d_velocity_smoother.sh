#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"

SEED=0
CHECKPOINT_ALIAS="best"
DEVICE=""
NUM_EPOCHS=""
DRY_RUN=0
GENERATE_ONLY=0

VARIANT_NAME="G_v4_warmstart_s4d_velocity_smoother"
VELOCITY_SMOOTHER_MODE="residual"
VELOCITY_SMOOTHER_D_MODEL=64
VELOCITY_SMOOTHER_D_STATE=64
VELOCITY_SMOOTHER_N_LAYERS=1
VELOCITY_SMOOTHER_DROPOUT=0.0
VELOCITY_SMOOTHER_RESIDUAL_INIT=0.0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_row_g_v4_warmstart_s4d_velocity_smoother.sh [options]

Generates and trains a row-G full-VAE warm start from the deterministic v4 AE
checkpoint, changing only the position-prior velocity estimator to use the
local S4D velocity smoother.

Substantive model change relative to G_v4_warmstart:
  velocity_smoother_type=s4d
  velocity_smoother_mode=residual
  velocity_smoother_d_model=64
  velocity_smoother_d_state=64
  velocity_smoother_n_layers=1
  velocity_smoother_dropout=0.0
  velocity_smoother_residual_init=0.0

Options:
  --seed N                    Seed/config to generate. Default: 0
  --checkpoint-alias NAME     best, best_lpips, or last. Default: best
  --device cuda:ID            Sets DDLP_DEVICE for train_ddlp.py.
  --num-epochs N              Override num_epochs.
  --mode residual|direct      S4D smoother mode. Default: residual
  --generate-only             Only regenerate the config/registry.
  --dry-run                   Print the train command only.
  -h, --help                  Show this help.
EOF
}

while (($#)); do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --checkpoint-alias) CHECKPOINT_ALIAS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --mode) VELOCITY_SMOOTHER_MODE="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${VELOCITY_SMOOTHER_MODE}" != "residual" && "${VELOCITY_SMOOTHER_MODE}" != "direct" ]]; then
  echo "ERROR: --mode must be either 'residual' or 'direct'." >&2
  exit 2
fi

if [[ "${VELOCITY_SMOOTHER_MODE}" == "direct" ]]; then
  VARIANT_NAME="G_v4_warmstart_s4d_direct_velocity_smoother"
fi

cd "${REPOSITORY}"
CONFIG="$("${PYTHON_BIN}" experiments/generate_row_g_v4_warmstart_config.py \
  --seed "${SEED}" \
  --checkpoint-alias "${CHECKPOINT_ALIAS}" \
  --variant-name "${VARIANT_NAME}" \
  --velocity-smoother-type s4d \
  --velocity-smoother-mode "${VELOCITY_SMOOTHER_MODE}" \
  --velocity-smoother-d-model "${VELOCITY_SMOOTHER_D_MODEL}" \
  --velocity-smoother-d-state "${VELOCITY_SMOOTHER_D_STATE}" \
  --velocity-smoother-n-layers "${VELOCITY_SMOOTHER_N_LAYERS}" \
  --velocity-smoother-dropout "${VELOCITY_SMOOTHER_DROPOUT}" \
  --velocity-smoother-residual-init "${VELOCITY_SMOOTHER_RESIDUAL_INIT}")"

echo "[config] ${CONFIG}"
if ((GENERATE_ONLY)); then
  exit 0
fi

COMMAND=("${PYTHON_BIN}" train_ddlp.py -d "${CONFIG}")
if [[ -n "${NUM_EPOCHS}" ]]; then
  COMMAND+=(--num-epochs "${NUM_EPOCHS}")
fi

echo "[command] ${COMMAND[*]}"
if ((DRY_RUN)); then
  exit 0
fi

if [[ -n "${DEVICE}" ]]; then
  export DDLP_DEVICE="${DEVICE}"
fi
exec "${COMMAND[@]}"
