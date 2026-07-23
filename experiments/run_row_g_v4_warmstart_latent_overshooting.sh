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
VARIANT_NAME="G_v4_warmstart_latent_overshooting_strided_s3"

usage() {
  cat <<'EOF'
Usage:
  experiments/run_row_g_v4_warmstart_latent_overshooting.sh [options]

Generates and trains the row-G full-VAE warm start from the deterministic
v4 AE checkpoint, with Route-A position latent overshooting enabled.

Defaults:
  variant:                    G_v4_warmstart_latent_overshooting_strided_s3
  train_window_mode/stride:    strided / 3
  overshooting horizons:       2,4,8
  overshooting start/ramp:     10 / 5 epochs
  overshooting beta:           0.1
  position_prior_lag:          10
  timestep_horizon_extended:   18

Options:
  --seed N                    Seed/config to generate. Default: 0
  --checkpoint-alias NAME     best, best_lpips, or last. Default: best
  --device cuda:ID            Sets DDLP_DEVICE for train_ddlp.py.
  --num-epochs N              Override num_epochs.
  --variant-name NAME         Override output/config variant name.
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
    --variant-name) VARIANT_NAME="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${REPOSITORY}"
CONFIG="$("${PYTHON_BIN}" experiments/generate_row_g_v4_warmstart_config.py \
  --variant-name "${VARIANT_NAME}" \
  --seed "${SEED}" \
  --checkpoint-alias "${CHECKPOINT_ALIAS}" \
  --train-window-mode strided \
  --train-window-stride 3 \
  --latent-overshooting-enabled \
  --latent-overshooting-horizons 2,4,8 \
  --latent-overshooting-beta 0.1 \
  --latent-overshooting-start-epoch 10 \
  --latent-overshooting-ramp-epochs 5 \
  --latent-overshooting-detach-posterior-anchor \
  --latent-overshooting-detach-posterior-target \
  --latent-overshooting-fields position \
  --timestep-horizon-extended 18 \
  --position-prior-lag 10)"

echo "[config] ${CONFIG}"
if ((GENERATE_ONLY)); then
  exit 0
fi

OUTPUT_DIR="$("${PYTHON_BIN}" - "${CONFIG}" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["output_dir"])
PY
)"
mkdir -p "${OUTPUT_DIR}"

COMMAND=("${PYTHON_BIN}" train_ddlp.py -d "${CONFIG}")
if [[ -n "${NUM_EPOCHS}" ]]; then
  COMMAND+=(--num-epochs "${NUM_EPOCHS}")
fi

echo "[output] ${OUTPUT_DIR}"
echo "[command] ${COMMAND[*]}"
if ((DRY_RUN)); then
  exit 0
fi

if [[ -n "${DEVICE}" ]]; then
  export DDLP_DEVICE="${DEVICE}"
fi

exec "${COMMAND[@]}"
