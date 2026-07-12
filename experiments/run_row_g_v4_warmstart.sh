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

usage() {
  cat <<'EOF'
Usage:
  experiments/run_row_g_v4_warmstart.sh [options]

Generates and trains the row-G full-VAE warm start from the deterministic
v4 AE checkpoint:
  matrix_a_g_deterministic_v4/.../freeze_heatmap_warmup20/seed_0

Options:
  --seed N                    Seed/config to generate. Default: 0
  --checkpoint-alias NAME     best, best_lpips, or last. Default: best
  --device cuda:ID            Sets DDLP_DEVICE for train_ddlp.py.
  --num-epochs N              Override num_epochs.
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
    --generate-only) GENERATE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${REPOSITORY}"
CONFIG="$("${PYTHON_BIN}" experiments/generate_row_g_v4_warmstart_config.py \
  --seed "${SEED}" \
  --checkpoint-alias "${CHECKPOINT_ALIAS}")"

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
