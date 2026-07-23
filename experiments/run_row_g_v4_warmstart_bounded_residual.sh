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

VARIANT_NAME="G_v4_warmstart_bounded_residual"
USE_ETA=1
ETA_MODE="learned_global"
ETA_MIN_PX=0.0
ETA_MAX_PX=1.5
ETA_INIT_PX=0.2

usage() {
  cat <<'EOF'
Usage:
  experiments/run_row_g_v4_warmstart_bounded_residual.sh [options]

Generates and trains a row-G full-VAE warm start from the deterministic v4 AE
checkpoint, changing only the free-collision position transition from the
unbounded velocity-increment update to the norm-bounded gated residual update.

Substantive model change relative to G_v4_warmstart:
  collision_transition_mode=bounded_residual
  collision_bounded_residual_use_eta=true
  collision_bounded_residual_eta_mode=learned_global
  collision_bounded_residual_eta_min_px=0.0
  collision_bounded_residual_eta_max_px=1.5
  collision_bounded_residual_eta_init_px=0.2

Options:
  --seed N                    Seed/config to generate. Default: 0
  --checkpoint-alias NAME     best, best_lpips, or last. Default: best
  --device cuda:ID            Sets DDLP_DEVICE for train_ddlp.py.
  --num-epochs N              Override num_epochs.
  --no-eta                    Disable eta; residual correction is < 1 px.
  --eta-max-px X              Learned eta upper bound. Default: 1.5
  --eta-init-px X             Eta initialization. Default: 0.2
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
    --no-eta) USE_ETA=0; VARIANT_NAME="G_v4_warmstart_bounded_residual_no_eta"; shift ;;
    --eta-max-px) ETA_MAX_PX="$2"; shift 2 ;;
    --eta-init-px) ETA_INIT_PX="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${REPOSITORY}"
GENERATOR=("${PYTHON_BIN}" experiments/generate_row_g_v4_warmstart_config.py
  --seed "${SEED}"
  --checkpoint-alias "${CHECKPOINT_ALIAS}"
  --variant-name "${VARIANT_NAME}"
  --collision-transition-mode bounded_residual
  --collision-bounded-residual-eta-mode "${ETA_MODE}"
  --collision-bounded-residual-eta-min-px "${ETA_MIN_PX}"
  --collision-bounded-residual-eta-max-px "${ETA_MAX_PX}"
  --collision-bounded-residual-eta-init-px "${ETA_INIT_PX}")

if ((USE_ETA)); then
  GENERATOR+=(--collision-bounded-residual-use-eta)
else
  GENERATOR+=(--collision-bounded-residual-no-eta)
fi

CONFIG="$("${GENERATOR[@]}")"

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
