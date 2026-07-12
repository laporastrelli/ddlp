#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"

SOURCE_ROOT="/data2/users/lr4617/long_video_physics_v2v/data/datasets_64/stage2"
DATA_ROOT="${REPOSITORY}/data/stage2_balls_hdf5"
SEED=0
DEVICE=""
NUM_EPOCHS=""
CONVERT=0
MAX_EPISODES=""
DRY_RUN=0
GENERATE_ONLY=0

usage() {
  cat <<'EOF'
Usage:
  experiments/run_stage2_deterministic_ae.sh [options]

Generates and trains the deterministic K=4 stage-2 AE from scratch using the
v4 proposal-local-scale + tracking-ramp + heatmap-freeze recipe.

Options:
  --source-root PATH      Raw stage-2 dataset root. Default:
                          /data2/users/lr4617/long_video_physics_v2v/data/datasets_64/stage2
  --data-root PATH        Converted Balls-style HDF5 root. Default:
                          data/stage2_balls_hdf5 inside this repo.
  --convert               Run the MP4/NPZ -> HDF5 conversion before training.
  --max-episodes N        Optional conversion smoke-test limit per split.
  --seed N                Default: 0
  --device cuda:ID        Sets DDLP_DEVICE for train_ddlp.py.
  --num-epochs N          Override num_epochs.
  --generate-only         Only regenerate the config/registry.
  --dry-run               Print commands only.
  -h, --help              Show this help.
EOF
}

while (($#)); do
  case "$1" in
    --source-root) SOURCE_ROOT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --convert) CONVERT=1; shift ;;
    --max-episodes) MAX_EPISODES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --num-epochs) NUM_EPOCHS="$2"; shift 2 ;;
    --generate-only) GENERATE_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

cd "${REPOSITORY}"

if ((CONVERT)); then
  CONVERT_CMD=(
    "${PYTHON_BIN}" tools/convert_stage2_to_balls_hdf5.py
    --source-root "${SOURCE_ROOT}"
    --output-root "${DATA_ROOT}"
    --splits train val
  )
  if [[ -n "${MAX_EPISODES}" ]]; then
    CONVERT_CMD+=(--max-episodes "${MAX_EPISODES}")
  fi
  echo "[convert] ${CONVERT_CMD[*]}"
  if ((!DRY_RUN)); then
    "${CONVERT_CMD[@]}"
  fi
fi

if [[ ! -f "${DATA_ROOT}/train.hdf5" || ! -f "${DATA_ROOT}/val.hdf5" ]]; then
  cat >&2 <<EOF
Converted HDF5 files not found under:
  ${DATA_ROOT}

Run once with --convert first, for example:
  experiments/run_stage2_deterministic_ae.sh --convert --generate-only
EOF
  if ((!GENERATE_ONLY && !DRY_RUN)); then
    exit 1
  fi
fi

CONFIG="$("${PYTHON_BIN}" experiments/generate_stage2_deterministic_ae_config.py \
  --seed "${SEED}" \
  --data-root "${DATA_ROOT}")"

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
