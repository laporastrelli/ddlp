#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REGISTRY="${REPOSITORY}/configs/experiments/matrix_a_g_deterministic_v2/run_registry.json"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"

DATASET="balls"
JOBS=1
NUM_EPOCHS=""
DATASET_KWARGS=""
DRY_RUN=0
ALLOW_GPU_SHARING=0
VARIANTS=()
SEEDS=()
GPUS=()

usage() {
  cat <<'EOF'
Usage:
  experiments/run_deterministic_ae_matrix_v2.sh [options]

Options:
  --variants NAME ...   Variants to run; defaults to all registry variants.
  --seeds 0 1 ...       Seeds to run; defaults to all registry seeds.
  --num-epochs N        Override Stage-1 num_epochs.
  --dataset-kwargs JSON Merge JSON into each selected config's dataset_kwargs.
  --jobs N              Concurrent jobs (default: 1).
  --gpus ID ID ...      Physical GPUs assigned round-robin.
  --allow-gpu-sharing   Permit more than one concurrent job per supplied GPU.
  --dry-run             Print selected jobs without executing them.
  -h, --help            Show this help.
EOF
}

while (($#)); do
  case "$1" in
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    --num-epochs)
      NUM_EPOCHS="$2"
      shift 2
      ;;
    --dataset-kwargs)
      DATASET_KWARGS="$2"
      shift 2
      ;;
    --variants)
      shift
      while (($#)) && [[ "$1" != --* ]]; do
        VARIANTS+=("$1")
        shift
      done
      ;;
    --seeds)
      shift
      while (($#)) && [[ "$1" != --* ]]; do
        SEEDS+=("$1")
        shift
      done
      ;;
    --gpus)
      shift
      while (($#)) && [[ "$1" != --* ]]; do
        GPUS+=("$1")
        shift
      done
      ;;
    --allow-gpu-sharing)
      ALLOW_GPU_SHARING=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

COMMAND=(
  "${PYTHON_BIN}"
  "${REPOSITORY}/experiments/run_deterministic_ae_matrix.py"
  --registry "${REGISTRY}"
  --dataset "${DATASET}"
  --jobs "${JOBS}"
)

if [[ -n "${NUM_EPOCHS}" ]]; then
  COMMAND+=(--num-epochs "${NUM_EPOCHS}")
fi
if [[ -n "${DATASET_KWARGS}" ]]; then
  COMMAND+=(--dataset-kwargs "${DATASET_KWARGS}")
fi
if ((${#VARIANTS[@]})); then
  COMMAND+=(--variants "${VARIANTS[@]}")
fi
if ((${#SEEDS[@]})); then
  COMMAND+=(--seeds "${SEEDS[@]}")
fi
if ((${#GPUS[@]})); then
  COMMAND+=(--gpus "${GPUS[@]}")
fi
if ((ALLOW_GPU_SHARING)); then
  COMMAND+=(--allow-gpu-sharing)
fi
if ((DRY_RUN)); then
  COMMAND+=(--dry-run)
fi

cd "${REPOSITORY}"
exec "${COMMAND[@]}"
