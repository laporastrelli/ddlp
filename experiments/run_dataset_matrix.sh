#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REGISTRY="${REGISTRY:-${REPOSITORY}/configs/experiments/matrix_a_g/run_registry.json}"
PYTHON_BIN="${PYTHON_BIN:-/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python}"

DATASET=""
STAGE="all"
JOBS=1
NUM_EPOCHS=""
DRY_RUN=0
ALLOW_GPU_SHARING=0
CELLS=()
SEEDS=()
GPUS=()

usage() {
  cat <<'EOF'
Usage:
  experiments/run_dataset_matrix.sh --dataset DATASET_LABEL [options]

Options:
  --registry PATH       Matrix run registry; defaults to matrix_a_g.
  --cells A B ...       Cells to run; defaults to all A-G.
  --seeds 0 1 ...       Seeds to run; defaults to all registry seeds.
  --stage NAME          stage1, stage2, evaluation, or all (default: all).
  --num-epochs N        Override the number of Stage-1 epochs.
  --jobs N              Concurrent cell-seed pipelines (default: 1).
  --gpus ID ID ...      Physical GPUs assigned round-robin.
  --allow-gpu-sharing   Permit more than one concurrent job per supplied GPU.
  --dry-run             Print selected pipelines without executing them.
  -h, --help            Show this help.

Examples:
  experiments/run_dataset_matrix.sh --dataset twobody --seeds 0 --jobs 1
  experiments/run_dataset_matrix.sh --dataset balls --cells B D F G \
    --seeds 0 1 2 --jobs 2 --gpus 0 1
  experiments/run_dataset_matrix.sh --dataset balls --cells A B \
    --seeds 0 --jobs 2 --gpus 0 --allow-gpu-sharing
  experiments/run_dataset_matrix.sh \
    --registry configs/experiments/my_matrix/run_registry.json \
    --dataset my_dataset --cells A B --seeds 0
EOF
}

while (($#)); do
  case "$1" in
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --registry)
      REGISTRY="$2"
      shift 2
      ;;
    --stage)
      STAGE="$2"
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
    --cells)
      shift
      while (($#)) && [[ "$1" != --* ]]; do
        CELLS+=("$1")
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

if [[ -z "${DATASET}" ]]; then
  echo "--dataset is required" >&2
  exit 2
fi

COMMAND=(
  "${PYTHON_BIN}"
  "${REPOSITORY}/experiments/run_matrix.py"
  --registry "${REGISTRY}"
  --dataset "${DATASET}"
  --stage "${STAGE}"
  --jobs "${JOBS}"
)

if [[ -n "${NUM_EPOCHS}" ]]; then
  COMMAND+=(--num-epochs "${NUM_EPOCHS}")
fi
if ((${#CELLS[@]})); then
  COMMAND+=(--cells "${CELLS[@]}")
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
