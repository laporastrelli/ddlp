#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/data2/users/lr4617/ddlp_minimal_equivariant"
PYTHON="/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python"
ROOT="outputs/matrix_a_g/balls/G_v4_warmstart_first_step_residual_scaling"
INPUT_DIR="outputs/matrix_a_g/balls/perturbation_amplification_g_v4_warmstart_posterior_residual/inputs"
SCALES="0,0.03125,0.0625,0.125,0.25,0.5,0.75,1"
DEVICE="cuda:0"
MAX_EPISODES=""
QUALITATIVE_EPISODES="0,1,2"
BOOTSTRAP_SAMPLES="300"
EXCLUDE_EPISODES="194,195"
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --output-root)
      ROOT="$2"
      shift 2
      ;;
    --inputs-dir)
      INPUT_DIR="$2"
      shift 2
      ;;
    --max-episodes)
      MAX_EPISODES="$2"
      shift 2
      ;;
    --qualitative-episodes)
      QUALITATIVE_EPISODES="$2"
      shift 2
      ;;
    --bootstrap-samples)
      BOOTSTRAP_SAMPLES="$2"
      shift 2
      ;;
    --exclude-episode-ids)
      EXCLUDE_EPISODES="$2"
      shift 2
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

cd "$REPO_DIR"
mkdir -p \
  "$ROOT/simulator" \
  "$ROOT/direct_g_intervention" \
  "$ROOT/direct_g_every_step_intervention" \
  "$ROOT/comparison"

COMMON_EPISODE_ARGS=()
if [[ -n "$MAX_EPISODES" ]]; then
  COMMON_EPISODE_ARGS+=(--max-episodes "$MAX_EPISODES")
fi
OVERWRITE_ARGS=()
if [[ "$OVERWRITE" == "1" ]]; then
  OVERWRITE_ARGS+=(--overwrite)
fi
QUALITATIVE_ARGS=()
if [[ -n "$QUALITATIVE_EPISODES" ]]; then
  QUALITATIVE_ARGS+=(--qualitative-episodes "$QUALITATIVE_EPISODES")
fi

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/run_balls_perturbation_amplification.py \
  --inputs-dir "$INPUT_DIR" \
  --output-dir "$ROOT/simulator" \
  --cells G_v4_warmstart \
  --anchors 10 \
  --comparison-steps 90 \
  --modes oracle_replay position_only momentum_only position_velocity norm_matched_random \
  --residual-scales "$SCALES" \
  --perturbation-source posterior_residual \
  --fd-endpoint-tolerance 1e-6 \
  "${COMMON_EPISODE_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}" &
SIMULATOR_PID=$!

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/eval_g_scaled_first_step_intervention.py \
  --repo-dir "$REPO_DIR" \
  --run-root outputs/matrix_a_g/balls \
  --cell G_v4_warmstart \
  --stage stage1 \
  --checkpoint best_lpips \
  --split valid \
  --horizon 100 \
  --cond-steps 10 \
  --batch-size 1 \
  --device "$DEVICE" \
  --residual-input "$INPUT_DIR/G_v4_warmstart_residuals.npz" \
  --residual-scales "$SCALES" \
  --intervention-schedule first_step \
  --exclude-episode-ids "$EXCLUDE_EPISODES" \
  --output-dir "$ROOT/direct_g_intervention" \
  "${COMMON_EPISODE_ARGS[@]}" \
  "${QUALITATIVE_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}" &
DIRECT_PID=$!

status=0
wait "$SIMULATOR_PID" || status=$?
wait "$DIRECT_PID" || status=$?
if [[ "$status" != "0" ]]; then
  echo "A residual-scaling worker failed with status $status" >&2
  exit "$status"
fi

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/eval_g_scaled_first_step_intervention.py \
  --repo-dir "$REPO_DIR" \
  --run-root outputs/matrix_a_g/balls \
  --cell G_v4_warmstart \
  --stage stage1 \
  --checkpoint best_lpips \
  --split valid \
  --horizon 100 \
  --cond-steps 10 \
  --batch-size 1 \
  --device "$DEVICE" \
  --residual-input "$INPUT_DIR/G_v4_warmstart_residuals.npz" \
  --residual-scales "$SCALES" \
  --intervention-schedule every_step \
  --exclude-episode-ids "$EXCLUDE_EPISODES" \
  --output-dir "$ROOT/direct_g_every_step_intervention" \
  "${COMMON_EPISODE_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}"

PYTHONNOUSERSITE=1 MPLCONFIGDIR="/tmp/matplotlib-${USER:-ddlp}" \
  "$PYTHON" eval/summarize_g_first_step_residual_scaling.py \
  --simulator-dir "$ROOT/simulator" \
  --direct-dir "$ROOT/direct_g_intervention" \
  --direct-every-step-dir "$ROOT/direct_g_every_step_intervention" \
  --residual-input "$INPUT_DIR/G_v4_warmstart_residuals.npz" \
  --output-dir "$ROOT/comparison" \
  --cell G_v4_warmstart \
  --source posterior_residual \
  --mode position_velocity \
  --anchor 10 \
  --exclude-episode-ids "$EXCLUDE_EPISODES" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

echo "Wrote scaled residual experiment to $ROOT"
