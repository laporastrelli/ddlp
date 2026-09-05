# Randomized B multiple-shooting v2 experiment

This directory contains the corrected B experiment described by the
full-state/position-only × abrupt/gentle factorial plan.

The v2 reconstruction is

```text
(sum(static reconstruction) + sum(d_t * dynamic reconstruction)) / 11
```

Position anchor KL is divided by the active discounted anchor count. In the
position-only row, attribute KL is evaluated on every dynamic frame and
divided by the full dynamic discount sum. The objective also includes static
KL once, proposal loss once, and the native position-bound term with weight
0.01; it is not added to a second teacher-forced objective.

On a position-only prior frame, the predictive position mean initializes the
two-stage tracker, content is cropped at the tracker-refined posterior
position, and detached posterior attributes are rendered at the sampled prior
position. A re-entry anchor is also initialized by the current predictive
mean; ordinary consecutive anchors use the previous posterior tracking state.

The original matched-trunk commands below retain the single-GPU trainer for
reproducibility. The Accelerate trainer now supports the complete interleaved
objective through a DDP-wrapped outer training module; the separate
`randomized_ms_b_v2_independent_2x2` experiment uses that path on Bluejay.

## 1. Train the common trunks through epoch 14

```bash
python experiments/run_matrix.py \
  --registry configs/experiments/randomized_ms_b_v2_factorial/trunk_registry.json \
  --stage stage1 \
  --trainer single \
  --jobs 3 \
  --gpus 0 1 2
```

The resulting `stage1_native_last.pth` checkpoints include model, optimizer,
scheduler, iteration, optimizer-step, and Python/NumPy/Torch RNG state.

## 2. Run the continuations

```bash
python experiments/run_matrix.py \
  --registry configs/experiments/randomized_ms_b_v2_factorial/run_registry.json \
  --stage stage1 \
  --trainer single \
  --jobs 4 \
  --gpus 0 1 2 3
```

Do not pass `--stage1-from-scratch`: every continuation must fully resume its
matching epoch-14 trunk.

Seed 0 contains B-TF and all four factorial cells. Seeds 1 and 2 contain B-TF,
B-Full-Gentle, and B-Pos-Gentle. The historical Full-Abrupt-v1 run remains at
`outputs/randomized_ms_balls_a_b_g_abs/balls/B/seed_0/stage1` and is not changed.

Regenerate or validate the artifacts with:

```bash
python experiments/generate_randomized_ms_b_v2_factorial.py
python experiments/generate_randomized_ms_b_v2_factorial.py --check
```

## 3. Evaluate deterministic 10-to-100 rollouts

For the seed-0 control and factorial cells:

```bash
python eval/eval_ab_prior_rollout.py \
  --repo-dir . \
  --run-root outputs/randomized_ms_b_v2_factorial/balls \
  --cells B-TF B-Full-Abrupt-v2 B-Pos-Abrupt B-Full-Gentle B-Pos-Gentle \
  --seed 0 \
  --stage stage1 \
  --checkpoint best_lpips \
  --split valid \
  --horizon 100 \
  --cond-steps 10 \
  --save-supervised-episode-metrics \
  --output-dir outputs/randomized_ms_b_v2_factorial/evaluation/seed_0
```

This evaluator writes per-timestep frame metrics (MSE, PSNR, SSIM, LPIPS),
set-matched position metrics, and per-episode traces suitable for isolating
collision-containing subsequences. Repeat with `--seed 1` and `--seed 2` for
the three replicated cells.
