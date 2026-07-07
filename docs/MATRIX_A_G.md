# DDLP A–G experiment pipeline

Generate and validate the 42 resolved configurations:

```bash
cd /data2/users/lr4617/ddlp_minimal_equivariant
python experiments/generate_matrix_configs.py
python experiments/validate_matrix.py \
  --registry configs/experiments/matrix_a_g/run_registry.json
```

Preview one two-stage run:

```bash
python experiments/run_matrix.py \
  --registry configs/experiments/matrix_a_g/run_registry.json \
  --dataset twobody --cell B --seed 0 --stage all --dry-run
```

Run it by removing `--dry-run`. The stages are:

1. `train_ddlp.py`: native joint DDLP training.
2. `train_prior_rollout.py`: frozen-autoencoder, prior-only decoded rollout
   training.
3. `eval/eval_full_rollout_mse.py`: full validation rollout evaluation of
   both checkpoints.

Run all A–G cells for one dataset and one seed:

```bash
experiments/run_dataset_matrix.sh \
  --dataset twobody --seeds 0 --stage all
```

Run selected cells and seeds concurrently on two GPUs:

```bash
experiments/run_dataset_matrix.sh \
  --dataset balls \
  --cells B D F G \
  --seeds 0 1 2 \
  --jobs 2 \
  --gpus 0 1 \
  --stage all
```

Each cell-seed pipeline remains ordered as Stage 1 → Stage 2 → evaluation.
Parallel pipelines write their console output to
`outputs/matrix_a_g/<dataset>/<cell>/seed_<n>/matrix_runner.log`.
When `--gpus` is supplied, each worker sees only its assigned physical GPU and
addresses it internally as `cuda:0`; this safely overrides the device index in
the generated JSON configuration.

To run two jobs concurrently on one sufficiently large GPU:

```bash
experiments/run_dataset_matrix.sh \
  --dataset balls \
  --cells A B \
  --seeds 0 \
  --jobs 2 \
  --gpus 0 \
  --allow-gpu-sharing \
  --stage all
```

GPU sharing is explicit because two DDLP jobs may exceed the device's memory.
Without `--allow-gpu-sharing`, at most one pipeline runs on each supplied GPU.
LPIPS/SSIM/PSNR validation is evaluated in frame chunks controlled by
`image_metric_batch_size` (default: 32), which bounds its temporary GPU-memory
usage without changing the reported metrics.

The checkpoint names are stable:

```text
stage1/saves/stage1_native_best.pth
stage1/saves/stage1_native_last.pth
stage2/saves/stage2_rollout_best.pth
stage2/saves/stage2_rollout_last.pth
```

Two-body relative cells use
`generic_long_range_acceleration`. Balls relative cells use
`free_collision`. The long-range per-edge acceleration bound is controlled by
`dynamics_acceleration_bound_enabled` and defaults to `false`.

Aggregate completed evaluation JSON files with:

```bash
python eval/summarize_matrix_rollouts.py \
  --inputs outputs/matrix_a_g/*/*/seed_*/stage*/evaluation/full_rollout_mse.json \
  --output-dir outputs/matrix_a_g/summary
```
