# Sparse multiple shooting: Balls A and G-absolute-position

This experiment package implements both uses of sparse variational multiple
shooting that were specified in the reviewed plan:

- `training`: train A from scratch and train G-absolute-position from the
  reviewed deterministic-autoencoder warm start;
- `refinement`: initialize from each model's native `best_lpips` checkpoint,
  load weights only, and optimize with a fresh optimizer.

There is deliberately no random-initialized G experiment.

It also generates a `native_42_control` for each model and seed. This control
uses posterior inference at all 42 frames (`timestep_horizon: 41`) with the
same effective batch size and optimizer steps per epoch as the sparse runs.
It is the horizon-matched training-paradigm control; the existing 11-frame
native checkpoints remain the historical reference.

## Resolved sparse configuration

`probabilistic_regime: interleaved` is the only functional regime selector.
The training stage and the shooting boundaries are derived. Redundant keys
such as `training_stage`, `shooting_enabled`, `shooting_future_frames`,
`shooting_context_frames`, and `shooting_anchor_start` are rejected.

Every sparse run uses 42 frames, 10 context frames, and one of
`L = [2, 3, 4, 8, 16, 32]`. Frame 10 is the first filtering-posterior anchor.
Subsequent anchors occur every `L` frames. Non-anchor future images are never
encoded; they are reconstruction targets for prior-generated latent states.

A shoots the full DDLP state (position, scale, presence, depth, content, and
background). G-absolute-position shoots position only and retains its static
representation state across rollout segments.

Stage-1 gradient clipping remains disabled, matching the existing Stage-1
trainer. Every run uses a physical batch size of 32 with one optimizer update
per batch (`gradient_accumulation_steps: 1`), for effective batch size 32.

## Budgets and optimizer policy

Training-paradigm runs use 3,683 optimizer steps per epoch. This preserves the
reviewed decoded-frame exposure while holding optimizer updates and effective
batch size fixed across anchor spacings. A runs for 150 scheduled epochs and G
for 75.

The A refinement runs retain a fixed total budget of 20,000 optimizer steps;
their 3,683-step epoch length fixes validation and scheduler cadence rather
than the total refinement budget. G-absolute-position refinement runs have no
optimizer-step cap and therefore complete all 20 configured epochs (73,660
optimizer steps). Their outputs use the separate `refinement_20epochs`
namespace so they cannot collide with earlier capped runs. Refinement does not
restore Adam moments or scheduler state because the objective and sequence
distribution change at the regime boundary. It uses deliberately recalibrated
initial learning rates rather than the decayed rates stored in the source
checkpoints:

- A: `5e-5`;
- G-absolute-position: `2e-5`.

## Generate and inspect

The checked-in registry is generated from the manifest with:

```bash
PYTHONNOUSERSITE=1 /vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python \
  experiments/generate_sparse_ms_configs.py
```

Inspect a proposed launch without starting jobs:

```bash
PYTHONNOUSERSITE=1 /vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python \
  experiments/run_sparse_ms_matrix.py \
  --registry configs/experiments/sparse_ms_balls_a_g_abs/run_registry.json \
  --paradigms refinement --anchor-spacings 8 --seeds 0 --dry-run
```

## Recommended execution gates

1. Run one refinement smoke job for each model at `L=8`, seed 0. Confirm finite
   loss, nonzero prior gradients, the expected anchor list, and full 42-frame
   reconstructions.
2. Run the seed-0 `native_42_control`, then screen all six spacings separately
   for `training` and `refinement`.
3. Select the spacing independently for A and G using the predeclared
   long-horizon validation metric; do not select on the test set.
4. Launch seeds 0, 1, and 2 only for the selected settings and their native
   baselines.
5. Report the G results as conditional on the shared deterministic-AE
   representation initialization. Fully independent representation seeds
   require separately trained deterministic-AE checkpoints.

The runner refuses to reuse a non-empty output directory. Use a new output
root or an explicit, reviewed resume procedure rather than overwriting a run.
