# Practical DDLP Translation-Equivariance Implementation Plan

This file records the practical implementation plan for the stage-wise translation-equivariant DDLP work. It is intended as a reviewable bridge between the theoretical roadmap in `ddlp_translation_equivariance_modification_plan_augmented_stage_pipeline_updated_v2.md` and the actual code changes.

## Worktree logistics

`ddlp_minimal` is already a separate worktree on branch `ddlp_minimal`, and it contains the right starting point: fixed nuisance-variable flags, recentering, minimal latent configs, additive-composition plumbing, and the two/three-body dataset pathing. Starting from `ddlp/main` would mostly recreate work already present in `ddlp_minimal`.

Before creating the new worktree, checkpoint the current `ddlp_minimal` state, including untracked files:

```bash
cd /data2/users/lr4617/ddlp_minimal
git status --short --branch
git add -A
git status --short
git commit -m "Checkpoint ddlp_minimal before equivariance worktree"
git rev-parse --short HEAD
```

Then create a new worktree named `ddlp_minimal_equivariant` from the committed `ddlp_minimal` branch:

```bash
cd /data2/users/lr4617
test ! -e /data2/users/lr4617/ddlp_minimal_equivariant
git -C /data2/users/lr4617/ddlp worktree add \
  -b ddlp_minimal_equivariant \
  /data2/users/lr4617/ddlp_minimal_equivariant \
  ddlp_minimal
git -C /data2/users/lr4617/ddlp_minimal_equivariant status --short --branch
git -C /data2/users/lr4617/ddlp worktree list
```

If the branch name `ddlp_minimal_equivariant` already exists, use:

```bash
cd /data2/users/lr4617
git -C /data2/users/lr4617/ddlp worktree add \
  /data2/users/lr4617/ddlp_minimal_equivariant \
  ddlp_minimal_equivariant
```

## Pre-stage cleanup

Add a thin config scaffold before training new variants. This is not fully specified in the roadmap, but it will prevent the experiments from becoming entangled.

Recommended config keys:

```json
{
  "proposal_type": "patch",
  "content_mode": "burnin_mean",
  "use_fixed_background": true,
  "fixed_bg_value": 1.0,
  "composition_mode": "additive_alpha",
  "dynamics_mode": "none",
  "sequence_encoder_mode": "tracking"
}
```

Also decouple "use sequential tracking encoder" from "run dynamics prior". Currently `start_dyn_epoch > num_epochs` disables `forward_dyn`, and `forward_dyn=false` falls back to framewise encoding. For Stages 1b-4, sequential/local tracking should remain available while the learned dynamics prior and its loss are disabled.

## Stage 0: translation diagnostics and datasets

Create diagnostic scripts under:

```text
equivariance/
  make_translation_diagnostics.py
  eval_translation_equivariance.py
  test_crop_decode_equivariance.py
```

Generate two controlled dataset families using the existing HDF5 schema: `imgs`, `positions`, `sizes`, `ids`, and `in_camera`.

1. Pixel-shifted diagnostics:
   Shift `imgs` by integer pixels with white fill, update `positions`, keep `sizes` and `ids`, and recompute `in_camera`.

2. Renderer-shifted diagnostics:
   Re-render from shifted ground-truth positions instead of shifting pixels. This is the cleaner scientific position-identification-under-translation evaluation set.

Use deltas such as:

```text
(1,0), (0,1), (2,0), (0,2), (4,0), (0,4), (8,0), (0,8), (4,4), (-4,0), (0,-4)
```

Because `spatial_transform` uses `align_corners=True`, convert pixel shifts to normalized coordinates with:

```text
delta_x_norm = 2 * dx_px / (W - 1)
delta_y_norm = 2 * dy_px / (H - 1)
```

Filter whole episodes so every shifted object remains inside the image with margin `radius + max_shift + 1`. Save a `translation_metadata.json` containing source root, deltas, safe indices, coordinate convention, renderer settings, and split names.

## Stage 1a: clean decoder, crop, rendering, and static content

Implement the common rendering stack before training:

- Replace learned/background decoding with fixed constant background when `use_fixed_background=true`.
- Replace depth-style foreground composition with true additive premultiplied-alpha composition:
  `fg = sum_i alpha_i * rgb_i`, `alpha = clamp(sum_i alpha_i, 0, 1)`, `rec = fg + (1 - alpha) * b0`.
- Keep `use_scale=false`, `use_depth=false`, `use_transparency=false`, and `use_recentering=true`.
- Add a `StaticContentAggregator` that takes burn-in crop features and returns one `c_i` per slot.
- Decode all frames with expanded static content, not framewise `z_features`.

Run crop and decoder equivariance tests before training:

```text
E_crop(delta) = || C(T_delta X, q + delta) - C(X, q) ||
E_dec(delta)  = || G(q + delta, c) - T_delta G(q, c) ||
```

This stage must pass before proposal, encoder, or dynamics training.

## Stage 1b: native proposal-control autoencoder

Train the control autoencoder:

```text
proposal_type = patch
sequence_encoder_mode = tracking
dynamics_mode = none
content_mode = burnin_mean
n_kp_enc = K
topk = K
```

Keep optimizer, epochs, crop scale, decoder, content strategy, and dataset fixed. This isolates the current DDLP patch proposal/local-offset pathway. Do not use framewise decoder content.

Evaluate translation equivariance error, position RMSE, set-matched RMSE, global identity-matched RMSE, velocity RMSE, acceleration RMSE, acceleration correlation, acceleration RMS ratio, identity switches, and filtered train/validation fractions.

## Stage 2a: full-image heatmap proposal

Add a proposal interface, for example:

```text
modules/proposal_modules.py
  PatchProposal
  FullImageHeatmapProposal
  MaskCentroidProposal
```

`FullImageHeatmapProposal` should output `K` heatmaps, spatial-softmax coordinates, and optional confidence/entropy. It should replace only the proposal source used by `FgDLP.encode_prior`; the local crop offset encoder can remain unchanged for this stage.

Keep the same clean renderer, fixed background, crop settings, static-content strategy, optimizer, and no-dynamics schedule from Stage 1b.

## Stage 2b: mask-to-centroid proposal

Add `MaskCentroidProposal`.

Use sigmoid or softplus masks, compute centroids with normalized coordinate grids, and include simple stabilizers:

- minimum mass penalty to avoid empty masks;
- optional entropy or area regularizer;
- confidence from mask mass or peakness.

Keep all non-proposal settings identical to Stage 1b and Stage 2a.

## Stage 3: assignment and tracking ablation

Only implement this if Stage 1b, 2a, or 2b shows identity switches, large global-vs-framewise matching gaps, or acceleration spikes.

Add a `SoftTrackAssigner`:

```text
p_j,t = proposal candidates
mu_i,t = q_i,t-1 + (q_i,t-1 - q_i,t-2)
A_t = Sinkhorn(logits / tau)
a_i,t = sum_j A_ij,t p_j,t
q_i,t = a_i,t + local_offset(C(X_t, a_i,t), R_i,t-1)
```

Start with distance-only logits. Add local appearance similarity only if needed, using crop/reference embeddings rather than decoder content `c_i`.

Do not add a learned dynamics prior in this stage.

## Stage 4: static content inference ablation

Ablate how `c_i` is inferred only after proposal/tracking is stable. Implement:

```text
content_mode = framewise_debug
content_mode = first_frame
content_mode = burnin_mean
content_mode = burnin_confidence
content_mode = burnin_poe
```

The default for Stages 1b-3 should remain `burnin_mean` or `burnin_confidence`. Use `framewise_debug` only as a diagnostic baseline. For product-of-experts, combine Gaussian crop posteriors by precision weighting over the first `k = num_static_frames` frames.

Avoid naive full-sequence temporal pooling unless tracking is already stable, because identity switches can mix object appearances.

## Stage 5: select best autoencoder

Select the best autoencoder before introducing dynamics. Do not select by reconstruction alone.

Use:

- translation equivariance error;
- position RMSE;
- set-matched and global identity-matched RMSE;
- velocity RMSE;
- acceleration RMSE;
- acceleration Pearson correlation;
- acceleration RMS ratio;
- identity switches;
- filtered fraction.

The existing `eval/eval_bounding_boxes.py` is the right place to extend the evaluation machinery.

Optionally fine-tune the selected autoencoder with no dynamics loss, `warmup_epoch=0` or `1`, small content dimension, and no scale/depth/object-on losses.

## Stage 6: add `v2_mode_b` prior

Implement the first dynamics prior only after selecting a stable autoencoder.

Add a relative PINT-style prior that receives no content, background, scale, depth, object-on, absolute position, absolute coordinate embedding, or particle-index bias. Reuse the transformer skeleton if useful, but feed relative/invariant tokens and output only:

```text
mu_q_next = q_t + delta_q
logvar_q_next
```

The current `DynamicsDLP` predicts position, features, background, scale, depth, and transparency together, so this stage should introduce a separate position-only dynamics interface rather than continuing to route through the full old output contract.

Suggested settings:

```text
start_dyn_epoch = 20 to 40 for a 150 epoch run
beta_dyn_max = 0.05 to 0.1
beta_dyn_rec = 0.1 to 0.5 initially
pint_layers = 2 to 4
pint_heads = 4
pint_dim = 64 to 128
```

Evaluate one-step position prediction, multi-step latent rollout, translation generalization, energy drift, and acceleration-level stability.

## Stage 7: add `v2_mode_a` prior

Implement a cleaner temporal system-token prior after `v2_mode_b` is stable.

Build one translation-invariant token per time step from pairwise differences and velocities:

```text
chi_s = Embed({q_j,s - q_i,s}_{i,j}, {v_i,s}_i)
```

Feed the sequence into a causal temporal transformer and output all slot displacements:

```text
H = CausalTemporalTransformer(chi_{t-L+1:t})
(delta_q_{1:K,t+1}, logvar_q_{1:K,t+1}) = Head(H_t)
mu_i,t+1 = q_i,t + delta_q_i,t+1
```

This should be separate from PINT rather than squeezed into the old particle-token interface.

## Main implementation warning

The current code couples sequence tracking, background decoding, framewise content, and dynamics. The stage-wise plan needs these separated. The first practical milestone should therefore be:

1. proposal interface;
2. static-content aggregator;
3. fixed-background renderer;
4. additive-alpha compositor;
5. a config-level separation between `use_tracking_encoder` and `run_dynamics_prior`.

That cleanup gives the later stages clean experimental meaning.
