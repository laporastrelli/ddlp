# Practical DDLP Translation-Equivariance Implementation Plan

This file records the practical implementation plan for the stage-wise translation-equivariant DDLP work. It is intended as a reviewable bridge between the theoretical roadmap in `ddlp_translation_equivariance_modification_plan_augmented_stage_pipeline_updated_v2.md` and the actual code changes.

## Worktree logistics

`ddlp_minimal` is already a separate worktree on branch `ddlp_minimal`, and it contains the right starting point: fixed nuisance-variable flags, recentering, minimal latent configs, additive-composition plumbing, and the two/three-body dataset pathing. Starting from `ddlp/main` would mostly recreate work already present in `ddlp_minimal`.

The equivariant worktree already exists:

```text
/data2/users/lr4617/ddlp_minimal_equivariant  ddlp_minimal_equivariant
```

Use `/data2/users/lr4617/ddlp_minimal_equivariant` for future code edits and experiments. Keep `/data2/users/lr4617/ddlp_minimal` as the preserved baseline/reference worktree. This practical plan is mirrored in both worktrees; keep the equivariant copy synchronized with any reviewed plan changes so the branch containing the code also contains the implementation notes.

Useful sanity checks:

```bash
git -C /data2/users/lr4617/ddlp worktree list
git -C /data2/users/lr4617/ddlp_minimal status --short --branch
git -C /data2/users/lr4617/ddlp_minimal_equivariant status --short --branch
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

Generate shifted diagnostic datasets using renderer-shifted data only. Pixel-space shifting of already-rendered frames is not an acceptable Stage 0 dataset construction method, because it introduces interpolation, antialiasing, and boundary artifacts that are not part of the physical scene renderer. The shifted datasets must be produced by shifting the source world-coordinate trajectories and then reusing the same world-to-pixel mapping, radius, colors, antialiasing, and HDF5 writing logic as the original dataset-generation scripts.

Current dataset correspondence:

```text
two-body full HDF5 root:
  /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5
  has circ_2body_training_TRUE_WORLD.h5.1
  has circ_2body_training_TRUE_PIXEL.h5.1

two-body short-training HDF5 root:
  /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5_short_training
  has train length 60 and val/test length 360
  does not carry the TRUE_WORLD companion

three-body HDF5 root:
  /data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5
  has circ_3body_training_TRUE_WORLD.h5.1
  exact renderer bounds are recorded in:
  /data2/users/lr4617/data_scripts/diffusion_forcing/three_body_filter_radius_report.json
  has train length 60 and val/test length 360
```

For two-body, the full HDF5 `positions` were checked against `circ_2body_training_TRUE_PIXEL.h5.1`, and the first train rows match row-for-row with zero pixel-coordinate error. Therefore the full two-body root has a one-to-one correspondence between rendered HDF5 rows and the companion `TRUE_WORLD`/`TRUE_PIXEL` trajectory rows. The shifted short-training dataset should be generated from the full two-body `TRUE_WORLD` companion, then matched to the short-training template lengths.

For three-body, the current root contains a `TRUE_WORLD` companion with the same split structure and counts as the rendered HDF5 root. The exact original renderer bounds are not obtained by recomputing bounds from the filtered companion file; they are the wider bounds recorded in `three_body_filter_radius_report.json`. Using those report bounds reproduces the checked rendered pixel positions at numerical zero. Therefore the shifted three-body mode must load or receive those exact bounds and must fail if `dx+000_dy+000` does not reproduce the rendered template.

The existing DDLP HDF5 schema should be preserved:

```text
imgs       : (N, T, 64, 64, 3), uint8
positions  : (N, T, K, 2), pixel [x, y]
sizes      : (N, T, K), pixel radius
ids        : (N, T, K)
in_camera  : (N, T, K)
```

The original dataset-generation scripts to extend are:

```text
two-body   : data_scripts/create_video_dataset_ddlp_df.py
three-body : data_scripts/diffusion_forcing/create_video_three_body_filter.py
```

These scripts already contain the rendering functions that should be reused:

```text
render_two_body_frames_64_uniform(...)
render_three_body_frames_64_uniform(...)
```

Add a new CLI mode to each script:

```text
--mode create_shifted_hdf5_from_world
```

This mode should take the source world-coordinate HDF5 and an existing rendered DDLP HDF5 template root, then write a renderer-shifted DDLP HDF5 dataset root:

```bash
python data_scripts/create_video_dataset_ddlp_df.py \
  --mode create_shifted_hdf5_from_world \
  --source_world_h5 /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5/circ_2body_training_TRUE_WORLD.h5.1 \
  --match_template_root /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5_short_training \
  --shifted_output_root /data2/users/lr4617/data_translation_diagnostics/twobody_world_shift \
  --splits train val test \
  --deltas_px "0,0;1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4" \
  --fixed_radius_px 5 \
  --common_safe \
  --overwrite
```

```bash
python data_scripts/diffusion_forcing/create_video_three_body_filter.py \
  --mode create_shifted_hdf5_from_world \
  --source_world_h5 /data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5/circ_3body_training_TRUE_WORLD.h5.1 \
  --global_bounds_json /data2/users/lr4617/data_scripts/diffusion_forcing/three_body_filter_radius_report.json \
  --match_template_root /data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5 \
  --shifted_output_root /data2/users/lr4617/data_translation_diagnostics/threebody_world_shift \
  --splits train val test \
  --deltas_px "0,0;1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4" \
  --fixed_radius_px 3 \
  --common_safe \
  --overwrite
```

Implementation details:

1. Load `/features`, `/val_features`, and `/test_features` from `--source_world_h5`.
2. Preserve the same split-to-file mapping as the current scripts:
   `/features -> train.hdf5`, `/val_features -> val.hdf5`, `/test_features -> test.hdf5`.
3. Group by `run`, sorted in the source file order. The companion world files for these rendered roots are reindexed to the accepted rendered episodes, so row `i` in the rendered template corresponds to run `i` in the companion file.
4. Use `--match_template_root` to determine the number of episodes and sequence length to write for each split. This is essential for two-body short training and three-body training, where train is 60 frames while val/test are 360 frames.
5. Recover the exact original unshifted `global_bounds` used by the renderer and freeze these bounds for every shifted delta. If recomputing `global_bounds` from the source world file reproduces `dx+000_dy+000`, that is acceptable. Otherwise require `--global_bounds` or `--global_bounds_json`. For the current three-body radius-3 dataset, use:

```text
[-21.97976675300183, 21.993378755576938, -21.98666550611164, 21.97885404229106]
```

Do not recompute bounds after shifting, because that would rescale the scene instead of translating it in pixel space. Do not continue if the exact bounds cannot be recovered.
6. Use the requested pixel delta `(dx_px, dy_px)` only as the user-facing diagnostic unit. Convert it to a world-coordinate delta using the frozen mapping:

```text
inner_w = W - 1 - 2 * fixed_radius_px
inner_h = H - 1 - 2 * fixed_radius_px
dx_world = dx_px * (xmax - xmin) / inner_w
dy_world = -dy_px * (ymax - ymin) / inner_h
```

The negative sign for `dy_world` is required because image `y` increases downward while world `y` increases upward.

7. Add `(dx_world, dy_world)` to every body's world coordinates for the episode.
8. Reuse `render_two_body_frames_64_uniform(..., return_positions_px=True)` or `render_three_body_frames_64_uniform(..., return_positions_px=True)` with the frozen `global_bounds`, fixed radius, colors, background, and supersampling.
9. Write `positions` from the renderer-returned pixel positions, not from ad hoc pixel arithmetic. The expected diagnostic property is still `positions_delta - positions_zero = (dx_px, dy_px)` up to numerical tolerance, but the dataset is produced by the renderer.
10. Copy/generate `sizes`, `ids`, and `in_camera` with the same conventions as the existing HDF5 creation path.

For each split and each translation `(dx_px, dy_px)`:

1. Read the corresponding source world-coordinate split and the template HDF5 split.
2. Convert `(dx_px, dy_px)` to `(dx_world, dy_world)` using the frozen original bounds.
3. Shift world coordinates for all bodies by the same world delta.
4. Render shifted world coordinates through the original renderer.
5. Compute a whole-episode safe mask on the renderer-returned pixel coordinates:
   `radius + margin <= x_shifted <= W - 1 - radius - margin`,
   `radius + margin <= y_shifted <= H - 1 - radius - margin`.
6. If `--common_safe` is enabled, intersect the safe episode indices across all requested deltas for that split.
7. Store the same safe episode order for every delta so row `n` in `dx+004_dy+000/val.hdf5` corresponds to row `n` in `dx+000_dy+000/val.hdf5`.

The output layout should make paired comparisons trivial:

```text
/data2/users/lr4617/data_translation_diagnostics/twobody_world_shift/
  dx+000_dy+000/
    train.hdf5
    val.hdf5
    test.hdf5
  dx+004_dy+000/
    train.hdf5
    val.hdf5
    test.hdf5
  translation_metadata.json

/data2/users/lr4617/data_translation_diagnostics/threebody_world_shift/
  dx+000_dy+000/
    train.hdf5
    val.hdf5
    test.hdf5
  dx+004_dy+000/
    train.hdf5
    val.hdf5
    test.hdf5
  translation_metadata.json
```

The `dx+000_dy+000` dataset should be a re-rendered safe subset from world coordinates, not a blind copy. This gives a direct check that the shifted-mode renderer reproduces the original rendering path.

Use deltas such as:

```text
(1,0), (0,1), (2,0), (0,2), (4,0), (0,4), (8,0), (0,8), (4,4), (-4,0), (0,-4)
```

Because `spatial_transform` uses `align_corners=True`, convert pixel shifts to normalized coordinates with:

```text
delta_x_norm = 2 * dx_px / (W - 1)
delta_y_norm = 2 * dy_px / (H - 1)
model_delta_yx = [delta_y_norm, delta_x_norm]
```

Filter whole episodes so every shifted object remains inside the image with margin `radius + max_shift + 1`. Save a `translation_metadata.json` containing source root, deltas, safe indices, coordinate convention, renderer settings, and split names.

The metadata should also record:

```json
{
  "construction": "renderer_shift_from_world_coordinates",
  "pixel_shift_dataset_allowed": false,
  "source_world_h5": "...",
  "match_template_root": "...",
  "global_bounds_frozen": true,
  "global_bounds": ["xmin", "xmax", "ymin", "ymax"],
  "deltas_px": [[4, 0]],
  "deltas_world": [["dx_world", "dy_world"]],
  "coordinate_order_hdf5": "xy",
  "coordinate_order_model": "yx",
  "align_corners": true,
  "colors": {
    "1": [38, 139, 210],
    "2": [255, 0, 0],
    "3": [34, 139, 34]
  }
}
```

Validation checks for the shifted-dataset mode:

1. For every delta, `positions_delta - positions_zero` must equal `(dx_px, dy_px)` up to floating point tolerance.
2. `sizes` and `ids` must match the base safe subset exactly.
3. `in_camera` must be one for retained non-padded frames and zero for padded frames, if any.
4. `dx+000_dy+000` should match the existing rendered template for the same safe subset. For images, allow only tiny antialiasing/rounding differences; for positions, require near-zero error.
5. The output train/val/test shapes must match `--match_template_root` after safe filtering, except for the reduced episode count caused by the common-safe mask.
6. No shifted dataset should be produced by translating `imgs` arrays directly.

**Encoder equivariance diagnostics:

The primary encoder metric should compare the encoding of a shifted video with the expected translated version of the encoding of the unshifted video. It should not compare `z_shifted` directly to `z_base`, because the position component is supposed to change under translation. For an encoder `E` and a latent partition `z = (q, c, ...)`, compute:

```text
z_base    = E(video_base)
z_shifted = E(video_shifted)

q_base, c_base       = split_position_content(z_base)
q_shifted, c_shifted = split_position_content(z_shifted)

delta_model = pixel_delta_to_model_delta(dx_px, dy_px, H, W, order="yx")
q_expected  = q_base + delta_model

q_shifted_matched, c_shifted_matched = match_slots(
    q_shifted,
    c_shifted,
    reference=q_expected,
)

q_err_model = q_shifted_matched - q_expected
q_err_px    = model_delta_to_pixel_delta(q_err_model, H, W, order="yx")

E_enc_pos_rmse_px = rmse(q_err_px)
E_enc_content_mse = mse(c_shifted_matched, c_base)
```

With `align_corners=True` and model positions in normalized `[-1, 1]` coordinates:

```text
delta_x_norm = 2 * dx_px / (W - 1)
delta_y_norm = 2 * dy_px / (H - 1)
```

If the model position tensor uses `[y, x]` order, then:

```text
delta_model = [delta_y_norm, delta_x_norm]
```

If the diagnostic shift is available only in world coordinates, convert it through the frozen renderer bounds first, then convert the resulting pixel shift to normalized model coordinates:

```text
dx_px =  dx_world * inner_w / (xmax - xmin)
dy_px = -dy_world * inner_h / (ymax - ymin)
```

The negative sign for `dy_px` appears because increasing world `y` moves upward in the rendered image, while increasing image-space `y` moves downward. For the Stage 0 shifted HDF5 roots, prefer the recorded `deltas_px` as the diagnostic unit and use the frozen renderer bounds only when a world-space delta must be recovered.

The main scalar for encoder equivariance should be `E_enc_pos_rmse_px`, not raw whole-latent MSE. A raw MSE over `z` mixes position, content, scale, ordering, posterior variance, and unit conventions, so it is useful only as a secondary logging number. Reporting position error in pixels gives a direct interpretation, for example "the encoder is equivariant to within 0.25 px under a 4 px translation." Always compute this after slot or identity matching when slots can permute.

The content/appearance component has a different target: it should be approximately invariant under global translation. Therefore report `E_enc_content_mse` or a normalized content error separately from the position error. Large content error with small position error means the encoder moves objects correctly but still lets translation leak into appearance. Small content error with large position error means the content is stable but the position channel is not carrying the geometric shift correctly.

End-to-end encode-decode equivariance is a complementary metric, not a replacement for the primary encoder metric:

```text
I_base_rec    = G(E(video_base))
I_shifted_rec = G(E(video_shifted))
I_ref         = T_delta(I_base_rec)

E_ae_equiv_mse = mse(I_shifted_rec, I_ref)
```

This metric asks whether the full autoencoder approximately commutes with translation in frame space. It is more visually interpretable than latent MSE and should be saved with inverse-shift visualizations, but it does not isolate the encoder: decoder equivariance, weak reconstructions, object symmetry, background dominance, and content leakage can hide or amplify encoder-side errors. Use `E_enc_pos_rmse_px` and `E_enc_content_mse` to diagnose the encoder itself; use `E_ae_equiv_mse` to check whether those encoder latents still produce an equivariant reconstruction through the learned decoder.

**Decoder equivariance diagnostics**:

`I_ref = T_delta I0` means: first decode an image at the original latent positions, then apply an independent image-space translation operator by the known delta. This is not a dataset-generation method; it is only a diagnostic reference for a decoder self-consistency test.

For a trained decoder `G`, compute:

```text
I0      = G(q, c)
I_delta = G(q + delta_model, c)
I_ref   = T_delta(I0)
E_dec   = || I_delta - I_ref ||
```

Here `q` lives in the model's normalized coordinate space, typically `[-1, 1]`, while `I_ref` is constructed in pixel space. Therefore choose one diagnostic shift in pixel units, then express that same shift in normalized model coordinates before adding it to `q`. For `align_corners=True` and image size `H x W`:

```text
delta_x_norm = 2 * dx_px / (W - 1)
delta_y_norm = 2 * dy_px / (H - 1)
```

If the model position tensor uses `[y, x]` order, then:

```text
delta_model = [delta_y_norm, delta_x_norm]
I_delta     = G(q + delta_model, c)
I_ref       = translate_pixels(I0, dx_px, dy_px)
```

For a `64 x 64` image, a rightward `+4` px shift has `delta_x_norm = 2 * 4 / 63 ~= 0.12698`, so the decoder-side call is `G(q + [0, 0.12698], c)` when shifting only in `x`. The affine rescaling is only used to convert the intended pixel shift into the normalized coordinate delta added to `q`; `I_ref` itself is produced by applying the signed pixel translation to `I0`.

Coordinate conventions to check in code:

```text
HDF5 positions: [x, y] in pixels
model q       : usually [y, x] in normalized coordinates
positive dy_px: downward in image space
positive dx_px: rightward in image space
```

This is meaningful because `I_delta` and `I_ref` are two different ways of asking for the same transformation: move the decoded objects by changing latent positions, or move the already-decoded image by the same signed pixel translation. The frame-space MSE is a valid equivariance residual because `I_ref` encodes the direction and magnitude of the requested translation. However, MSE alone is not very interpretable, especially for symmetric disks or weak reconstructions, so report signed object-motion diagnostics too:

```text
centroid_error_i = centroid(alpha_i(q + delta, c)) - centroid(alpha_i(q, c)) - delta_px
```

Also save inverse-shift visualizations:

```text
T_-delta(I_delta), I0, abs(T_-delta(I_delta) - I0)
```

The decoder test is unsupervised with respect to real shifted labels, but not directionless: the reference translation operator and centroid errors encode the expected signed movement. Use renderer-shifted datasets for end-to-end reconstruction/position checks, and use this self-consistency test to isolate whether the learned decoder/rendering path itself is translation equivariant.

Stage 0 one-line executable commands:

```bash
/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3 /data2/users/lr4617/data_scripts/create_video_dataset_ddlp_df.py --mode create_shifted_hdf5_from_world --source_world_h5 /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5/circ_2body_training_TRUE_WORLD.h5.1 --match_template_root /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5_short_training --shifted_output_root /data2/users/lr4617/data_translation_diagnostics/twobody_world_shift --splits train val test --deltas_px "0,0;1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4" --fixed_radius_px 5 --common_safe --overwrite
```

```bash
/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3 /data2/users/lr4617/data_scripts/diffusion_forcing/create_video_three_body_filter.py --mode create_shifted_hdf5_from_world --source_world_h5 /data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5/circ_3body_training_TRUE_WORLD.h5.1 --global_bounds_json /data2/users/lr4617/data_scripts/diffusion_forcing/three_body_filter_radius_report.json --match_template_root /data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5 --shifted_output_root /data2/users/lr4617/data_translation_diagnostics/threebody_world_shift --splits train val test --deltas_px "0,0;1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4" --fixed_radius_px 3 --common_safe --overwrite
```

```bash
python3 /data2/users/lr4617/ddlp_minimal_equivariant/equivariance/eval_translation_equivariance.py --translation_root /data2/users/lr4617/data_translation_diagnostics/twobody_world_shift --output_json /data2/users/lr4617/data_translation_diagnostics/twobody_world_shift/equivariance_eval.json
```

```bash
python3 /data2/users/lr4617/ddlp_minimal_equivariant/equivariance/eval_translation_equivariance.py --translation_root /data2/users/lr4617/data_translation_diagnostics/threebody_world_shift --output_json /data2/users/lr4617/data_translation_diagnostics/threebody_world_shift/equivariance_eval.json
```

```bash
/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python3 /data2/users/lr4617/ddlp_minimal_equivariant/equivariance/test_crop_decode_equivariance.py --mode both --deltas_px "1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4"
```

## Stage 1a: clean decoder, crop, rendering, and static content

Implement the common rendering stack before training:

- Replace learned/background decoding with fixed learnable constant background when `use_fixed_background=true`.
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

### Updated implementation plan for Stage 1a and Stage 1b

1. Add Stage 1a/1b config flags.
   Add explicit flags for the clean path:
   `use_fixed_background=true`, `composition_mode="premult_alpha"`, `content_mode="burnin_mean"`, `proposal_type="patch"`, `sequence_encoder_mode="tracking"`, and `dynamics_mode="none"`.
   Keep:
   `use_scale=false`, `use_depth=false`, `use_transparency=false`, `use_recentering=true`, and `enable_enc_attn=false`.

2. Decouple tracking encoder from dynamics prior.
   Introduce an explicit control split:
   `sequence_encoder_mode="tracking"` selects sequential/local tracking encode,
   while `dynamics_mode="none"` disables learned dynamics prior/loss.
   Do not use `start_dyn_epoch > num_epochs` as the Stage 1b mechanism, because that legacy switch also drops to framewise encoding in the current training path.

3. Train Stage 1b as deterministic reconstruction-only autoencoder.
   For the Stage 1b control, disable posterior sampling and train with video reconstruction MSE only:
   `deterministic_model=true`, `recon_loss_type="mse"`, `beta_rec=1.0`, `beta_kl=0`, and `beta_dyn=0`.
   Keep tracking/proposal learning active (`train_enc_prior=true`) unless intentionally ablated.

4. Canonicalize alpha-composition mode naming.
   Use `composition_mode="premult_alpha"` as the canonical Stage 1a/1b name.
   Keep `"additive_alpha"` only as a backward-compatible alias/config option.
   Keep the legacy depth-style path as a separate non-Stage-1a/1b compatibility mode.

5. Replace foreground rendering for the clean path.
   For `composition_mode="premult_alpha"` (and alias `"additive_alpha"`), bypass the depth-style importance renderer and use:

   ```text
   fg = sum_i alpha_i * rgb_i
   alpha = clamp(sum_i alpha_i, 0, 1)
   rec = fg + (1 - alpha) * b0
   ```

6. Add fixed background branch with learned default `b0`.
   Implement broadcast background `b0` used when `use_fixed_background=true`.
   Default to learned `b0` for Stage 1b.
   This replaces per-frame learned background encoding/decoding in Stage 1a/1b, so reconstruction depends on objects plus a constant background, not an image-specific background latent.

7. Add static burn-in content aggregation.
   Add a `StaticContentAggregator` or helper that pools content features across the burn-in/context frames:

   ```text
   c_i = mean_{t <= k} E_c(C(X_t, q_i,t))
   ```

   Use `num_static_frames` as `k`. For Stage 1b, start with simple mean pooling (`burnin_mean`).
   Pool from `mu_features` (or equivalently `z_features` when deterministic), and keep confidence-gated/PoE variants for later stages.

8. Decode all frames with static content.
   Preserve framewise `mu_features`, `logvar_features`, and `z_features` for diagnostics/loss compatibility, but route decoder reconstruction through expanded static content:

   ```text
   z_features_static[:, t, i] = c_i
   ```

   This prevents framewise content from absorbing crop miscentering, proposal errors, or residual motion.
   In deterministic Stage 1b, `z_features == mu_features` by construction; keep both tensors for interface compatibility.

9. Create Stage 1b native patch-control configs.
   Create two configs, likely:
   `configs/twobody_stage1b_patch_control.json`
   `configs/threebody_stage1b_patch_control.json`

   Use:

   ```text
   proposal_type = patch
   sequence_encoder_mode = tracking
   content_mode = burnin_mean
   dynamics_mode = none
   deterministic_model = true
   n_kp_enc = K
   topk = K
   warmup_epoch = 0
   beta_kl = 0
   beta_dyn = 0
   beta_rec = 1
   recon_loss_type = mse
   ```

   Use `K=2` for two-body and `K=3` for three-body. Keep optimizer, epochs, crop scale, decoder, content strategy, and dataset fixed.

10. Run order and gates.
    First run syntax/smoke checks. Then pass Stage 1a crop/rendering equivariance tests. Then train Stage 1b in tracking+no-dynamics deterministic mode. Then reuse `eval/eval_translation_equivariance_checkpoint.py` for checkpoint translation evaluation plus position RMSE, set/global identity matching, velocity/acceleration metrics, identity switches, and filtered fractions.

    Stage 1a test gate remains:
   Keep the current synthetic test, but add a model-renderer test that does not require trained weights. This is valid because it tests geometry, not reconstruction quality:

   ```text
   C(T_delta X, q + delta) ~= C(X, q)
   G(q + delta, c) ~= T_delta G(q, c)
   ```

   Use fixed seeded content or synthetic nondegenerate RGBA patches so alpha mass is meaningful. This catches STN sign/order bugs, `align_corners` mistakes, recentering errors, and compositing mistakes before training.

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

### Patch-based Stage 1b reconstruction screen

Generated with `equivariance/summarize_patch_recentering_runs.py` over the patch-proposal runs available on 2026-06-04. Each cell reports best validation reconstruction loss at epoch, latest validation reconstruction loss, and the number of repeated runs when more than one run maps to the same configuration. Lower is better. Run identifiers are intentionally omitted from the table.

| Proposal selection | alpha | alpha * RGB-bg residual | RGB-bg residual |
| --- | --- | --- | --- |
| NMS | best 2.404 @ e8; latest 44.082; n=2 | best 2.997 @ e15; latest 6.231 | best 4.515 @ e10; latest 12.906 |
| Top-k | best 34.538 @ e8; latest 62.994; n=2 | best 31.478 @ e12; latest 35.944 | - |

### Patch-based Stage 1b trajectory screen

Generated with `eval/run_nms_autoencoder_trajectory_metrics.sh` using `eval/eval_autoencoder_trajectory_metrics.py` on post-recentering-correction runs with at least 15 logged epochs. These metrics use global identity matching: one fixed Hungarian permutation is selected per video and applied across every frame. Lower is better for validation loss, RMSE, acceleration RMS ratio, and identity switches; higher is better for Pearson correlations. The run logs do not report a validation accuracy metric, so the second column reports the best validation loss used for `_best.pth` model selection. All stage-wise rows kept every evaluated trajectory, so their filtered fraction is `0.0` for validation. Bold rows mark the stage-wise best validation loss and all tied lowest-switch stage-wise rows for each table. <span style="color:#b45309"><strong>Orange rows are external reference baselines, not part of the stage-wise implementation sweep.</strong></span>

#### Two-body results

| Bias type | Best val loss | Split | Pos RMSE px | Pos Pearson | Vel RMSE px | Vel Pearson | Acc RMSE px | Acc Pearson | Acc RMS ratio | Switch videos/events |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <span style="color:#b45309"><strong>External reference: standard DDLP, 4-slot recentered extraction</strong></span> | <span style="color:#b45309">2.518 @ e32; eval ckpt LPIPS-best @ e30</span> | <span style="color:#b45309">valid</span> | <span style="color:#b45309">0.388</span> | <span style="color:#b45309">1.000</span> | <span style="color:#b45309">0.017</span> | <span style="color:#b45309">0.998</span> | <span style="color:#b45309">0.028</span> | <span style="color:#b45309">0.452</span> | <span style="color:#b45309">2.288</span> | <span style="color:#b45309">0 / 0</span> |
| Patch NMS, alpha | 2.404 @ e8 | valid | 4.684 | 0.998 | 0.041 | 0.993 | 0.053 | 0.300 | 4.193 | 1 / 2 |
| Patch top-k, alpha | 34.538 @ e8 | valid | 4.644 | 0.675 | 0.151 | 0.672 | 0.046 | 0.226 | 3.351 | 65 / 7836 |
| Patch NMS, alpha * RGB-bg residual | 1.984 @ e49 | valid | 4.927 | 0.991 | 0.058 | 0.984 | 0.070 | 0.226 | 5.347 | 3 / 18 |
| Patch top-k, alpha * RGB-bg residual | 29.968 @ e30 | valid | 3.949 | 0.665 | 0.148 | 0.663 | 0.036 | 0.257 | 2.669 | 67 / 7783 |
| Patch NMS, RGB-bg residual | 1.508 @ e35 | valid | 4.349 | 0.982 | 0.037 | 0.978 | 0.048 | 0.295 | 3.691 | 7 / 37 |
| Full-image heatmap | 0.968 @ e69 | valid | 1.091 | 0.996 | 0.023 | 0.994 | 0.037 | 0.380 | 2.834 | 1 / 103 |
| **Mask centroid** | **1.120 @ e69** | **valid** | **1.581** | **1.000** | **0.033** | **0.993** | **0.056** | **0.292** | **4.214** | **0 / 0** |
| **Full-image heatmap + offset warmup** | **0.924 @ e72** | **valid** | **0.490** | **1.000** | **0.039** | **0.990** | **0.066** | **0.213** | **4.926** | **0 / 0** |
| **Mask centroid + offset warmup** | **0.990 @ e27** | **valid** | **1.028** | **1.000** | **0.022** | **0.997** | **0.039** | **0.347** | **2.968** | **0 / 0** |
| Full-image heatmap + soft-NMS entmax | 70.538 @ e74 | valid | 9.661 | 0.001 | 0.489 | 0.000 | 0.483 | -0.000 | 35.810 | 0 / 0|
| Mask centroid + soft-NMS entmax | 60.273 @ e69 | valid | 9.759 | 0.001 | 0.390 | 0.000 | 0.100 | -0.000 | 7.052 | 6 / 20 |

The best stage-wise two-body validation loss comes from `Full-image heatmap + offset warmup`, which is also the strongest stage-wise row on position RMSE, although its acceleration metrics are weaker than several alternatives. The external standard-DDLP reference has the best trajectory metrics overall, but it is not an ablation row: it uses `n_kp_enc=4`, post-hoc particle selection, and recentered extraction from `/data2/users/lr4617/ddlp/eval/eval_bounding_boxes.py`; it also filtered 1/200 validation trajectories (`0.5%`). Among stage-wise rows, the lowest-switch criterion is tied by four zero-switch runs. Among those, the two warmup variants are the meaningful candidates: the soft-NMS entmax heatmap run also has zero switches, but its validation loss and trajectory metrics are poor because the extracted positions are effectively non-informative. Among patch-only variants, `Patch NMS, RGB-bg residual` remains the strongest trajectory candidate on position/velocity/acceleration RMSE, while `Patch NMS, alpha` remains the most identity-stable patch-only model.

#### Three-body results

| Bias type | Best val loss | Split | Pos RMSE px | Pos Pearson | Vel RMSE px | Vel Pearson | Acc RMSE px | Acc Pearson | Acc RMS ratio | Switch videos/events |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Patch NMS, alpha (T=10) | 1.936 @ e13 | valid | 0.779 | 0.993 | 0.026 | 0.965 | 0.037 | 0.077 | 13.305 | 3 / 486 |
| **Patch NMS, RGB-bg residual (T=10)** | **1.557 @ e7** | **valid** | **0.674** | **1.000** | **0.025** | **0.970** | **0.038** | **0.074** | **13.607** | **0 / 0** |
| Patch NMS, alpha * RGB-bg residual (T=10) | 1.402 @ e15 | valid | 0.707 | 0.998 | 0.024 | 0.973 | 0.036 | 0.080 | 12.781 | 2 / 56 |
| **Mask centroid + offset warmup (T=10)** | **0.776 @ e64** | **valid** | **0.626** | **1.000** | **0.020** | **0.980** | **0.030** | **0.094** | **10.674** | **0 / 0** |

The best three-body row is `Mask centroid + offset warmup (T=10)`: it has the best validation loss, position RMSE, velocity RMSE, acceleration RMSE, acceleration RMS ratio, and tied-best zero-switch identity stability. `Patch NMS, RGB-bg residual (T=10)` is also identity-stable with zero switches, but its validation and trajectory losses are weaker. The first evaluation attempt for the T=19 three-body patch runs failed because `eval_seq_len=360` is not a multiple of `timestep_horizon=19`; rerun the updated `eval/run_nms_autoencoder_trajectory_metrics.sh`, which now passes `--eval_seq_len 342` for those T=19 rows, before adding them to this table.

For a globally matched prediction $\hat p_{v,t,i} \in \mathbb{R}^2$ and target $p_{v,t,i} \in \mathbb{R}^2$, both expressed in pixel coordinates after converting DDLP latent $[y, x]$ coordinates to image-space $[y, x]$ pixels:

$$
\mathrm{Pos\ RMSE}_{\mathrm{px}}
= \sqrt{
\frac{1}{VTND}
\sum_{v,t,i,d}
\left(\hat p_{v,t,i,d} - p_{v,t,i,d}\right)^2
}.
$$

Intuitively, this is the average localization error of the posterior keypoints, measured in pixels.

Velocity is the first temporal difference:

$$
\hat v_{v,t,i} = \hat p_{v,t+1,i} - \hat p_{v,t,i},
\qquad
v_{v,t,i} = p_{v,t+1,i} - p_{v,t,i}.
$$

$$
\mathrm{Vel\ RMSE}_{\mathrm{px}}
= \sqrt{
\frac{1}{V(T-1)ND}
\sum_{v,t,i,d}
\left(\hat v_{v,t,i,d} - v_{v,t,i,d}\right)^2
}.
$$

Intuitively, this asks whether the predicted keypoints move by the correct pixel displacement from one frame to the next.

Acceleration is the second temporal difference:

$$
\hat a_{v,t,i}
= \hat p_{v,t+2,i} - 2\hat p_{v,t+1,i} + \hat p_{v,t,i},
\qquad
a_{v,t,i}
= p_{v,t+2,i} - 2p_{v,t+1,i} + p_{v,t,i}.
$$

$$
\mathrm{Acc\ RMSE}_{\mathrm{px}}
= \sqrt{
\frac{1}{V(T-2)ND}
\sum_{v,t,i,d}
\left(\hat a_{v,t,i,d} - a_{v,t,i,d}\right)^2
}.
$$

Intuitively, this measures whether the extracted trajectories have the right curvature or force-like second-order motion. This matters before adding dynamics because a model can have tolerable position error while producing noisy or physically implausible accelerations.

### Identity switches and true object distance

For every identity-switch transition reported by `eval_autoencoder_trajectory_metrics.py`, compute the true two-body inter-object distance from the HDF5 `positions` array. The reported switch distance is the average GT object distance over the transition where the set-matched assignment changes:

$$
d_{\mathrm{switch}}(v,t)
= \frac{1}{2}
\left(
\|p^{\mathrm{GT}}_{v,t,1} - p^{\mathrm{GT}}_{v,t,2}\|_2
+
\|p^{\mathrm{GT}}_{v,t+1,1} - p^{\mathrm{GT}}_{v,t+1,2}\|_2
\right).
$$

The encoded pre-switch distance is measured from the raw posterior keypoints at the timestep before the assignment flip, i.e. from $\hat p_{v,t,0}$ and $\hat p_{v,t,1}$ for a switch transition $t \rightarrow t+1$. This is the least biased diagnostic convention because measuring at $t+1$ conditions on the already-switched state. These encoded distances are not clipped to the image bounds; therefore values can exceed `64 px` when the raw latent posterior leaves `[-1, 1]`.

| Bias type | Split | Switch events | Mean GT switch dist px | Mean all GT dist px | Median GT switch dist px | Median all GT dist px | Mean encoded pre-switch dist px | Median encoded pre-switch dist px |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alpha | train | 986 | 16.81 | 17.73 | 16.29 | 17.12 | 0.31 | 0.00 |
| alpha | valid | 2 | 26.35 | 19.04 | 26.35 | 18.00 | 1061.56 | 1061.56 |
| alpha * RGB-bg residual | train | 227 | 16.36 | 17.73 | 15.97 | 17.12 | 22.45 | 16.41 |
| alpha * RGB-bg residual | valid | 18 | 15.53 | 19.04 | 14.78 | 18.00 | 423.41 | 418.46 |
| RGB-bg residual | train | 349 | 16.05 | 17.73 | 15.82 | 17.12 | 19.89 | 16.38 |
| RGB-bg residual | valid | 37 | 15.52 | 19.04 | 14.96 | 18.00 | 15.10 | 15.52 |

The train split shows a weak but consistent tendency for switches to occur at closer-than-average GT object distances across all three NMS variants. The encoded pre-switch distances distinguish different failure modes: the `alpha` train switches mostly occur after a near-collapse of the two encoded keypoints, while the `alpha` and `alpha * RGB-bg residual` validation switches involve raw posterior keypoints far outside the frame. The `RGB-bg residual` validation switches are different: their encoded pre-switch distance is close to the true object distance, which is more consistent with an in-frame identity ambiguity than with catastrophic latent drift.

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
