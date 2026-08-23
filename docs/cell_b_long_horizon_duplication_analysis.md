# Cell-B long-horizon object-duplication analysis

## Conclusion

Object duplication is the dominant *visual* long-horizon failure of cell B.
The causal mechanism is not a rollout-time increase in presence, scale, or
appearance. Instead, the six-slot encoder represents the three physical balls
as three nearly co-located, fully visible slot pairs. B's factorized
free-collision position prior progressively separates the redundant members of
each pair. Once their separation exceeds approximately one object diameter,
the already-renderable duplicate becomes a separate connected component.

This explains the short/long ranking reversal. Through the supervised
100-frame window, only 1.14% of redundant/selected pairs are more than 8 px
apart and B retains about three visible components. The instability becomes
macroscopic immediately beyond that window: the mean visible count first
exceeds 3.1 at timestep 116, 4.0 at timestep 209, and 4.75 at timestep 416.

The two existing headline evaluations are not otherwise perfectly matched:
the 100-step run uses the validation split and supervised future-target
metrics, while the 960-step run uses the test split and target-free metrics
after padding the unavailable future. That difference prevents treating their
aggregate rankings as a controlled horizon-only comparison. It does not
explain away the mechanism: within the same 200 test trajectories used by the
long run, B is stable over timesteps 10–99 and begins duplicating just beyond
the 100-frame boundary.

B also has a separate long-horizon freezing/energy-decay failure. Its final
speed is 23.9% of its initial speed and its final kinetic energy is 9.0% of its
initial value on the full 960-frame cohort. A paired three-particle
position-prior intervention confirms that this decay persists without the
redundant nodes. Duplication is therefore the main visual failure, not the only
long-horizon defect, and the two defects do not have the same immediate cause.

## Evidence that the extra structures are duplicated objects

The 200-episode, 960-step target-free frame metrics distinguish duplication
from blur, deformation, and fragmentation:

| metric | conditioning | final | interpretation |
| --- | ---: | ---: | --- |
| visible components | 2.918 | 4.945 | about two additional objects |
| extra-component rate | 0.000 | 0.950 | 95% of final frames have too many components |
| foreground area (px) | 624.6 | 1202.7 | foreground nearly doubles |
| mean component area (px) | 216.9 | 252.0 | new components have object-scale area |
| mean aspect ratio | 1.047 | 1.105 | components remain approximately circular |
| small-fragment count | 0.000 | 0.000 | failure is not small-fragment noise |
| foreground contrast | 1.06 | 1.06 | extra components retain normal contrast |

The selected diagnostic contact sheets show discrete extra magenta/yellow/cyan
balls rather than broken edges or diffuse artifacts. A and G remain near three
components and approximately 620 foreground pixels over the same horizon.

## Full-cohort latent trajectory audit

For every A/B episode, each of the three NMS-rejected slots was paired with its
nearest selected slot at the last conditioning frame. The table reports fixed
pair distance over all 200 test episodes:

| cell | window | pair distance (px) | pairs >8 px | visible components | extra rate |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 10–99 | 0.012 | 0.000 | 2.920 | 0.000 |
| A | 100–239 | 0.015 | 0.000 | 2.888 | 0.000 |
| A | 240–479 | 0.017 | 0.000 | 2.883 | 0.000 |
| A | 480–959 | 0.024 | 0.000 | 2.869 | 0.000 |
| B | 10–99 | 0.440 | 0.011 | 2.920 | 0.010 |
| B | 100–239 | 10.484 | 0.354 | 3.614 | 0.505 |
| B | 240–479 | 22.819 | 0.749 | 4.494 | 0.891 |
| B | 480–959 | 27.792 | 0.898 | 4.793 | 0.924 |

At timestep 9, B's paired centers differ by only 0.00021 px on average (maximum
0.0393 px), but by timestep 959 they exceed 8 px for 94.0% of pairs. At the
final frame, 164/200 episodes have all three pairs split and 36/200 have two
pairs split. In A, no pair exceeds 8 px at any point. Across B's 950 forecast
timesteps, mean split-pair count and visible-component count have Pearson
correlation 0.9962.

This is not explained by a noisier B encoder. At timestep 9, A actually has
larger mean paired position and velocity differences (0.00397 and 0.00212 px)
than B (0.00021 and 0.00025 px), yet A remains locked. B's paired distance grows
from 0.00021 px at timestep 9 to 0.044 at timestep 40, 2.20 at timestep 100,
14.44 at timestep 200, and 29.46 at timestep 959. Among pairs that split, the
median first crossing of 8 px is timestep 195, and the initial position/velocity
difference magnitude is essentially uncorrelated with crossing time
(`|r| < 0.03`). The instability belongs to the rollout dynamics, not to the
size of the burn-in tracking error.

The numerical table is in
`B_duplication_mechanism/full_200_pair_splitting.csv`.

## Checkpoint-level causal interventions

The checkpoint probe used B's epoch-48 best-LPIPS checkpoint on a fixed,
non-cherry-picked cohort of test episodes 0–31, with horizon 360. Its baseline
matches the full cohort closely:

| window | full 200 visible count | causal 32 visible count |
| --- | ---: | ---: |
| 10–99 | 2.920 | 2.927 |
| 100–239 | 3.614 | 3.602 |
| late causal window, 240–359 | — | 4.403 |

All interventions decode the same baseline position rollout unless explicitly
described:

| intervention, t=240–359 | visible components | extra rate | foreground px |
| --- | ---: | ---: | ---: |
| baseline | 4.403 | 0.887 | 1048.1 |
| mask redundant slots only at decoding | 2.884 | 0.018 | 629.0 |
| freeze presence | 4.403 | 0.887 | 1048.1 |
| freeze scale | 4.403 | 0.887 | 1048.1 |
| freeze content/features | 4.401 | 0.886 | 1048.8 |
| freeze every non-position attribute | 4.378 | 0.881 | 1048.8 |
| hold redundant q fixed only for attribute-prior input | 4.395 | 0.886 | 1047.3 |
| hold all q fixed only for attribute-prior input | 4.400 | 0.886 | 1048.0 |

Selected and redundant slots both have mean presence 0.997 throughout the
rollout. Presence gain and alpha-mass gain are uncorrelated with redundant-slot
displacement (all absolute Pearson/Spearman correlations below 0.10, n=96).
This falsifies the specific “position drift makes the attribute prior switch
an invisible slot on” mechanism. The slot was already on; co-location hid it.

Three additional interventions re-ran only B's position prior:

| position-prior intervention, t=240–359 | visible components | pairs >8 px |
| --- | ---: | ---: |
| baseline | 4.403 | 0.679 |
| snap redundant burn-in q history to paired selected q | 4.367 | 0.695 |
| copy paired static scale/content, keep original q history | 4.154 | 0.601 |
| snap q history and copy paired static scale/content | 3.315 | 0.195 |

The direct position-prior replay reproduces `model.sample` exactly (maximum
normalized-position difference 0). The interventions have the following exact
meaning:

- **Snap q history:** for every NMS-rejected slot, replace all ten burn-in
  positions with those of its nearest selected slot, but retain the rejected
  slot's own static scale and content vector. Duplication remains essentially
  unchanged because the position prior can still distinguish the two slots
  through those static inputs.
- **Pair static attributes:** copy the selected partner's scale and
  last-conditioning-frame content vector into the rejected slot, but retain
  its original ten-frame q history. This gives a modest improvement, while the
  small trajectory mismatch still distinguishes the pair.
- **Apply both:** give the two slots the same q history, scale, and static
  content before re-running the six-particle position prior. This substantially
  delays splitting. It does not remove the duplicated node from the all-to-all
  interaction graph, so finite-precision/asymmetric message accumulation can
  still seed differences that the recursive rollout amplifies.

Here “static attributes” are inputs to B's *position* prior, not future outputs
of its attribute prior. Scale determines collision radius and content is
embedded in pair features. The experiment therefore says that q history and
static scale/content are two symmetry-breaking inputs to the redundant-node
position dynamics. It does not say that future appearance prediction activates
the duplicate.

## Does freezing remain after redundant-slot removal?

Yes. Two interventions must be distinguished:

1. The 2.884-component result above sets the redundant slots' future presence
   to zero only during decoding. Their six-node position rollout has already
   happened, so the selected trajectories—and therefore their motion
   metrics—are exactly identical to baseline.
2. A new intervention gathers only the three burn-in-selected slots, passes
   those three position histories/scales/content vectors through the unchanged
   B position prior, and excludes the rejected slots from every pair/contact
   interaction. It then measures the selected trajectories on the same
   episodes.

On test episodes 0–31 at horizon 360:

| dynamics intervention | early speed, t=10–19 | late speed, t=240–359 | final/early speed | early kinetic | late kinetic | final/early kinetic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline six-particle prior | 2.737 | 1.222 | 0.382 | 12.696 | 3.093 | 0.185 |
| decoder mask only | 2.737 | 1.222 | 0.382 | 12.696 | 3.093 | 0.185 |
| true three-particle position prior | 2.311 | 0.806 | 0.381 | 9.324 | 1.408 | 0.166 |

Thus removing redundant nodes does not rescue motion: the proportional speed
decay is virtually unchanged, and energy decay is slightly worse. The lower
initial predicted speed in the three-particle route also shows a particle-count
distribution shift—the checkpoint was trained with six nodes—but cannot
explain away the continued within-rollout decay. Redundant interactions cause
the duplicated rendered objects; B's damping/freezing is intrinsic to the
learned position transition and requires a separate investigation.

## Architectural interpretation

The relevant operational difference is broader than “attributes before or
after position”:

- A uses the legacy 5.08M-parameter joint dynamics module. It consumes
  position, scale, presence, depth, and features together and learns to keep
  redundant hypotheses locked.
- B uses a 10.62M-parameter free-collision position module plus a separate
  5.08M-parameter all-attribute module. Its checkpoint also contains the
  unused legacy dynamics parameters.
- B's position prior is not strictly q-only: it receives burn-in scale,
  last-frame static content, and environment tokens. Future attributes are
  predicted after the position path, but static appearance/geometry can affect
  that path.
- The collision prior treats all six slots as physical particles. It has no
  latent notion that two co-located slots are alternate hypotheses for one
  object, so redundant pairs enter its pair/contact interactions as distinct
  bodies. Small posterior differences and static-attribute differences are
  repeatedly amplified.

Thus the root incompatibility is:

`six renderable slots / three objects` + `every slot treated as a physical body`
+ `no persistent redundant-slot gating or grouping`.

The factorization exposes this incompatibility; the attribute branch is not
the direct cause.

## Concrete persistent-mask implementation

The mask route retains tensors of shape `K=6` but makes only three slots
physical and renderable:

1. After the ten conditioning frames, score slots by conditioning alpha mass
   and perform spatial NMS on their positions. Store the resulting
   `active_mask [B,K]`. Select it once and keep it fixed throughout the future
   rollout; recomputing it later would allow a drifting duplicate to select
   itself.
2. Pass `active_mask` from `DDLP.sample` into
   `PositionMotionPrior.sample`, `FreeCollisionPositionPrior.forward`, and
   `ObjectInteractionTransformer.forward`.
3. Replace the current global off-diagonal interaction mask with
   `pair_mask[b,i,j] = active[b,i] & active[b,j] & (i != j)`. Apply it to the
   initial edge-to-node aggregation, every spatial-attention message/gate, and
   the final contact/velocity messages. Normalize by the number of active
   neighbours, not by the current hard-coded `K-1`.
4. Zero environment-induced updates for inactive slots and keep their next
   positions fixed (or ignore them entirely). This prevents inactive states
   from developing non-finite values even though they are never rendered.
5. After the attribute prior runs, enforce
   `z_obj_on_future *= active_mask` before `fg_module.decode_all`. The decoder
   already multiplies object alpha by `obj_on`, so this removes the object and
   recomputes the foreground/background mask consistently. Masking RGB after
   final compositing would be too late.

At inference, an even simpler equivalent is to gather the three selected slots
from q, scale, content, presence, depth, and features; run both priors and the
decoder with `K=3`; and scatter only if a six-slot output API is required. The
explicit mask is preferable if fixed six-slot shapes must be preserved. For a
trained solution, use the same selection/masking path during training so the
position prior is not exposed to a new particle-count distribution only at
test time.

## Recommended follow-ups

1. Make the dynamics particle set match the physical object set: select three
   slots once from burn-in and roll out/decode only those slots. The checkpoint
   intervention confirms that this addresses the redundant-node route but not
   B's separate damping failure.
2. If six hypotheses must be retained, propagate a persistent activity mask
   into both the position prior and decoder. Masked slots must be excluded from
   pair/contact aggregation, not merely removed at final rendering.
3. Add a burn-in duplicate-group consistency loss or hard grouping constraint
   so members of a redundant group share position updates. This treats the
   symptom but retains redundant computation.
4. Re-evaluate B with `n_kp_enc=3` (the design used by G) while keeping the
   factorized prior unchanged. This cleanly tests whether factorization works
   when its one-particle/one-object assumption is satisfied.
5. Include horizons beyond 100 in checkpoint selection. B's split-pair rate
   reaches 10% only at timestep 109, just outside the current validation
   horizon.

## Reproducibility

- Causal probe:
  `eval/analyze_b_duplication_mechanism.py`
- Causal report:
  `outputs/matrix_a_g/balls/rollout_eval_long_horizon_960/B_duplication_mechanism/report.md`
- Per-window causal metrics:
  `outputs/matrix_a_g/balls/rollout_eval_long_horizon_960/B_duplication_mechanism/window_metrics.csv`
- Latent/intervention arrays:
  `outputs/matrix_a_g/balls/rollout_eval_long_horizon_960/B_duplication_mechanism/mechanism_arrays.npz`
- Active-only motion intervention:
  `outputs/matrix_a_g/balls/rollout_eval_long_horizon_960/B_duplication_mechanism/active_only_motion_metrics.json`
- Full-cohort pair table:
  `outputs/matrix_a_g/balls/rollout_eval_long_horizon_960/B_duplication_mechanism/full_200_pair_splitting.csv`
- Existing diagnostic gallery:
  `outputs/matrix_a_g/balls/rollout_eval_long_horizon_960/diagnostic_samples_k12/sample_gallery.html`
