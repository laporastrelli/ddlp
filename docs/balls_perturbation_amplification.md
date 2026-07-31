# BALLS_INTERACTION Perturbation-Amplification Diagnostic

## Purpose

The perturbation-amplification diagnostic asks whether the rollout error of a
learned DDLP prior is comparable to the error produced by applying the same
local state discrepancy to the ground-truth physics simulator.

For an anchor frame \(h\), the position-only G prior provides a deterministic
prior trajectory \(q^{prior}\) and a deterministic posterior-inferred
trajectory \(q^{post}\). The current posterior-residual construction defines

\[
\delta q_h = q_h^{prior} - q_h^{post},
\]

\[
\hat v_h^{prior} = q_h^{prior} - q_{h-1}^{prior},
\qquad
\hat v_h^{post} = q_h^{post} - q_{h-1}^{post},
\]

and

\[
\delta v_h = \hat v_h^{prior} - \hat v_h^{post}.
\]

The residual is aligned to the corresponding ground-truth object using the
fixed slot-to-object permutation estimated over the conditioning window.

## Current Procedure

The current pipeline evaluates the following simulator initializations:

\[
\begin{array}{ll}
\text{oracle replay:}
    & \tilde q_h=q_h^{GT},\quad \tilde v_h=v_h^{GT},\\
\text{position only:}
    & \tilde q_h=q_h^{GT}+\delta q_h,\quad
      \tilde v_h=v_h^{GT},\\
\text{position velocity:}
    & \tilde q_h=q_h^{GT}+\delta q_h,\quad
      \tilde v_h=v_h^{GT}+\delta v_h.
\end{array}
\]

The simulator is rolled out for the same 70-state window from anchors
\(h\in\{11,15,20,25,30\}\). Learned-prior and simulator trajectories are both
compared against the same HDF5 ground truth. Oracle replay must have exactly
zero position, velocity, frame, and contact-signature error before any
perturbation result is accepted.

The velocity component in the position-velocity mode is currently applied at
every episode-anchor pair independently of whether the incoming ground-truth
interval was free flight, contained an object collision, or contained a wall
bounce. Because every object has unit mass in BALLS_INTERACTION,
\(p=m v=v\) numerically. The current velocity perturbation can therefore also
be viewed as a momentum perturbation, but it is applied together with the
position perturbation rather than as a separate momentum-only intervention.

## Simulator And Learned-Prior Velocity

### Simulator velocity

One video-frame interval has duration \(\Delta t=1\). The simulator divides it
into \(M=10\) substeps of duration

\[
\varepsilon=\frac{1}{M}=0.1.
\]

Let \(v_{h,m}\) be the velocity used during substep \(m\) of the interval from
frame \(h-1\) to frame \(h\). The position update is

\[
q_{h,m}=q_{h,m-1}+\varepsilon v_{h,m}.
\]

After all ten substeps,

\[
q_h-q_{h-1}
=
\varepsilon\sum_{m=1}^{M}v_{h,m}
=
\frac{1}{M}\sum_{m=1}^{M}v_{h,m}.
\]

Consequently, the backward finite difference

\[
\bar v_h^{GT}=q_h^{GT}-q_{h-1}^{GT}
\]

is the average velocity over the incoming frame interval. The HDF5 velocity

\[
v_h^{GT}=v_{h,M}
\]

is instead the endpoint velocity after the final substep.

If no object collision or wall bounce occurs,

\[
v_{h,1}=\cdots=v_{h,M}
\]

and therefore

\[
\bar v_h^{GT}=v_h^{GT}.
\]

If velocity changes inside the interval, the two quantities differ. For
example, suppose an object has velocity \(u\) for the first \(r\) substeps and
velocity \(w\) after one collision for the remaining \(M-r\) substeps. Then

\[
\bar v_h^{GT}
=
\frac{r}{M}u+\frac{M-r}{M}w,
\qquad
v_h^{GT}=w,
\]

so

\[
\bar v_h^{GT}-v_h^{GT}
=
\frac{r}{M}(u-w).
\]

An early collision makes the interval average mostly reflect \(w\), while a
late collision makes it mostly reflect \(u\). The endpoint velocity is always
\(w\).

### Learned-prior velocity proxy

G does not infer or predict a separately supervised instantaneous velocity.
It uses the backward finite difference

\[
\hat v_h=q_h-q_{h-1}
\]

with \(\Delta t=1\) as its current velocity proxy when forecasting the next
position. Therefore,

\[
\begin{aligned}
\delta v_h
&=\hat v_h^{prior}-\hat v_h^{post}\\
&=(q_h^{prior}-q_h^{post})
 -(q_{h-1}^{prior}-q_{h-1}^{post}).
\end{aligned}
\]

With \(e_h=q_h^{prior}-q_h^{post}\),

\[
\delta v_h=e_h-e_{h-1}.
\]

The perturbation measures the one-frame change in prior-posterior position
error. It has the correct units, pixels per frame, and no factor of ten is
required when it is passed to the simulator. Nevertheless, applying this
interval-displacement residual to the endpoint simulator velocity combines
two different temporal notions of velocity when an event occurred during the
incoming interval.

## Measured Velocity Discrepancy

For \(E=200\) validation episodes and \(O=3\) objects, define the per-object
finite-difference-to-endpoint discrepancy

\[
d_{e,o,h}
=
\left\|
(q^{GT}_{e,h,o}-q^{GT}_{e,h-1,o})
-v^{GT}_{e,h,o}
\right\|_2.
\]

The aggregate vector RMSE is

\[
\operatorname{RMSE}_{FD\rightarrow endpoint}(h)
=
\sqrt{
\frac{1}{EO}
\sum_{e,o}d_{e,o,h}^2
}.
\]

The affected-object fraction reported below is

\[
\frac{1}{EO}\sum_{e,o}
\mathbf 1[d_{e,o,h}>10^{-9}].
\]

This is an operational proxy for an incoming velocity-changing event, not a
direct event label. The injected-residual magnitude is

\[
\operatorname{RMSE}_{\delta v}(h)
=
\sqrt{
\frac{1}{EO}
\sum_{e,o}\|\delta v_{e,h,o}\|_2^2
}.
\]

| Anchor | GT interval vs endpoint RMSE | Affected objects | Injected \(\delta v\) RMSE |
| ---: | ---: | ---: | ---: |
| 11 | 1.055 px/frame | 15.0% | 0.344 px/frame |
| 15 | 1.074 px/frame | 16.2% | 0.601 px/frame |
| 20 | 0.870 px/frame | 14.7% | 1.109 px/frame |
| 25 | 1.210 px/frame | 16.2% | 1.880 px/frame |
| 30 | 1.033 px/frame | 17.3% | 2.304 px/frame |

At \(h=11\), 90 of the 600 object states have different interval-average and
endpoint velocities. These states occur in 61 of the 200 episodes, so the
episode-level affected fraction is 30.5%, not 15%.

| Anchor | Affected objects | Episodes with any affected object |
| ---: | ---: | ---: |
| 11 | 15.0% | 30.5% |
| 15 | 16.2% | 34.5% |
| 20 | 14.7% | 29.5% |
| 25 | 16.2% | 34.5% |
| 30 | 17.3% | 31.0% |

The two RMSE columns cannot be subtracted directly. They summarize different
vectors whose directions may be correlated. They show, respectively, the
temporal ambiguity of the finite-difference velocity proxy and the magnitude
of the velocity perturbation supplied to the simulator.

## State Stratification

The revised pipeline preserves the all-anchor result and assigns every
episode-anchor pair to:

1. `all`: every evaluated episode;
2. `free_flight`: no object collision or wall bounce occurred during the
   incoming interval \(h-1\rightarrow h\);
3. `collision_conditioned`: at least one object collision or wall bounce
   occurred during the incoming interval.

The exact simulator records object-collision and wall-bounce events at each
substep. This direct event record defines the primary stratum. The
discrepancy criterion

\[
\max_o d_{e,o,h}\leq \tau,\qquad \tau=10^{-6}\ \text{px/frame},
\]

is retained as a validation check and fallback. With exact float64
replay, free-flight differences are at numerical precision.

Direct event logging gives the following primary episode strata. The event
classification is slightly broader than the finite-difference proxy because a
real substep event can occur even when its interval-average and endpoint
velocities happen to agree within tolerance.

| Anchor | Free-flight episodes | Collision-conditioned episodes | Conditioned fraction | Event/proxy agreement |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 134 | 66 | 33.0% | 97.5% |
| 15 | 126 | 74 | 37.0% | 97.5% |
| 20 | 131 | 69 | 34.5% | 95.0% |
| 25 | 125 | 75 | 37.5% | 97.0% |
| 30 | 131 | 69 | 34.5% | 96.5% |

Because the objects interact, the mask must be episode-anchor-level. If any
object is event-affected, the complete episode-anchor pair belongs to the
collision-conditioned subset. Future collisions after \(h\) must not be
filtered because their amplification is part of the phenomenon being tested.

For subset \(s\), the simulator position MSE is

\[
\operatorname{MSE}^{s}_{sim}(h)
=
\frac{
\sum_e m^s_{e,h}
\sum_{\ell,o}
\|\tilde q_{e,h+\ell,o}-q^{GT}_{e,h+\ell,o}\|_2^2
}{
LO\sum_e m^s_{e,h}
}.
\]

The learned-prior MSE and frame MSE must be recomputed using the identical
mask before any learned/simulator error ratio is calculated.

## Momentum-Only Intervention

Add a separate `momentum_only` mode:

\[
\tilde q_h=q_h^{GT},
\]

\[
\delta p_h=m_h\delta v_h,
\qquad
\tilde p_h=p_h^{GT}+\delta p_h,
\]

\[
\tilde v_h=\frac{\tilde p_h}{m_h}.
\]

All BALLS_INTERACTION masses are one, so this reduces numerically to

\[
\tilde q_h=q_h^{GT},
\qquad
\tilde v_h=v_h^{GT}+\delta v_h.
\]

This mode isolates the velocity or momentum component from the position
component. It must be reported for all three state subsets alongside
`position_only` and `position_velocity`.

## Correlation Diagnostics

For relative timestep \(\tau\), define position-error curves

\[
p^L_{e,h}(\tau)
=
\frac{1}{O}\sum_o
\|q^L_{e,h+\tau,o}-q^{GT}_{e,h+\tau,o}\|_2^2,
\]

and \(p^S_{e,h}(\tau)\) analogously for the perturbed simulator.

Define normalized frame-error curves

\[
f^L_{e,h}(\tau)
=
\frac{1}{HWC}\sum_{x,y,c}
\left(
\frac{I^L_{e,h+\tau,x,y,c}-I^{GT}_{e,h+\tau,x,y,c}}{255}
\right)^2,
\]

and \(f^S_{e,h}(\tau)\) analogously.

For every cell, perturbation source, mode, anchor, and state subset, report the
following separately for position and frame error:

### Episode-score correlation

Average each error curve over the common window and correlate across selected
episodes:

\[
P^L_{e,h}=\frac{1}{L}\sum_\tau p^L_{e,h}(\tau),
\qquad
\rho_{episode}^{pos}(h)
=
\operatorname{corr}_e(P^L_{e,h},P^S_{e,h}).
\]

Use the corresponding \(F^L_{e,h}\) and \(F^S_{e,h}\) for frame error.

### Mean within-episode temporal correlation

\[
\rho_{within}^{pos}(h)
=
\frac{1}{|s|}
\sum_{e\in s}
\operatorname{corr}_\tau
\left(p^L_{e,h}(\tau),p^S_{e,h}(\tau)\right).
\]

Report the number of finite per-episode correlations because constant curves
produce undefined Pearson correlations. Apply the same calculation to frame
errors.

### Population-mean curve correlation

\[
\bar p^L_h(\tau)
=
\frac{1}{|s|}\sum_{e\in s}p^L_{e,h}(\tau),
\]

\[
\rho_{population}^{pos}(h)
=
\operatorname{corr}_\tau
\left(\bar p^L_h(\tau),\bar p^S_h(\tau)\right).
\]

This is one correlation between two population-average curves. It is not an
average of per-timestep correlations. Apply the same calculation to frame
errors.

Also report direct learned-simulator trajectory RMSE:

\[
\operatorname{RMSE}_{L,S}^{pos}
=
\sqrt{
\frac{1}{|s|LO}
\sum_{e\in s,\tau,o}
\|q^L_{e,h+\tau,o}-q^S_{e,h+\tau,o}\|_2^2
},
\]

and normalized direct learned-simulator frame RMSE. Correlations compare two
error scores measured against ground truth; direct RMSE compares the learned
and simulated outputs themselves.

The existing unstratified position-velocity results are:

| Anchor | Episode-score correlation | Mean within-episode temporal correlation | Population-mean curve correlation | Direct learned-simulator RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 0.364 | 0.700 | 0.9986 | 21.11 px |
| 15 | 0.260 | 0.697 | 0.9995 | 21.49 px |
| 20 | 0.379 | 0.638 | 0.9974 | 21.86 px |
| 25 | 0.417 | 0.605 | 0.9939 | 22.29 px |
| 30 | 0.533 | 0.572 | 0.9958 | 22.32 px |

The revised pipeline generates the corresponding position and frame table for
every combination of:

- `position_only`, `momentum_only`, and `position_velocity`;
- `all`, `free_flight`, and `collision_conditioned`;
- anchors 11, 15, 20, 25, and 30.

## Implemented Outputs

The runner writes one raw row per episode, anchor, and perturbation mode. It
does not duplicate simulation arrays for different state subsets. It adds:

- `anchor_state_strata.csv`;
- a `momentum_only` directory under every anchor;
- event and finite-difference validation fields in the raw metrics CSV;
- initial masses and momenta in every simulated-state archive.

The summarizer adds:

- `perturbation_amplification_metrics_stratified.csv`;
- `perturbation_amplification_correlations.csv`;
- `perturbation_amplification_correlations.md`;
- `anchor_state_strata_summary.md`;
- `stratified/state_subset=<subset>/` metrics, correlations, and plots.

## Interpretation

The all-anchor analysis measures the practical error growth obtained under the
prior's own finite-difference state convention. The free-flight subset is the
cleanest estimate of local perturbation amplification because interval-average
and endpoint velocities agree. The collision-conditioned subset measures the
hard contact regime but must be interpreted with the velocity-definition
qualification above.

The position-only result is not affected by the velocity-definition mismatch.
The momentum-only result isolates the ambiguous component. Comparing
position-only, momentum-only, and position-velocity across both strata reveals
whether aggregate agreement is driven by position error, velocity error,
contact sensitivity, or their interaction.

## First-Step Residual-Scaling Experiments

The residual-scaling study asks how forecast error would evolve if the initial
prior error were reduced while keeping the subsequent dynamics unchanged. It
uses the fixed scale set

\[
\alpha\in
\left\{
0,\frac{1}{32},\frac{1}{16},\frac{1}{8},
\frac{1}{4},\frac{1}{2},\frac{3}{4},1
\right\}.
\]

With a conditioning window of 10 frames, the intervention is applied at array
index \(h=10\), which is the first forecasted state and corresponds to frame 11
under one-based frame numbering. Every experiment then evaluates the same 90
states, from indices 10 through 99.

### Scaled Simulator Residual

For each validation episode, let the first-step posterior residual be

\[
\delta q_h=q_h^{prior}-q_h^{post},\qquad
\delta v_h=v_h^{prior}-v_h^{post}.
\]

The simulator is initialized with a scaled residual:

\[
\tilde q_h=q_h^{GT}+\alpha\delta q_h,\qquad
\tilde v_h=v_h^{GT}+\alpha\delta v_h.
\]

The `position_only`, `momentum_only`, and `position_velocity` modes scale only
the quantities perturbed by that mode. At \(\alpha=0\), every mode must reduce
to exact oracle replay; this is enforced as a hard numerical gate. This branch
measures physical amplification of one initial perturbation because the true
simulator introduces no learned transition error afterward.

### Direct Intervention On G

The second branch modifies G's first predicted position directly:

\[
q_h^{corrected}
=q_h^{post}+\alpha\left(q_h^{prior}-q_h^{post}\right).
\]

The corrected state is appended to the transformer's generated history before
the remaining states are sampled. Consequently, all later predictions depend
on the corrected trajectory history. The conditioning history and model
parameters remain identical across scales.

At \(\alpha=0\), G is reset to the posterior state at the first forecast step,
but it can introduce fresh transition errors on every later step. At
\(\alpha=1\), the intervention is the unmodified G rollout. Comparing this
branch against the scaled simulator branch separates:

- amplification caused by the physical system after a fixed initial error;
- error caused by recurrent application of the learned transition model;
- history-dependent responses of G's transformer.

The implementation verifies the interpolation identity at the intervention
state and verifies that every scale receives bit-identical conditioning
latents.

An additional `every_step` schedule applies the same correction at every
forecast state:

\[
q_t^{corrected}
=q_t^{post}+\alpha\left(q_t^{prior}-q_t^{post}\right),
\qquad t=10,\ldots,99.
\]

Each corrected position is appended to the transformer history before the
next prior prediction. Therefore, \(\alpha=0\) is posterior position forcing
throughout the forecast, while \(\alpha=1\) remains the autonomous G rollout.
This schedule measures how G behaves when its newly introduced position error
is reduced recurrently rather than only at the first forecast state.

The reported aggregate comparison excludes validation episodes 194 and 195.
Episode 195 contains a non-reproducible posterior-position explosion during
the direct rerun, and episode 194 is the second-largest conditioning/alignment
outlier. Their raw records remain available; the exclusion is stored in the
summary metadata and reference archive.

### Metrics And Visualizations

Both branches are evaluated against the same ground-truth episodes using
position MSE and normalized frame MSE. The summary also reports:

- paired bootstrap confidence intervals across episodes;
- persistent time to 90% of the empirical saturation ceiling;
- error ratios between direct G intervention and simulator amplification;
- local log-log scaling exponents with respect to \(\alpha\);
- the incoming free-flight/collision strata and future-contact timing strata.

The principal plots compare response curves over rollout time, response versus
\(\alpha\) at selected times, local scaling exponents, and the direct-G to
simulator error ratio. Optional MP4 dashboards show ground truth, perturbed
simulator output, and directly intervened G output for representative episodes
and scales.
