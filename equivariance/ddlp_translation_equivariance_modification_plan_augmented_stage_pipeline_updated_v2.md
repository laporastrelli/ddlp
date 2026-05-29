# Modification Plan for Making Simplified DDLP Approximately or Exactly Translation Equivariant

## Scope and simplified experimental setting

This document summarizes architectural changes for a simplified DDLP-style model in which:

- depth is disabled;
- occupancy / transparency / object-on variables are disabled;
- scale is disabled or fixed to a constant patch scale;
- a patch-recentering layer is inserted after the object patch decoder;
- the target application is rendered 2D object-centric physical systems with static or simple background;
- the main desired coordinate is an image-plane object position latent suitable for downstream physics constraints.

The goal is not to claim that the original DDLP implementation is exactly translation equivariant. Rather, the goal is to identify which changes are needed so that a simplified DDLP-like architecture satisfies exact or approximate translation equivariance at the decoder, encoder/posterior, and dynamics-prior levels.

The original DDLP paper describes DLP particles as keypoint-based latent variables with position and visual features, DLPv2 as adding scale, depth, and transparency, DDLP as adding a particle tracking posterior, and PINT as a Transformer-based stochastic prior for particle dynamics. The official repository implements the corresponding modules in files such as `models.py`, `modules/modules.py`, `modules/dynamics_modules.py`, and `utils/util_func.py`.

---

## 0. Target equivariance properties

Let $\mathcal T_\delta$ denote a translation of the image by $\delta\in\mathbb R^2$. A simplified DDLP-style model should ideally satisfy three properties.

### Decoder equivariance

For latent particles $z_i=(q_i,c_i)$, where $q_i\in\mathbb R^2$ is position and $c_i$ is appearance/content,

$$
G_\theta(\{q_i+\delta,c_i\}_{i=1}^K)
=
\mathcal T_\delta G_\theta(\{q_i,c_i\}_{i=1}^K),
$$

up to boundary effects and interpolation artifacts.

### Encoder/posterior equivariance

For the position branch,

$$
E_q(\mathcal T_\delta X_{1:T})
=
E_q(X_{1:T})+\delta,
$$

up to object permutation, boundary effects, hard selection discontinuities, and finite-grid interpolation.

For appearance/content,

$$
E_c(\mathcal T_\delta X_{1:T})
\approx
E_c(X_{1:T}),
$$

meaning that content should be invariant to global translation when crops are expressed in canonical local coordinates.

### Position dynamics equivariance

For the position prior,

$$
p_\psi(q_{t+1}+\delta\mid q_{1:t}+\delta)
=
p_\psi(q_{t+1}\mid q_{1:t}).
$$

Equivalently, if the prior predicts a displacement,

$$
q_{t+1}=q_t+\Delta_\psi(q_{1:t}),
$$

then

$$
\Delta_\psi(q_{1:t}+\delta)=\Delta_\psi(q_{1:t}).
$$

This requires the dynamics model to depend on relative positions, velocities, and inter-particle relations, not absolute image coordinates.

---

## 1. Latent particle definition and global simplification

### Current implementation

In the original DLPv2/DDLP formulation, a foreground latent particle is not only a position variable. It is a typed collection of variables

$$
z_{i,t}
=
\left(
z^{\mathrm{pos}}_{i,t},
z^{\mathrm{scale}}_{i,t},
z^{\mathrm{depth}}_{i,t},
z^{\mathrm{obj\_on}}_{i,t},
z^{\mathrm{feat}}_{i,t}
\right),
$$

where:

- $z^{\mathrm{pos}}_{i,t}\in\mathbb R^2$ is the image-plane keypoint / particle position;
- $z^{\mathrm{scale}}_{i,t}$ controls the spatial extent of the object patch or crop;
- $z^{\mathrm{depth}}_{i,t}$ contributes to soft depth-based compositing;
- $z^{\mathrm{obj\_on}}_{i,t}$ or the transparency/object-on variable gates whether the particle is visible;
- $z^{\mathrm{feat}}_{i,t}$ is the visual feature code decoded into a local object patch.

Implementation-wise, this structure appears in several locations of the official DDLP codebase:

- `models.py`, especially the foreground model and `FgDLP.encode_all`, where the posterior returns position, offset, scale, depth, object-on, and feature variables;
- `modules/modules.py`, especially `ParticleAttributeEncoder`, which contains heads such as `x_head`, `y_head`, `scale_xy_head`, `obj_on_head`, and `depth_head`;
- `modules/modules.py`, especially `ParticleFeaturesEncoder`, which encodes visual object features after cropping around the inferred particle;
- `models.py`, in object decoding and compositing functions such as `get_objects_alpha_rgb`, `get_objects_alpha_rgb_with_depth`, `decode_objects`, and `decode_all`;
- `modules/dynamics_modules.py`, especially `DynamicsDLP`, `ParticleFeatureProjection`, and output heads that project and predict multiple particle attributes in the PINT prior.

Thus, in the current implementation, the model has several time-varying channels that can affect the rendered object appearance and placement. A simplified mathematical abstraction of the current foreground decoding path is

$$
\hat X_t
=
G_\theta
\left(
\{z^{\mathrm{pos}}_{i,t},
z^{\mathrm{scale}}_{i,t},
z^{\mathrm{depth}}_{i,t},
z^{\mathrm{obj\_on}}_{i,t},
z^{\mathrm{feat}}_{i,t}\}_{i=1}^K,
z^{\mathrm{bg}}_t
\right).
$$

The position variable is therefore not the only mechanism through which the model can explain changes in object appearance and object support across frames.

### Equivariance issue

The desired simplified translation action is

$$
q_{i,t}\mapsto q_{i,t}+\delta,
\qquad
c_i\mapsto c_i,
\qquad
b\mapsto b.
$$

A clean translation-equivariant object model should satisfy

$$
G_\theta(\{q_{i,t}+\delta,c_i\}_{i=1}^K,b)
=
\mathcal T_\delta
G_\theta(\{q_{i,t},c_i\}_{i=1}^K,b).
$$

However, when the particle contains scale, depth, object-on, and framewise features, the rendering map has additional degrees of freedom:

$$
G_\theta
\left(
q_{i,t},
s_{i,t},
d_{i,t},
o_{i,t},
c_{i,t}
\right).
$$

Even if the decoder is geometrically equivariant with respect to $q_{i,t}$, the full model is not forced to encode object translation exclusively through $q_{i,t}$. A small position error can be compensated by:

- shifting the object content inside the local decoded patch;
- changing scale $s_{i,t}$;
- changing alpha/object-on $o_{i,t}$;
- changing depth or depth-based importance weights;
- changing framewise appearance features $c_{i,t}$;
- changing the background reconstruction.

Therefore, the issue is not only whether the decoder is equivariant with respect to $q$. The issue is whether the latent parameterization makes $q$ the unique or dominant time-varying geometric variable. Without this restriction, approximate translation equivariance of the position channel does not guarantee that the learned position is semantically meaningful.

### Desired modification

For the simplified rendered-physics setting, use the reduced latent particle

$$
z_{i,t}=(q_{i,t},c_i),
$$

or, if features are first inferred per frame and then aggregated,

$$
z_{i,t}=(q_{i,t},c_{i,t}),
\qquad
c_{i,t}\approx c_i.
$$

The nuisance variables are fixed or removed:

$$
z^{\mathrm{scale}}_{i,t}=S_0,
\qquad
z^{\mathrm{depth}}_{i,t}=0,
\qquad
z^{\mathrm{obj\_on}}_{i,t}=1.
$$

The simplified rendering map becomes

$$
\hat X_t
=
G_\theta(q_{1:K,t},c_{1:K},b),
$$

where $q_{1:K,t}$ is the only time-varying object-position variable. This does not by itself prove position identifiability, but it removes major leakage channels that make the position variable non-essential.

Code-level changes include modifying or bypassing:

- `ParticleAttributeEncoder` heads for `scale_xy_head`, `obj_on_head`, and `depth_head`;
- posterior outputs such as `mu_scale`, `logvar_scale`, `obj_on_a`, `obj_on_b`, `mu_depth`, and `logvar_depth`;
- the corresponding reparameterization paths inside `FgDLP.encode_all`;
- the KL terms for scale, object-on, and depth in the training objective;
- `get_objects_alpha_rgb_with_depth` and depth/object-on-based compositing;
- PINT projections and output heads for scale, depth, object-on, framewise features, and background features when predicting the position prior.

### Ranked solution

1. **Most effective: remove scale, depth, and object-on from the computational graph.**

   This is the cleanest architectural change. The model class becomes closer to the assumed rendered physical-system generator, where objects are fixed-size, visible, and rendered without depth ordering or transparency changes. It solves the equivariance issue by removing time-varying non-position factors that can absorb spatial motion. It is also the cleanest option for proofs because the hypothesis space is reduced to

   $$
   z_{i,t}=(q_{i,t},c_i).
   $$

2. **Second best: keep dummy tensors but set them to constants and zero their KL weights.**

   This can be easier if the current code expects scale/depth/object-on tensors to exist. One can set

   $$
   s_{i,t}=S_0,\qquad d_{i,t}=0,\qquad o_{i,t}=1
   $$

   at every forward pass. This mostly solves the problem, but it is less clean because unused branches may still accidentally influence tensor shapes, decoder paths, logging, or prior outputs.

3. **Third best: keep the branches and regularize them to constants.**

   This is weaker because the model can still exploit them during training. For example,

   $$
   \mathcal L_{\mathrm{const}}
   =
   \sum_{i,t}
   \|s_{i,t}-S_0\|^2
   +
   \|d_{i,t}\|^2
   +
   \|o_{i,t}-1\|^2
   $$

   may reduce leakage, but does not remove it. The equivariance claim remains empirical and approximate.

4. **Least effective: keep the original full particle parameterization.**

   This preserves standard DDLP flexibility but weakens any claim that $q_{i,t}$ is the unique translation coordinate. It is unsuitable for a clean translational-equivariance theorem in the simplified physical setting.

---

## 2. Keypoint proposal / image-conditioned position prior

### Current implementation

The current DLP/DLPv2 proposal mechanism is patch-wise. The image is divided into a fixed grid of patches. Each patch is processed by a neural keypoint encoder, and spatial softmax is used to convert learned heatmaps into local keypoint coordinates.

Relevant code components:

- `modules/modules.py`: `ImagePatcher`, which extracts fixed-grid image patches and stores their global patch locations;
- `modules/modules.py`: `VariationalKeyPointPatchEncoder`, which calls the patcher, applies the keypoint CNN, and converts local keypoints to global coordinates;
- `modules/modules.py`: `KeyPointCNNOriginal`, which produces the heatmap or feature map for each patch;
- `modules/modules.py`: `AlternativeSpatialSoftmaxKP`, which applies the spatial-softmax keypoint operator;
- `models.py`: `FgDLP.encode_prior`, which calls the patch-wise encoder and applies filtering/top-$K$ operations;
- `models.py`: `ParticleFilterMixer`, used when `filtering_heuristic == 'none'`;
- filtering heuristics such as variance, distance from patch center, random selection, or no filtering.

Mathematically, for a patch $m$ with fixed origin $a_m$, let

$$
P_m(X_t)
$$

denote the patch extracted from frame $X_t$. The proposal pathway can be abstracted as

$$
P_m(X_t)
\mapsto
h_m
=
\operatorname{CNN}_\theta(P_m(X_t))
\mapsto
\rho_m(u)
=
\operatorname{softmax}(h_m)(u),
$$

and

$$
\mu_m
=
\sum_{u\in\Omega_{\mathrm{patch}}}
u\,\rho_m(u).
$$

The local coordinate $\mu_m$ is then converted to a global keypoint by adding the fixed patch origin:

$$
p_{m,t}=a_m+S_{\mathrm{patch}}\mu_m.
$$

Therefore, the current proposal module is not merely a softmax operation. The softmax is deterministic, but the heatmap on which it acts is produced by a neural CNN. The global coordinate also depends explicitly on the fixed patch-grid origin $a_m$.

### Equivariance issue

For exact translation equivariance, one would like

$$
\operatorname{Proposal}(\mathcal T_\delta X)
=
\operatorname{Proposal}(X)+\delta.
$$

The fixed patch-grid proposal mechanism does not generally satisfy this. A global translation changes which patch contains a given object. If the object crosses a patch boundary, then it is processed by a different local coordinate frame. Formally,

$$
P_m(\mathcal T_\delta X)
\neq
\mathcal T_\delta P_m(X)
$$

in general, because the patch extraction operator is tied to a fixed image grid rather than to the object. Consequently,

$$
a_m+S_{\mathrm{patch}}\mu_m(P_m(\mathcal T_\delta X))
$$

does not necessarily equal

$$
a_m+S_{\mathrm{patch}}\mu_m(P_m(X))+\delta.
$$

The top-$K$ or filtering stage creates an additional discontinuity. A small translation can change the proposal variance, distance-to-center score, or selected proposal index. Thus, the current proposal prior is at best piecewise approximately equivariant for small translations that keep the object inside the same patch and do not change the selected proposal.

### Desired modification

The desired proposal map should be built from translation-equivariant image processing and a coordinate extractor whose transformation law is known.

The strongest replacement is a fully convolutional heatmap detector:

$$
h_i^X(x)
=
\operatorname{CNN}_\theta(X)(x),
$$

where the CNN is translation equivariant:

$$
h_i^{\mathcal T_\delta X}(x)=h_i^X(x-\delta).
$$

Then define

$$
\rho_i^X(x)
=
\frac{\exp(h_i^X(x))}
{\sum_y \exp(h_i^X(y))}
$$

and

$$
q_i(X)
=
\sum_x x\,\rho_i^X(x).
$$

In the continuous/no-boundary idealization, this gives

$$
q_i(\mathcal T_\delta X)=q_i(X)+\delta.
$$

A mask-to-centroid proposal has the same property. If

$$
m_i^{\mathcal T_\delta X}(x)=m_i^X(x-\delta),
$$

then

$$
q_i(X)=
\frac{\sum_x x\,m_i^X(x)}
{\sum_x m_i^X(x)+\varepsilon}
$$

satisfies

$$
q_i(\mathcal T_\delta X)=q_i(X)+\delta
$$

up to finite-grid and boundary effects.

### Ranked solution

1. **Most effective: replace the patch-wise proposal with a fully convolutional heatmap or mask-to-centroid detector.**

   This removes the fixed patch-grid origin $a_m$ and provides a direct mathematical route to proposal equivariance. The solution is exact in the continuous/no-boundary setting and approximate in finite images because of padding, interpolation, and boundary effects.

2. **Second best: keep dense proposal candidates but replace hard top-$K$ with soft equivariant assignment.**

   Let

   $$
   \mathcal P_t=\{p_{j,t}\}_{j=1}^M
   $$

   be a dense proposal set. Instead of hard-selecting proposals, construct track-conditioned anchors

   $$
   a_{i,t}
   =
   \sum_j \pi_{ij,t}p_{j,t},
   $$

   where

   $$
   \pi_{ij,t}
   \propto
   \exp
   \left(
   -\frac{\|p_{j,t}-\mu^\psi_{i,t}\|^2}{2\sigma_q^2}
   +
   \operatorname{sim}(r_{i,t-1},\operatorname{Crop}(X_t,p_{j,t}))
   \right).
   $$

   If proposal locations transform approximately equivariantly and the weights depend only on relative distances and translation-invariant appearance similarities, then $a_{i,t}$ also transforms approximately equivariantly. This does not fully remove patch-grid effects, but it removes hard selection discontinuities.

3. **Third best: keep patch-wise proposals but use overlapping patches and soft aggregation.**

   Overlap reduces boundary discontinuities. Soft aggregation reduces abrupt slot/proposal changes. However, the proposal remains tied to the patch grid, so the result is only approximate and not theorem-clean.

4. **Least effective: keep the current patch-wise proposal and top-$K$ filtering.**

   This is closest to standard DDLP and may work empirically when translations are small and objects remain in their patch cells. It does not support a strong translational-equivariance proof.

---

## 3. Tracking posterior and posterior offset encoder

### Current implementation

The current DDLP-style posterior does not simply output positions directly. It uses anchors and local refinement. A simplified abstraction is

$$
q_{i,t}
=
z^{\mathrm{base}}_{i,t}+\Delta q_{i,t}.
$$

Here $z^{\mathrm{base}}_{i,t}$ is a keypoint anchor obtained either from the image-conditioned proposal mechanism or from a tracking/prior-related anchor. The offset $\Delta q_{i,t}$ is predicted from local visual information.

Relevant code components:

- `models.py`: `FgDLP.encode_all`, which orchestrates keypoint proposal, posterior refinement, feature extraction, and reparameterization;
- `modules/modules.py`: `ParticleAttributeEncoder`, which receives image crops around base keypoints and predicts offset statistics;
- `modules/modules.py`: `ParticleAttributeEncoder.forward`, where the image is cropped around keypoints using `spatial_transform` and where previous objects can be used to generate correlation maps;
- `utils/util_func.py`: `spatial_transform`, used for STN-style cropping;
- `modules/modules.py`: `generate_correlation_maps`, used to compare current crops with previous object crops;
- heads such as `x_head`, `y_head`, `scale_xy_head`, `obj_on_head`, and `depth_head`;
- optional encoder attention and absolute keypoint positional embedding.

In the code-level abstraction, the posterior refinement has the form

$$
\mu_{\mathrm{tot}}
=
z_{\mathrm{base}}+\mu_{\mathrm{offset}},
$$

where $\mu_{\mathrm{offset}}$ comes from the attribute encoder. In the full model, the same attribute encoder may also produce scale, depth, and object-on statistics. If encoder attention is enabled, the particle representation may be augmented with absolute keypoint positional encodings.

### Equivariance issue

A posterior of the form

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1})
$$

is translation equivariant only if:

1. the anchor is equivariant:

   $$
   a_{i,t}(\mathcal T_\delta X_{1:t})
   =
   a_{i,t}(X_{1:t})+\delta;
   $$

2. the crop is covariant:

   $$
   C(\mathcal T_\delta X_t,a_{i,t}+\delta)
   =
   C(X_t,a_{i,t});
   $$

3. the reference features are invariant:

   $$
   R_{i,t-1}(\mathcal T_\delta X_{1:t-1})
   =
   R_{i,t-1}(X_{1:t-1});
   $$

4. the offset network receives no absolute coordinate input.

The current implementation does not guarantee all of these. The anchor can come from the patch-wise proposal, which is not exactly equivariant. The offset module may receive absolute keypoint positional embeddings if encoder attention is enabled. Scale, depth, and object-on heads can provide additional non-position paths for explaining local appearance changes.

There is also a temporal tracking issue. Crop covariance,

$$
C(\mathcal T_\delta X,q+\delta)(u)=C(X,q)(u),
$$

is a spatial property for the same image under global translation. It does not guarantee that cropping two different frames at the same position will contain the same object if the object has moved far. A local-offset posterior requires a good anchor. If

$$
\|q^\star_{i,t}-a_{i,t}\|
>
r_{\mathrm{crop}}-r_{\mathrm{object}},
$$

then the object may not be inside the crop, and no equivariance property of the crop can recover it.

### Desired modification

Use the anchor-based posterior

$$
q_{i,t}
=
a_{i,t}
+
\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}),
$$

where:

- $a_{i,t}$ is an equivariant anchor;
- $C(X_t,a_{i,t})$ is a fixed-scale canonical crop;
- $R_{i,t-1}$ is a previous-frame template, local crop, memory vector, or correlation feature expressed in canonical coordinates;
- $\Delta_\phi$ predicts a local offset and sees no absolute position input.

The best anchor is produced by combining current-frame proposals with a dynamics-predicted track location:

$$
\mu^\psi_{i,t}
=
q_{i,t-1}
+
f_\psi(q_{1:K,t-1},q_{1:K,t-2}),
$$

then assigning proposals to tracks by soft assignment:

$$
a_{i,t}
=
\sum_j \pi_{ij,t}p_{j,t}.
$$

A small-motion alternative is

$$
a_{i,t}=q_{i,t-1},
$$

but this requires the object to remain within the crop search radius between frames.

The position-offset path should be stripped of absolute-coordinate leakage:

- fixed crop scale $S_0$;
- no scale/depth/object-on heads;
- no absolute keypoint positional embeddings in the position-offset path;
- local crops/correlation maps only;
- covariance predicted from local information only.

### Ranked solution

1. **Most effective: equivariant anchor + soft assignment + local offset.**

   Use a proposal set $\mathcal P_t$, a dynamics-predicted location $\mu^\psi_{i,t}$, and a differentiable assignment matrix $A_t$ to form

   $$
   a_{i,t}=\sum_j A_{ij,t}p_{j,t}.
   $$

   Then refine:

   $$
   q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}).
   $$

   This solves the core issue by separating current-frame detection from identity-conditioned tracking and using an anchor that can be made approximately equivariant.

2. **Second best: previous-position anchor with local offset.**

   Use

   $$
   q_{i,t}
   =
   q_{i,t-1}
   +
   \Delta_\phi(C(X_t,q_{i,t-1}),C(X_{t-1},q_{i,t-1})).
   $$

   This is cleanly equivariant under bounded motion and crop covariance. It fails when the object moves outside the search window.

3. **Third best: keep DDLP-native tracking but remove absolute-coordinate leakage.**

   Keep the existing cross-correlation/crop-based refinement, but disable scale/depth/object-on heads, fix scale, remove absolute positional embeddings, and ensure the offset head receives only local crops or local correlation maps.

4. **Least effective: keep the current posterior with full attribute heads and absolute positional embeddings.**

   This preserves standard DDLP flexibility but gives the weakest translational-equivariance claim.

---

## 4. Crop operator and STN implementation

### Current implementation

DDLP uses spatial transformer operations for both cropping around keypoints and placing decoded object patches back onto the image canvas.

Relevant code components:

- `utils/util_func.py`: `spatial_transform`, the central STN-style operation;
- `modules/modules.py`: calls to `spatial_transform` inside `ParticleAttributeEncoder` for object crops;
- `models.py`: `translate_patches`, which places decoded object patches on the canvas;
- `models.py`: `decode_objects` and `decode_all`, which combine object decoding and spatial placement.

The ideal crop operator can be written as

$$
C(X,q)(u)
=
X(q+S_0u),
\qquad
u\in[-1,1]^2,
$$

where $S_0$ is a fixed crop scale. The implementation approximates this continuous operator by sampling a finite image grid with bilinear interpolation.

### Equivariance issue

The continuous fixed-scale crop satisfies

$$
C(\mathcal T_\delta X,q+\delta)(u)
=
C(X,q)(u).
$$

However, the implemented STN version is only approximately covariant because of:

- bilinear interpolation;
- finite pixel grids;
- padding behavior;
- boundary effects;
- non-integer translations;
- learned scale if scale is not disabled;
- absolute coordinate channels if they are concatenated downstream.

Furthermore, crop covariance is not temporal tracking. It only says that if the whole image and the crop center are translated together, the local crop remains the same. It does not guarantee that an object will remain inside the crop across two different frames.

### Desired modification

Use a fixed-scale STN crop with canonical local coordinates:

$$
C(X,q)=\operatorname{STNCrop}(X,q,S_0),
$$

where $S_0$ is fixed for all particles and times. The crop operator should be a function only of the image and the crop center:

$$
C=C(X,q),
$$

not

$$
C=C(X,q,s,d,o,\text{absolute coordinates}).
$$

The offset encoder should not receive $q$ or Fourier features of $q$ as an input. It should see only the canonical crop and local reference information.

### Ranked solution

1. **Most effective: fixed-scale canonical STN crop with no absolute coordinate channels.**

   This is exact in the continuous/no-boundary idealization and approximate in finite-grid implementation. It directly supports the proof

   $$
   C(\mathcal T_\delta X,q+\delta)=C(X,q).
   $$

2. **Second best: add explicit crop and offset equivariance losses.**

   Use translated augmentations and penalize

   $$
   \mathcal L_{\mathrm{crop\text{-}eq}}
   =
   \|C(\mathcal T_\delta X,q+\delta)-C(X,q)\|^2
   $$

   and

   $$
   \mathcal L_{\Delta\text{-}eq}
   =
   \|\Delta_\phi(C(\mathcal T_\delta X,q+\delta))
   -
   \Delta_\phi(C(X,q))\|^2.
   $$

   These losses stabilize approximate equivariance but do not replace architectural constraints.

3. **Third best: exact discrete crop for integer-pixel translations.**

   Restrict $\delta$ to integer-pixel translations and implement cropping/shifting by discrete indexing with circular or consistent padding. This gives exact equivariance for a discrete translation group, but is less compatible with continuous latent coordinates.

4. **Least effective: current STN crop with learned scale and absolute positional features.**

   This is flexible but provides no clean equivariance guarantee.

---

## 5. Object feature/content encoder

### Current implementation

After position refinement, DDLP crops the object around the inferred keypoint and encodes its visual features. These features are later decoded into local object patches.

Relevant code components:

- `modules/modules.py`: `ParticleFeaturesEncoder`;
- `models.py`: feature extraction logic inside `FgDLP.encode_all`;
- tensors such as `cropped_objects`, `z_features`, `mu_features`, and `logvar_features`;
- optional feature posterior heads;
- optional encoder attention.

In the full model, features can be frame-dependent:

$$
c_{i,t}=E_c(C(X_t,q_{i,t})).
$$

This is useful for general videos, but for rendered conservative systems with fixed object appearance, it can create a leakage channel.

### Equivariance issue

For translation invariance of content, one wants

$$
E_c(\mathcal T_\delta X_{1:T})=E_c(X_{1:T}).
$$

If content is extracted from canonical crops and positions transform equivariantly, then this can hold. However, if features are inferred independently per frame and unconstrained, then residual motion, patch miscentering, local crop shifts, or reconstruction errors can be absorbed into $c_{i,t}$. The decoder can then represent apparent motion through changing local patch content instead of through $q_{i,t}$.

This weakens both position identification and decoder-side translational equivariance, because $q_{i,t}$ is no longer the only variable carrying object motion.

### Desired modification

Use sequence-static content:

$$
c_i
=
\operatorname{Pool}_{t=1}^T
E_c(C(X_t,q_{i,t})).
$$

For example,

$$
c_i
=
\frac{1}{T}
\sum_{t=1}^T
E_c(C(X_t,q_{i,t})).
$$

Then decode each frame with the same object content:

$$
\hat X_t
=
G_\theta(q_{1:K,t},c_{1:K},b).
$$

If per-frame features are needed during training, constrain them by

$$
\mathcal L_{\mathrm{static\text{-}c}}
=
\sum_{i,t}
\|c_{i,t+1}-c_{i,t}\|^2.
$$

### Ranked solution

1. **Most effective: sequence-static content code with temporal pooling.**

   This directly enforces the intended data-generating assumption for rendered physical systems: objects move, but their appearance is static. If crops are translation covariant, then the pooled content is translation invariant.

2. **Second best: per-frame features with a strong temporal consistency penalty.**

   This preserves flexibility but reduces leakage:

   $$
   \mathcal L_{\mathrm{static\text{-}c}}
   =
   \sum_{i,t}
   \|c_{i,t+1}-c_{i,t}\|^2.
   $$

   The equivariance claim is approximate because the model can still use feature variation.

3. **Third best: stop-gradient or anchor content from early/context frames.**

   One can estimate $c_i$ from context or a temporally pooled reference and prevent future frames from modifying it freely. This can improve forecasting stability but may be brittle if the first crops are inaccurate.

4. **Least effective: unconstrained per-frame features.**

   This is closest to standard DDLP but leaves a major motion leakage channel.

---

## 6. Object decoder and patch recentering

### Current implementation

The DDLP object decoder maps object features to local RGBA patches, then places these patches on the full canvas using the particle position and scale. In the simplified setting, scale is fixed.

Relevant code components:

- `modules/modules.py`: `ObjectDecoderCNN`;
- `models.py`: `get_objects_alpha_rgb`;
- `models.py`: `get_objects_alpha_rgb_with_depth`;
- `models.py`: `translate_patches`;
- `models.py`: `decode_objects`;
- `models.py`: `decode_all`;
- `utils/util_func.py`: `spatial_transform`.

Mathematically, the object decoder produces a local patch

$$
\tilde g_i(u)
=
(\tilde \alpha_i(u),\tilde r_i(u)),
\qquad
u\in\Omega_{\mathrm{loc}}.
$$

The spatial transformer places the local patch at position $q_i$:

$$
W_{q_i,S_0}[\tilde g_i](x)
=
\tilde g_i(S_0^{-1}(x-q_i)).
$$

### Equivariance issue

There is a translation gauge between global position and local patch content:

$$
W_{q+S_0\mu,S_0}[g(\cdot+\mu)](x)
=
W_{q,S_0}[g](x).
$$

Therefore, even if the rendered image is correct, the learned $q$ does not necessarily coincide with the object centroid or semantic position. The object decoder can shift the local alpha/RGB patch inside the canonical patch and compensate by shifting the global position.

This is not a failure of translation equivariance alone. It is a failure of position identifiability inside a translation-equivariant rendering family.

### Desired modification

Insert a patch-recentering layer after the object decoder and before STN placement. Let

$$
\mu_i
=
\frac{\sum_u u\,\tilde\alpha_i(u)}
{\sum_u\tilde\alpha_i(u)+\varepsilon}.
$$

Define the recentered patch

$$
g_i^{\mathrm{can}}(u)
=
\tilde g_i(u+\mu_i),
$$

and corrected position

$$
q_i^{\mathrm{can}}
=
q_i+S_0\mu_i.
$$

Render with

$$
W_{q_i^{\mathrm{can}},S_0}[g_i^{\mathrm{can}}].
$$

In the continuous idealization,

$$
W_{q_i^{\mathrm{can}},S_0}[g_i^{\mathrm{can}}]
=
W_{q_i,S_0}[\tilde g_i],
$$

so the rendered image is preserved. But the local alpha centroid becomes zero, so the corrected position equals the centroid of the decoded raw alpha footprint.

### Ranked solution

1. **Most effective: architectural recentering layer plus fixed scale.**

   This removes the local position/content translation gauge by construction. It is the strongest decoder-side change for making $q_i$ a meaningful translation coordinate.

2. **Second best: centroid penalty.**

   Penalize

   $$
   \mathcal L_{\mathrm{centroid}}
   =
   \sum_i\|\mu_i\|^2.
   $$

   This encourages centered patches but does not guarantee them.

3. **Third best: restrict object decoder support and symmetry.**

   One can use compact, radially regularized masks or template priors to discourage off-center patches. This helps but is weaker than exact recentering.

4. **Least effective: no recentering.**

   The translation gauge remains, so $q_i$ can drift relative to the object center.

---

## 7. Compositing and foreground rendering

### Current implementation

The full DDLP/DLPv2 decoder composites object patches using alpha, depth, and transparency/object-on variables. In simplified notation, the model constructs object alpha/RGB patches, optionally gates them by object-on/transparency, computes depth-based importance weights, and combines them with the background.

Relevant code components:

- `models.py`: `get_objects_alpha_rgb`;
- `models.py`: `get_objects_alpha_rgb_with_depth`;
- `models.py`: `decode_objects`;
- `models.py`: `decode_all`.

The current full model can use depth-dependent importance maps and object-on gates. This is useful for occlusions and general videos, but it gives additional non-position channels for changing rendered object support.

### Equivariance issue

A compositing rule $\mathcal C$ should satisfy

$$
\mathcal C(\{\mathcal T_\delta O_i\}_i)
=
\mathcal T_\delta
\mathcal C(\{O_i\}_i).
$$

Depth/object-on compositing may still be translation equivariant if all weights are shifted consistently. However, learned depth and object-on variables create leakage channels and can introduce discontinuities in object support. In a simplified rendered physical dataset with no true depth ordering or visibility changes, these variables are unnecessary and can weaken the interpretation of $q_i$.

If depth or object-on varies with absolute image position or with framewise appearance features, the full foreground renderer may no longer be cleanly equivariant with respect to $q_i$ alone.

### Desired modification

Disable depth and object-on/transparency and use translation-covariant alpha compositing. For separated objects, use additive premultiplied alpha compositing:

$$
F_t(x)
=
\sum_i
W_{q_{i,t},S_0}[\alpha_i r_i](x).
$$

Equivalently,

$$
F_t(x)
=
\sum_i
\alpha_i(x-q_{i,t})r_i(x-q_{i,t}).
$$

If overlaps occur, use a deterministic shared compositing rule independent of absolute image location.

### Ranked solution

1. **Most effective: assume object separation and use additive premultiplied alpha compositing.**

   This is exact in the continuous/no-boundary idealization and removes depth/object-on leakage.

2. **Second best: deterministic shared alpha-over compositing with fixed identity order.**

   This is translation equivariant if the same order is used everywhere, but it can break permutation equivariance for identical objects.

3. **Third best: translation-covariant soft alpha compositing without depth.**

   This handles mild overlap while avoiding learned depth. It is still cleaner than depth-based importance.

4. **Least effective: retain learned depth/importance compositing.**

   This preserves flexibility but weakens the simplified equivariance and position-identification story.

---

## 8. Background model

### Current implementation

The full DDLP model includes a background branch and background latent features. The background decoder reconstructs the background, while the foreground object masks and alpha maps are composited with it.

Relevant components:

- background encoder/decoder code in `models.py`;
- background latent features used by the full model and the dynamics module;
- background reconstruction path in `decode_all`;
- background mask derived from foreground compositing.

Mathematically, the decoder may be written as

$$
\hat X_t(x)
=
F_t(x)+M_{\mathrm{bg},t}(x)B_t(x),
$$

where $F_t$ is foreground and $B_t$ is background.

### Equivariance issue

There are two different equivariance notions:

1. **Foreground-only translation equivariance with fixed camera/background:**

   $$
   G(b,\{q_i+\delta,c_i\})
   =
   B+\mathcal T_\delta F(\{q_i,c_i\}).
   $$

   Here the background remains fixed.

2. **Full-image translation equivariance:**

   $$
   G(E(\mathcal T_\delta X))
   =
   \mathcal T_\delta G(E(X)).
   $$

   Here the background must also translate.

For rendered physical systems with static or uniform backgrounds, the first notion is usually the relevant one. A learned background latent can create a leakage channel: the background encoder may encode foreground positions or object traces, especially if trained only by reconstruction.

Encoding the background from the first frame and using it for all frames enforces temporal constancy but does not prevent foreground leakage, because the first frame contains objects.

### Desired modification

Use a fixed or highly restricted background. The cleanest option is

$$
B(x)=b_0,
$$

where $b_0$ is a known or learned dataset-level color. If per-sequence background color varies but is spatially constant, use

$$
b=E_{\mathrm{bg}}(X_{1:T})\in\mathbb R^3,
\qquad
B_t(x)=b.
$$

If a spatial background is necessary, estimate it from masked sequence aggregation:

$$
z_{\mathrm{bg}}
=
E_{\mathrm{bg}}
\left(
\operatorname{Pool}_t[(1-M_t)\odot X_t]
\right),
$$

and decode the same background for all frames:

$$
B_t=D_{\mathrm{bg}}(z_{\mathrm{bg}}).
$$

### Ranked solution

1. **Most effective: remove the background encoder and use a fixed constant background.**

   This is exact for foreground-only translation equivariance and removes the strongest background leakage channel.

2. **Second best: broadcast per-sequence constant color.**

   This supports sequence variation while preventing spatial foreground information from being hidden in the background decoder.

3. **Third best: masked sequence-static background.**

   This is useful when the background is non-uniform but static. It should be combined with masks, low-dimensional background codes, background shuffling, and anti-leakage losses.

4. **Least effective: encode background from the first frame only.**

   This enforces temporal reuse but does not prevent object information from entering the background code.

---

## 9. PINT dynamics prior

### Current implementation

PINT is the DDLP temporal prior. It is implemented as a particle-time Transformer over latent particles. It receives sequences of latent attributes and predicts distributions over future latent attributes.

Relevant code components:

- `modules/dynamics_modules.py`: `DynamicsDLP`;
- `modules/dynamics_modules.py`: `ParticleFeatureProjection`;
- `modules/dynamics_modules.py`: `ParticleTransformer`;
- `modules/dynamics_modules.py`: `CausalSelfAttention`;
- `modules/dynamics_modules.py`: `SimpleRelativePositionalBias`;
- output heads for position, scale, object-on, depth, features, and background features.

A simplified attention logit has the form

$$
A_{i,t,j,s}
=
\frac{Q_{i,t}^\top K_{j,s}}{\sqrt d}
+
b_t(t-s)
+
b_p(i-j),
$$

where $b_t$ is temporal relative bias and $b_p$ is particle-index relative bias. The current projection can include all particle attributes:

$$
(q,s,d,o,c,b).
$$

### Equivariance issue

A generic Transformer or MLP over absolute positions does not guarantee

$$
\mu_\psi(q_{1:t}+\delta)
=
\mu_\psi(q_{1:t})+\delta.
$$

If the model receives absolute positions and predicts absolute next positions, it can learn location-dependent dynamics. Moreover, if position prediction attends to features, depth, scale, or background features, the position prior becomes entangled with non-position variables. This is unnecessary for translation-invariant physical systems and can weaken extrapolation.

The particle-index bias $b_p(i-j)$ is not a function of physical relative position $q_j-q_i$. It mainly affects permutation equivariance, but can indirectly harm tracking consistency for identical objects.

### Desired modification

The position prior should use relative coordinates and output displacements:

$$
v_{i,t}=q_{i,t}-q_{i,t-1},
$$

$$
\Delta q_{i,t+1}
=
f_\psi
\left(
v_{i,t},
\{q_{j,t}-q_{i,t},v_{j,t}-v_{i,t}\}_{j\neq i}
\right),
$$

$$
\mu_{i,t+1}=q_{i,t}+\Delta q_{i,t+1}.
$$

Because relative positions and velocities are invariant under $q\mapsto q+\delta$, the resulting mean satisfies

$$
\mu_\psi(q_{1:t}+\delta)
=
\mu_\psi(q_{1:t})+\delta.
$$

A Gaussian prior can then be defined as

$$
p_\psi(q_{t+1}\mid q_{1:t})
=
\mathcal N(
\mu_\psi(q_{1:t}),
\Sigma_\psi(\operatorname{rel}(q_{1:t}))
).
$$

A physics-specific alternative is a DEL transition prior:

$$
D_2L_{d,\psi}(q_{t-1},q_t)
+
D_1L_{d,\psi}(q_t,q_{t+1})
=
0.
$$

If $L_d$ is translation invariant and the implicit solution is locally unique, the transition map is translation equivariant.

### Ranked solution

1. **Most effective: replace PINT with a relative-coordinate displacement model.**

   This solves the translation-equivariance issue algebraically. The prior sees only relative information and outputs a displacement added to the current position.

2. **Second best: keep PINT architecture but feed only relative/invariant tokens and output displacements.**

   This preserves the expressive Transformer architecture while enforcing the correct transformation law. Remove non-position attributes from the position-prior path.

3. **Third best: use a translation-invariant DEL transition prior.**

   This is physically meaningful and can be exact if the learned discrete Lagrangian is translation invariant. It is more complex to optimize because the transition is implicit.

4. **Fourth best: retain PINT but remove particle-index bias, non-position attributes, and output displacement.**

   This is an intermediate engineering compromise. It improves equivariance but may still be approximate if absolute positions enter tokenization.

5. **Least effective: retain current all-attribute PINT and add equivariance losses.**

   Losses such as

   $$
   \mathcal L_{\mathrm{dyn\text{-}eq}}
   =
   \|\mu_\psi(q_{1:t}+\delta)-\mu_\psi(q_{1:t})-\delta\|^2
   $$

   can help, but do not architecturally enforce equivariance.

---

## 10. Particle-index bias and permutation equivariance

### Current implementation

The PINT attention block applies attention across particle-time tokens. A schematic logit is

$$
A_{i,t,j,s}
=
\frac{Q_{i,t}^\top K_{j,s}}{\sqrt d}
+
b_t(t-s)
+
b_p(i-j).
$$

Relevant code components:

- `modules/dynamics_modules.py`: `SimpleRelativePositionalBias`, which contains temporal and particle relative-position bias;
- `modules/dynamics_modules.py`: `CausalSelfAttention`, where attention logits are reshaped over particle and time axes and the temporal and particle biases are added.

The particle bias $b_p(i-j)$ is a learned table indexed by slot-index difference, not by physical relation.

### Equivariance issue

Spatial translation equivariance is not directly broken by $b_p(i-j)$, because slot indices do not change under

$$
q_i\mapsto q_i+\delta.
$$

However, permutation equivariance for identical objects is broken. A dynamics model for identical particles should satisfy

$$
F(\Pi q)=\Pi F(q)
$$

for any permutation $\Pi$. But under permutation,

$$
b_p(i-j)
\mapsto
b_p(\Pi(i)-\Pi(j)),
$$

which is not generally equal to $b_p(i-j)$. Thus the model can learn slot-index-specific interaction patterns.

This matters for position tracking because arbitrary slot conventions can create identity switches or slot-specific priors near crossings and close interactions. These effects indirectly reduce the quality of position trajectories used for physics guidance.

### Desired modification

Remove the particle-index bias or replace it with physical relation bias:

$$
b_{ij,t}
=
b_\theta(q_{j,t}-q_{i,t},v_{j,t}-v_{i,t}).
$$

This relation bias is translation invariant because

$$
(q_j+\delta)-(q_i+\delta)=q_j-q_i.
$$

It is also permutation equivariant if $b_\theta$ is shared across all pairs.

### Ranked solution

1. **Most effective: remove particle-index bias entirely.**

   Use only temporal bias:

   $$
   A_{i,t,j,s}
   =
   \frac{Q_{i,t}^\top K_{j,s}}{\sqrt d}
   +
   b_t(t-s).
   $$

   If all token functions are shared and no slot-specific embeddings are used, attention remains permutation equivariant.

2. **Second best: replace index bias with physical relation bias.**

   Use

   $$
   b_\theta(q_{j,s}-q_{i,t},v_{j,s}-v_{i,t}).
   $$

   This preserves interaction modeling while avoiding arbitrary slot-index effects.

3. **Third best: make $b_p$ constant.**

   If $b_p(i-j)$ is constant across particle pairs, it no longer distinguishes slots. This is equivalent to removing its informative content.

4. **Least effective: retain learned slot-index bias.**

   This may work empirically, but weakens symmetry claims for identical-object systems.

---

## 11. Object decoder independence from position

### Current implementation

The object decoder maps object feature vectors to local object patches. The relevant component is:

- `modules/modules.py`: `ObjectDecoderCNN`.

In standard DDLP-style decoding, the intended structure is

$$
D_\theta^{\mathrm{obj}}(c_i)=g_i,
$$

followed by spatial placement using the particle position:

$$
W_{q_i,S_i}[g_i].
$$

However, care is required because an implementation could optionally concatenate position or absolute coordinate information into the decoder input. Local canonical coordinates inside the patch are acceptable, but absolute image coordinates are not.

### Equivariance issue

For decoder equivariance, one wants

$$
D_\theta^{\mathrm{obj}}(c_i)
$$

to be independent of absolute position. If instead

$$
D_\theta^{\mathrm{obj}}(c_i,q_i)
$$

is used, then under translation

$$
q_i\mapsto q_i+\delta
$$

the decoded local patch itself may change:

$$
D_\theta^{\mathrm{obj}}(c_i,q_i+\delta)
\neq
D_\theta^{\mathrm{obj}}(c_i,q_i).
$$

Then

$$
W_{q_i+\delta,S_0}[D_\theta(c_i,q_i+\delta)]
$$

is not necessarily equal to

$$
\mathcal T_\delta W_{q_i,S_0}[D_\theta(c_i,q_i)].
$$

Thus absolute-position-conditioned decoding breaks strict decoder translation equivariance.

### Desired modification

Use

$$
D_\theta^{\mathrm{obj}}:c_i\mapsto g_i,
$$

not

$$
D_\theta^{\mathrm{obj}}:(c_i,q_i)\mapsto g_i.
$$

If coordinate channels are used, they must be local canonical coordinates

$$
u\in[-1,1]^2,
$$

not absolute image coordinates $x$ or particle coordinates $q_i$.

### Ranked solution

1. **Most effective: no position input and no absolute coordinate channels.**

   The object decoder receives only the canonical content code $c_i$. This gives the cleanest decoder equivariance theorem.

2. **Second best: allow local canonical coordinate channels.**

   Coordinates $u$ inside the local patch can help shape object templates and do not break global translation equivariance because they do not depend on absolute image location.

3. **Third best: allow physical object parameters but not position.**

   If the object has mass, radius, or color parameters, these can condition the decoder as long as they are translation invariant.

4. **Least effective: concatenate $q_i$ or absolute image coordinates.**

   This breaks strict translation equivariance because object appearance may become location-dependent.

## 12. Training losses and diagnostic tests

Even with architectural restrictions, numerical DDLP will be only approximately equivariant because of finite grids, interpolation, padding, boundaries, and optimization. Add explicit tests.

### Decoder equivariance test

$$
\mathcal E_{\mathrm{dec}}(\delta)=
\|G(q+\delta,c)-\mathcal T_\delta G(q,c)\|.
$$

### Encoder equivariance test

$$
\mathcal E_{\mathrm{enc}}(\delta)=
\|E_q(\mathcal T_\delta X)-E_q(X)-\delta\|.
$$

### Posterior offset equivariance test

$$
\mathcal E_{\Delta}(\delta)=
\|\Delta_\phi(C(\mathcal T_\delta X,a+\delta),R')-\Delta_\phi(C(X,a),R)\|.
$$

### Dynamics equivariance test

$$
\mathcal E_{\mathrm{dyn}}(\delta)=
\|\mu_\psi(q_{1:t}+\delta)-\mu_\psi(q_{1:t})-\delta\|.
$$

### Full pipeline test

$$
\mathcal E_{\mathrm{full}}(\delta)=
\|\hat X'(q'(\mathcal T_\delta X))-\mathcal T_\delta \hat X(q(X))\|.
$$

### Recommended equivariance losses

Use random translations during training, restricted to keep objects in frame:

$$
\mathcal L_{\mathrm{eq}}
=\lambda_{\mathrm{enc}}\mathcal E_{\mathrm{enc}}^2
+\lambda_{\mathrm{dec}}\mathcal E_{\mathrm{dec}}^2
+\lambda_{\mathrm{dyn}}\mathcal E_{\mathrm{dyn}}^2.
$$

These losses should not replace architectural constraints; they should verify and stabilize them.

---

## 13. Exact versus approximate equivariance

### Exact equivariance is possible only under restrictive conditions

Exact finite-grid equivariance requires:

- integer-pixel translations;
- consistent or circular padding;
- discrete shift/crop operators rather than bilinear interpolation;
- no hard top-$K$ selection discontinuities;
- no boundary contact;
- no absolute positional embeddings;
- relative-coordinate dynamics;
- fixed or translation-compatible background.

### Approximate equivariance is the realistic DDLP target

With STNs, continuous coordinates, bilinear interpolation, finite images, and learned CNNs, the best practical claim is:

$$
E_q(\mathcal T_\delta X)\approx E_q(X)+\delta,
$$

$$
G(q+\delta,c)\approx \mathcal T_\delta G(q,c),
$$

$$
\mu_\psi(q_{1:t}+\delta)\approx \mu_\psi(q_{1:t})+\delta,
$$

for translations that keep all objects inside the frame and away from proposal/assignment discontinuities.

---

## 14. Summary

| Component | Current issue | Most effective change | Equivariance claim |
|---|---|---|---|
| Latent particle | Position entangled with scale/depth/object-on/features | Use $(q,c)$, fix/remove other variables | Necessary for clean equivariance |
| Patch proposal | Fixed patch grid and hard top-$K$ | Fully convolutional heatmap or mask centroid | Exact continuous / approximate discrete |
| Tracking posterior | Anchor may be non-equivariant; offset may see absolute position | Equivariant anchor + local offset from canonical crops | Approximate; exact in idealized setting |
| Crop/STN | Boundary/interpolation effects | Fixed-scale canonical crop, no absolute coords | Approximate finite-grid equivariance |
| Feature encoder | Framewise features can absorb motion | Sequence-static content code | Translation-invariant content |
| Object decoder | Local patch translation gauge | Patch recentering | Removes position/content shift ambiguity |
| Compositing | Depth/object-on introduce leakage | Additive alpha compositing | Translation equivariant under separation |
| Background | Background can absorb objects | Fixed/broadcast constant background | Exact for foreground-only equivariance |
| PINT prior | Absolute/all-attribute tokens; slot-index bias | Relative-coordinate displacement prior | Exact algebraic translation equivariance |
| Particle-index bias | Breaks permutation equivariance | Remove or replace by relation bias | Preserves identical-object symmetry |

### Current implementation verification table

Status key: `verified` means the corresponding **Current implementation** subsection matches the inspected code. `equivariance solution implemented` means the implementation no longer matches the full current-description because one of the corresponding ranked solutions is already wired in. `NOT verified` means the description is materially wrong and no corresponding ranked solution explains the mismatch.

| Section | Component | `ddlp` status | `ddlp_minimal` status | Verification notes |
|---|---|---|---|---|
| 1 | Latent particle definition and global simplification | verified | equivariance solution implemented (ranked solution 2: keep dummy tensors but set them to constants and zero their KL weights) | `ddlp` uses position, scale, depth, object-on/transparency, features, and background in `FgDLP`, `ParticleAttributeEncoder`, decoding, ELBO terms, and `DynamicsDLP`. `ddlp_minimal` adds `use_scale`, `use_depth`, `use_transparency`, and `fixed_scale_value`; the minimal latent configs set scale/depth/transparency off, keep dummy constant tensors, and zero the corresponding KL terms. |
| 2 | Keypoint proposal / image-conditioned position prior | verified | verified | `modules/modules.py` is shared: `ImagePatcher`, `VariationalKeyPointPatchEncoder`, `KeyPointCNNOriginal`, and `AlternativeSpatialSoftmaxKP` implement fixed-grid patch proposals; `FgDLP.encode_prior` still uses variance/distance/random/none filtering and `ParticleFilterMixer` for `none`. |
| 3 | Tracking posterior and posterior offset encoder | verified | equivariance solution implemented (ranked solution 3: keep DDLP-native tracking but remove absolute-coordinate leakage) | `ddlp` matches the anchor-plus-offset posterior with crops, correlation maps, optional attention, and full attribute heads. `ddlp_minimal` keeps the native anchor/refinement structure but the minimal configs disable encoder attention, fix/constant scale, and disable depth/transparency, matching the ranked "keep DDLP-native tracking but remove absolute-coordinate leakage" path in part. |
| 4 | Crop operator and STN implementation | verified | verified | Both codebases use `utils/util_func.py::spatial_transform` for STN crops and patch placement through `ParticleAttributeEncoder`, `ParticleFeaturesEncoder`, `translate_patches`, and decoding. `ddlp_minimal` can run fixed-scale crops through its flags, but the Current implementation description remains accurate. |
| 5 | Object feature/content encoder | verified | verified | Both codebases crop around inferred keypoints with `ParticleFeaturesEncoder` and produce per-frame `mu_features`, `logvar_features`, and `z_features`. No sequence-static content pooling is implemented in either codebase. |
| 6 | Object decoder and patch recentering | verified | equivariance solution implemented (ranked solution 1: architectural recentering layer plus fixed scale) | `ddlp` decodes features to RGBA patches and places them directly with `translate_patches`. `ddlp_minimal` adds `_recenter_decoded_objects` and the `use_recentering` flag, and the minimal latent configs enable it. |
| 7 | Compositing and foreground rendering | verified | equivariance solution implemented (ranked solution 3: translation-covariant soft alpha compositing without depth) | `ddlp` uses `get_objects_alpha_rgb_with_depth` with learned object-on and depth. `ddlp_minimal` disables learned depth/transparency in the minimal latent configs and zeros their KL terms; foreground composition still uses the same soft alpha/importance function with constant depth/object-on rather than a pure additive object compositor. |
| 8 | Background model | verified | verified | Both codebases keep `BgDLP`, background latents, background decoding, and `z_bg_features` in the dynamics path. `ddlp_minimal` adds background shuffling, optional sequence-shared background latents, and optional additive foreground/background reconstruction, but it does not remove the background encoder or replace it with a fixed constant background. |
| 9 | PINT dynamics prior | verified | verified | Both codebases implement `DynamicsDLP`, `ParticleFeatureProjection`, `ParticleTransformer`, particle-time attention, and output heads for position, scale, object-on, depth, object features, and background features. `ddlp_minimal` can make scale/depth/transparency constants and uses `predict_delta`, but it still feeds absolute positions plus feature/background tokens and does not implement a relative-coordinate prior. The attention class is named `CausalParticleSelfAttention` in code. |
| 10 | Particle-index bias and permutation equivariance | verified | verified | Both codebases use `SimpleRelativePositionalBias` with temporal and particle-index bias when `positional_bias=True` and `max_particles` is supplied; `ObjectDynamicsDLP` supplies `max_particles=n_kp_enc+1`. The attention class that adds the bias is `CausalParticleSelfAttention`. |
| 11 | Object decoder independence from position | verified | verified | `ObjectDecoderCNN` has an optional `embed_position` path, but both `FgDLP` constructors instantiate it with the default `embed_position=False`, and decoding calls `self.object_dec(z_features)` without keypoints. The active decoder is therefore feature-to-local-patch only in both codebases. |

---

## 15. Consolidated implementation roadmap

### Architectural change modes

The implementation should support two architectural change modes for each of the two model versions. Mode A makes the largest theoretically motivated replacements. Mode B keeps more of the DDLP/minimal-DDLP structure while removing the main equivariance-breaking paths.

| Section | Component | Mode A | Mode B |
|---|---|---|---|
| 1 | Latent particle definition | Ranked solution 1: remove scale, depth, and object-on from the computational graph. | Ranked solution 2: keep dummy tensors but set them to constants and zero their KL weights. |
| 2 | Keypoint proposal | Ranked solution 1: replace patch-wise proposal with a fully convolutional heatmap or mask-to-centroid detector. | Ranked solution 2: keep dense proposal candidates but replace hard top-$K$ with soft equivariant assignment. |
| 3 | Tracking posterior / offset encoder | Ranked solution 1: equivariant anchor + soft assignment + local offset. | Ranked solution 3: keep DDLP-native tracking but remove absolute-coordinate leakage. |
| 4 | Crop / STN | Ranked solution 1: fixed-scale canonical STN crop with no absolute coordinate channels. | Ranked solution 1: fixed-scale canonical STN crop with no absolute coordinate channels. |
| 5 | Object feature/content encoder | Ranked solution 1: sequence-static content code with temporal pooling. | Ranked solution 1: sequence-static content code with temporal pooling. |
| 6 | Object decoder / recentering | Ranked solution 1: architectural recentering layer plus fixed scale. | Ranked solution 1: architectural recentering layer plus fixed scale. |
| 7 | Compositing / foreground rendering | Ranked solution 1: assume object separation and use additive premultiplied alpha compositing. | Ranked solution 1: assume object separation and use additive premultiplied alpha compositing. |
| 8 | Background model | Ranked solution 1: remove the background encoder and use a fixed constant background. | Ranked solution 1: remove the background encoder and use a fixed constant background. |
| 9 | PINT dynamics prior | Ranked solution 1: replace PINT with a relative-coordinate displacement model. | Ranked solution 2: keep PINT architecture but feed only relative/invariant tokens and output displacements. |
| 10 | Particle-index bias | Ranked solution 1: remove particle-index bias entirely. | Ranked solution 1: remove particle-index bias entirely. |
| 11 | Object decoder independence from position | Ranked solution 1: no position input and no absolute coordinate channels. | Ranked solution 1: no position input and no absolute coordinate channels. |

### Two implementable model versions

The implementation should support four config-selected variants:

| Variant | Version | Architectural mode | Main purpose |
|---|---|---|---|
| `v1_mode_a` | Version 1 | Mode A | Strongest equivariant framewise-content prior with larger proposal/tracking/prior replacements. |
| `v1_mode_b` | Version 1 | Mode B | DDLP-preserving framewise-content prior with conservative proposal/tracking/prior changes. |
| `v2_mode_a` | Version 2 | Mode A | Strongest position-only prior with global content and a new relative sequence model. |
| `v2_mode_b` | Version 2 | Mode B | DDLP-preserving position-only prior using PINT-like relative/invariant tokenization. |

Both versions use the fixed choices in sections 4, 5, 6, 7, 8, 10, and 11: fixed-scale canonical STN crops, temporal content pooling, patch recentering, additive premultiplied-alpha foreground rendering, fixed constant background, no particle-index bias, and no absolute position input to the object decoder.

Because section 5 is fixed to ranked solution 1 for both modes, both versions should expose a sequence-static content code for decoding. Version 1 may still compute framewise content observations as intermediate identity/context features for the prior, but the decoded content should be stabilized by temporal pooling or a copy-through memory. Because section 8 is fixed to ranked solution 1 for both modes, both versions use a fixed constant background rather than a learned sequence-global background encoder. A learned masked sequence-background encoder should be treated as a separate ablation outside this two-mode table.

#### Version 1: framewise position and framewise content observations with fixed background

The latent partition is

$$
z_t
=
\{(q_{i,t},\tilde c_{i,t})\}_{i=1}^K,
\qquad
c=\{c_i\}_{i=1}^K,
\qquad
B(x)=b_0.
$$

Here $q_{i,t}$ is a framewise position latent, $\tilde c_{i,t}$ is a framewise content observation used by the prior and tracking machinery, $c_i$ is the sequence-static content code used by the decoder, and $b_0$ is a fixed constant background. This preserves the intended version-1 distinction that the prior can condition on framewise appearance information, while still using the fixed section-5 solution for decoded content.

The encoder should use the following scheme:

$$
q_{1:K,t}=E_q(X_t,\mathrm{tracking\ state}),
$$

$$
\tilde c_{i,t}=E_c(C(X_t,q_{i,t})),
$$

where $C(X_t,q_{i,t})$ is the fixed-scale canonical crop centered at the inferred object position. The sequence-static decoder content is obtained by temporal pooling:

$$
c_i
=
\operatorname{Pool}_t \tilde c_{i,t}.
$$

The background branch is fixed:

$$
B_t(x)=b_0.
$$

The prior should be equivariant but not position-only. It may condition on framewise content observations, but not on absolute positions:

$$
p_\psi(q_{t+1}\mid q_{\leq t},\tilde c_{\leq t})
=
\mathcal N(\mu_{t+1},\Sigma_{t+1}),
$$

$$
\mu_{i,t+1}
=
q_{i,t}+\Delta q_{i,t+1}.
$$

A suitable parametrization is a relation-aware object-token attention prior. Define

$$
v_{i,t}=q_{i,t}-q_{i,t-1},
$$

$$
x_{i,t}
=
\mathrm{MLP}_x(v_{i,t},\tilde c_{i,t}),
$$

and pairwise relation features

$$
r_{ij,t}
=
(q_{j,t}-q_{i,t},\;v_{j,t}-v_{i,t},\;\tilde c_{i,t},\;\tilde c_{j,t}).
$$

In Mode A, the prior is a new relation-aware object-token attention model. The attention layer can use relative logits and values:

$$
\ell_{ij,t}
=
\frac{Q(x_{i,t})^\top K(x_{j,t})}{\sqrt d}
+
a_\psi(r_{ij,t}),
$$

$$
h_{i,t}
=
\sum_{j\neq i}
\operatorname{softmax}_{j}(\ell_{ij,t})
\left[V(x_{j,t})+R_\psi(r_{ij,t})\right],
$$

$$
\Delta q_{i,t+1}
=
\rho_\psi(x_{i,t},h_{i,t}),
\qquad
\log\sigma^2_{i,t+1}
=
\eta_\psi(x_{i,t},h_{i,t}).
$$

In Mode B, keep the PINT-style particle-time Transformer skeleton, but replace its tokenization with relative/invariant features. The input token for slot $i$ at time $t$ should contain $v_{i,t}$, $\tilde c_{i,t}$, and relation summaries built from $q_{j,t}-q_{i,t}$ and $v_{j,t}-v_{i,t}$, not absolute positions, scale, depth, object-on, background features, or slot-index embeddings. The output head predicts $\Delta q_{i,t+1}$ and optionally $\log\sigma^2_{i,t+1}$.

Both Mode A and Mode B are translation equivariant if the network receives no absolute position; absolute $q_{i,t}$ appears only in the residual addition. Content is not predicted by the prior. It should be pooled or memory-updated outside the position prior:

$$
c^{\mathrm{prior}}_{i,t+1}=c_i.
$$

Because the prior can condition on framewise appearance observations, this version should include identity-aware matching or consistency losses so that a position-slot swap is not rewarded as a correct prediction with the wrong content attached.

#### Version 2: framewise position with global content and fixed background

The latent partition is

$$
z_t=\{q_{i,t}\}_{i=1}^K,
\qquad
c=\{c_i\}_{i=1}^K,
\qquad
B(x)=b_0.
$$

Here $q_{i,t}$ is framewise, $c_i$ is a sequence-level content latent, and $b_0$ is a fixed constant background. The position encoder remains framewise:

$$
q_{1:K,t}=E_q(X_t,\mathrm{tracking\ state}).
$$

The content encoder pools canonical crops across time for each tracked object:

$$
c_i
=
\operatorname{Pool}_{t}
E_c(C(X_t,q_{i,t})).
$$

The object content encoder should see foreground canonical crops only. The background is fixed:

$$
B_t(x)=b_0.
$$

This separation should be reinforced architecturally: the object decoder receives $(q_{i,t},c_i)$ only, and the fixed background receives no object content or positions. Content swap tests can be used to diagnose leakage between object identity and position.

The version-2 prior should be position-only. In Mode A, it should be parametrized as a new attention-based sequence model over a temporal history or window, not as a relation-aware object-token Transformer over only the current step. Let

$$
\mathcal W_t=\{t-L+1,\ldots,t\}
$$

be the temporal context window, with $L=t$ for full-history conditioning. For each time $s\in\mathcal W_t$, construct a translation-invariant system token

$$
\chi_s
=
\operatorname{Embed}
\left(
\{q_{j,s}-q_{i,s}\}_{i,j=1}^K,
\{v_{i,s}\}_{i=1}^K
\right),
$$

where $v_{i,s}=q_{i,s}-q_{i,s-1}$. Equivalently, for a fixed slot order one can use centered coordinates $\tilde q_{i,s}=q_{i,s}-\bar q_s$, with $\bar q_s=K^{-1}\sum_i q_{i,s}$, together with velocities. The pairwise-difference form is preferable when preserving translation invariance without choosing an image origin.

A causal temporal attention model then processes the sequence of system tokens:

$$
H_{t-L+1:t}
=
\operatorname{CausalTemporalTransformer}_\psi
(\chi_{t-L+1},\ldots,\chi_t).
$$

The final temporal state predicts all object displacements and variances:

$$
(\Delta q_{1:K,t+1},\log\sigma^2_{1:K,t+1})
=
\operatorname{Head}_\psi(H_t),
$$

$$
\mu_{i,t+1}
=
q_{i,t}+\Delta q_{i,t+1}.
$$

Thus

$$
p_\psi(q_{t+1}\mid q_{1:t})
=
\mathcal N
\left(
q_t+\Delta q_\psi(\chi_{t-L+1:t}),
\Sigma_\psi(\chi_{t-L+1:t})
\right).
$$

This prior remains translation equivariant because every input token $\chi_s$ is built from relative positions and velocities. It is position-only because it receives no content, background, scale, depth, object-on, or absolute coordinate features.

In Mode B, keep the PINT-style temporal Transformer skeleton but change the interface. The input sequence should be a window of relative/invariant system tokens $\chi_{t-L+1:t}$ or per-slot relative tokens, the particle-index bias should be removed, and the output should be a displacement head:

$$
\mu_{i,t+1}=q_{i,t}+\Delta q_{i,t+1}.
$$

Thus Mode B keeps the original temporal-attention engineering style while using the same position-only equivariant transformation law as Mode A.

### Stage-wise implementation pipeline

This updated implementation pipeline replaces the earlier config-matrix-first plan. The main change is that the native DDLP patch-proposal plus local-offset encoder should be treated as a **control**, not as a new equivariant proposal/encoder modification, especially when `enable_enc_attn=False` is already used by default. Proposal variants should be compared before adding a learned dynamics prior, so that improvements or degradations in position, velocity, and acceleration quality can be attributed to the encoder/proposal structure rather than to the prior reshaping the latent space.

A second important clarification is that static content should **not** be introduced only after the proposal and assignment ablations. Stages 1--3 must already use a fixed default static content strategy, otherwise proposal/assignment comparisons become confounded by framewise-content leakage. Stage 4 should therefore ablate **how** the static content code is inferred, not whether static content exists.

The reference pipeline is:

| Stage | Name | Training? | Main purpose |
|---:|---|---:|---|
| 0 | Translation diagnostic dataset + unit-test setup | No | Prepare $\delta$, translated videos, diagnostic code |
| 1a | Clean decoder/crop/rendering + default static-content interface | No | Verify $\mathcal E_{\mathrm{crop}}$, $\mathcal E_{\mathrm{dec}}$, and define the default burn-in/context static content path |
| 1b | Autoencoder proposal-control training with fixed default static content | Yes, no dynamics | Native DDLP patch proposal + offset control under the same decoder/content setup |
| 2a | Full-image heatmap proposal training with fixed default static content | Yes, no dynamics | Proposal equivariance ablation |
| 2b | Mask-to-centroid proposal training with fixed default static content | Yes, no dynamics | Proposal equivariance ablation |
| 3 | Assignment/tracking ablation with fixed default static content | Yes, no dynamics | Add soft assignment if identity switches persist |
| 4 | Static content inference ablation | Yes, no dynamics | Compare alternative methods for inferring $c_i$: framewise/debug, first-frame, burn-in static, confidence-gated static, product-of-experts |
| 5 | Select best autoencoder | No or fine-tune | Choose best $q,c$ extractor |
| 6 | Add `v2_mode_b` prior | Yes, dynamics | Relative/PINT-style position-only displacement prior |
| 7 | Add `v2_mode_a` prior | Yes, dynamics | Stronger relative temporal prior |
| 8 | Physics-guidance evaluation | No or downstream | Test DEL/energy usefulness |

#### Stage 0: translation diagnostic dataset and unit-test setup

Prepare the diagnostic infrastructure before changing the model. This stage should create two kinds of translated data when possible.

First, for **module-level equivariance diagnostics**, use pixel-space translated frames:

$$
X^\delta=\mathcal T_\delta X.
$$

This is sufficient to test whether an encoder or crop operator behaves consistently under translation:

$$
\mathcal E_{\mathrm{enc}}(\delta)
=
\min_{\Pi\in S_K}
\left\|
E_q(\mathcal T_\delta X)-\Pi(E_q(X)+\delta)
\right\|,
$$

and

$$
\mathcal E_{\mathrm{crop}}(\delta)
=
\left\|
C(\mathcal T_\delta X,q+\delta)-C(X,q)
\right\|.
$$

Second, for **scientific position-identification-under-translation evaluation**, generate translated videos from translated ground-truth positions whenever the renderer is available:

$$
q_{i,t}^{\star,\delta}=q_{i,t}^{\star}+\delta.
$$

This avoids measuring interpolation artifacts from pixel-shifted videos as if they were model errors.

For the decoder diagnostic,

$$
\mathcal E_{\mathrm{dec}}(\delta)
=
\left\|
G(q+\delta,c)-\mathcal T_\delta G(q,c)
\right\|,
$$

no translated dataset is needed. The test directly shifts latent positions and compares the result to the shifted decoded frame. The shift $\delta$ should be chosen in normalized coordinates. If image coordinates are normalized to $[-1,1]$, then an approximate pixel shift $\Delta_{\mathrm{px}}$ corresponds to

$$
\delta_x \approx \frac{2\Delta_{\mathrm{px}}}{W-1},
\qquad
\delta_y \approx \frac{2\Delta_{\mathrm{px}}}{H-1}
$$

when using the usual `align_corners=True` convention, or approximately

$$
\delta_x \approx \frac{2\Delta_{\mathrm{px}}}{W},
\qquad
\delta_y \approx \frac{2\Delta_{\mathrm{px}}}{H}
$$

when using an `align_corners=False` convention.

Use several translations, for example

$$
\Delta_{\mathrm{px}}\in\{1,2,4,8,12,16\},
$$

while ensuring that all shifted objects remain safely inside the image frame:

$$
q_{i,t}+\delta\in[-1+m,1-m]^2,
$$

where $m$ is a safety margin determined by object radius and patch support.

#### Stage 1a: clean decoder/crop/rendering implementation and default static-content interface

Implement or activate the common clean rendering stack. This is a **unit-test stage**, not a training stage.

Use fixed nuisance variables:

$$
s_{i,t}=S_0,
\qquad
d_{i,t}=0,
\qquad
o_{i,t}=1.
$$

Use a fixed or broadcast-constant background:

$$
B(x)=b_0.
$$

Enable patch recentering, fixed-scale canonical crops, object-decoder independence from absolute position, and additive premultiplied-alpha foreground rendering under the no-overlap assumption.

At this stage, also define the default static-content interface that will be held fixed during Stages 1b--3. The default should be burn-in/context-only static content:

$$
c_i
=
\operatorname{Agg}_{t\le k}
E_c(C(X_t,q_{i,t})),
$$

where $k$ is the number of burn-in/context frames. A simple initial choice is

$$
c_i
=
\frac{1}{k}
\sum_{t=1}^{k}
E_c(C(X_t,q_{i,t})).
$$

A stronger default is confidence-gated burn-in/context pooling:

$$
c_i
=
\frac{
\sum_{t\le k}w_{i,t}E_c(C(X_t,q_{i,t}))
}{
\sum_{t\le k}w_{i,t}+\varepsilon
}.
$$

This default content strategy should be treated as part of the shared autoencoder infrastructure for the early proposal and assignment comparisons. Stages 1b, 2a, 2b, and 3 should not use unconstrained framewise decoder content as the main representation, because

$$
c_{i,t}=E_c(C(X_t,q_{i,t}))
$$

can absorb crop miscentering, residual motion, and proposal/assignment errors. Framewise content should be reserved for Stage 4 as a debugging baseline.

Run:

$$
\mathcal E_{\mathrm{crop}}(\delta)
=
\left\|
C(\mathcal T_\delta X,q+\delta)-C(X,q)
\right\|,
$$

and

$$
\mathcal E_{\mathrm{dec}}(\delta)
=
\left\|
G(q+\delta,c)-\mathcal T_\delta G(q,c)
\right\|.
$$

This stage should pass before training proposal, encoder, or dynamics variants. If $\mathcal E_{\mathrm{dec}}$ is large, the issue is in rendering, recentering, compositing, coordinate conventions, or boundary handling, not in the proposal or prior.

#### Stage 1b: autoencoder proposal-control training with fixed default static content

Train the first autoencoder using the clean decoder/crop/rendering stack and the default static-content strategy from Stage 1a. This model uses the **native DDLP patch-wise proposal plus local-offset encoder** and is the proposal/encoder control.

Use the native DDLP-style posterior abstraction

$$
q_{i,t}
=
a^{\mathrm{patch}}_{i,t}
+
\Delta_\phi
\left(
C(X_t,a^{\mathrm{patch}}_{i,t}),R_{i,t-1}
\right),
$$

where $a^{\mathrm{patch}}_{i,t}$ comes from the standard patch-wise proposal mechanism. With `enable_enc_attn=False`, this is effectively the current proposal/offset pathway after simplifying the latent variables and decoder; it is not yet a new equivariant proposal design.

Decode every frame with the same default static content code $c_i$ inferred from burn-in/context crops:

$$
\hat X_t
=
G(q_{1:K,t},c_{1:K},b_0).
$$

The default content strategy should be held fixed in this stage so that the result measures the native patch proposal and offset encoder rather than a change in content inference.

Train with **no dynamics prior**:

$$
\texttt{start\_dyn\_epoch}>\texttt{num\_epochs},
$$

or with an explicit no-dynamics configuration.

Use:

$$
\texttt{n\_kp\_enc}=K,
\qquad
\texttt{topk}=K,
$$

where $K$ is the true number of objects. If a larger proposal pool is needed, separate the number of proposal candidates from the number of persistent object tracks.

Use:

$$
\texttt{warmup\_epoch}=0\text{ or }1.
$$

Do not increase warmup to stabilize the minimal representation if warmup freezes or detaches position-related variables. Delay the dynamics prior instead.

Evaluate:

$$
\mathcal E_{\mathrm{enc}}(\delta),
$$

position RMSE, set-matched position RMSE, global identity-matched RMSE, velocity RMSE, acceleration RMSE, acceleration Pearson, acceleration RMS ratio, identity switches, and filtered-train/validation fractions.

This stage answers:

$$
\text{How good is the current patch-proposal + local-offset encoder once the decoder and static content are controlled?}
$$

#### Stage 2a: full-image heatmap proposal training with fixed default static content

Train a second autoencoder variant, still with no dynamics prior, replacing the fixed patch-wise proposal with a full-image heatmap proposal:

$$
h_i(x)=\operatorname{CNN}_\theta(X)(x),
$$

$$
q_i
=
\sum_x x\,\operatorname{softmax}(h_i)(x).
$$

If the CNN and padding scheme are translation compatible, this proposal has the desired ideal transformation law:

$$
q_i(\mathcal T_\delta X)=q_i(X)+\delta.
$$

Use the same clean decoder, crop, background, optimizer, training budget, evaluation metrics, and **default burn-in/context static content strategy** as Stage 1b. This isolates the proposal change:

$$
\text{change proposal only, keep } c_i \text{ fixed by the same inference rule.}
$$

Do not use framewise decoder content in this stage. Otherwise a flexible $c_{i,t}$ could hide proposal errors and make the proposal comparison inconclusive.

#### Stage 2b: mask-to-centroid proposal training with fixed default static content

Train a third autoencoder variant, again with no dynamics prior, using a mask-to-centroid proposal:

$$
m_i(x)=\operatorname{SegNet}_i(X)(x),
$$

$$
q_i
=
\frac{\sum_x x\,m_i(x)}
{\sum_x m_i(x)+\varepsilon}.
$$

If

$$
m_i(\mathcal T_\delta X)(x)=m_i(X)(x-\delta),
$$

then

$$
q_i(\mathcal T_\delta X)=q_i(X)+\delta
$$

up to finite-grid, padding, and boundary effects.

Use the same clean decoder, crop, background, optimizer, training budget, evaluation metrics, and **default burn-in/context static content strategy** as Stage 1b and Stage 2a. This stage tests whether a mask-centric formulation gives smoother position trajectories and better second-difference behavior than heatmap spatial softmax or the native patch-wise proposal, without changing the content inference rule.

#### Stage 3: assignment/tracking ablation with fixed default static content

Only add soft assignment if Stage 1b, Stage 2a, or Stage 2b shows identity instability, large global-vs-framewise matching gaps, or acceleration spikes that suggest slot switches.

Use a soft proposal-to-track assignment:

$$
A_t=\operatorname{Sinkhorn}(\ell_t/\tau),
$$

$$
a_{i,t}
=
\sum_j A_{ij,t}p_{j,t},
$$

followed by local refinement:

$$
q_{i,t}
=
a_{i,t}
+
\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}).
$$

Initially use a non-learned dynamics-predicted anchor, such as constant velocity:

$$
\mu^\psi_{i,t}
=
q_{i,t-1}
+
(q_{i,t-1}-q_{i,t-2}).
$$

The assignment logits can be

$$
\ell_{ij,t}
=
-\frac{\|p_{j,t}-\mu^\psi_{i,t}\|^2}{2\sigma_q^2}
+
\beta\,\operatorname{sim}(r_{i,t-1},e_{j,t}).
$$

Keep the same default burn-in/context static content strategy used in Stages 1b, 2a, and 2b. If the assignment logits use an appearance similarity term, the embeddings $r_{i,t-1}$ and $e_{j,t}$ should be local translation-invariant crop/reference features. They do not need to be the final decoder content $c_i$, and they should not introduce unconstrained framewise decoder content as a leakage path.

Do not add a learned dynamics prior at this stage. The goal is to test whether assignment, not dynamics, is limiting trajectory quality.

Evaluate identity switches, assignment entropy,

$$
H(A_t)=-\sum_{i,j}A_{ij,t}\log A_{ij,t},
$$

global identity-matched RMSE, velocity spikes, acceleration spikes, and acceleration RMS ratio.

#### Stage 4: static content inference ablation

Ablate the method for inferring the static content code $c_i$. This stage is **not** the point at which static content is introduced for the first time. Static content has already been present as the default burn-in/context strategy in Stages 1--3. Stage 4 instead tests whether a different static-content inference strategy improves reconstruction, position identification, tracking stability, or derivative-level trajectory quality.

This stage may be run using the best proposal/encoder from Stages 1b, 2a, and 2b, or in parallel for all three proposal families if compute allows.

Use framewise content only as a debugging baseline:

$$
c_{i,t}=E_c(C(X_t,q_{i,t})).
$$

This baseline can diagnose whether reconstruction failures are due to an overly restrictive static content code, but it should not be treated as the final physics-oriented representation because it can absorb motion and crop miscentering.

The first serious forecasting-oriented content model should infer $c_i$ from the burn-in/context frames:

$$
c_i
=
\operatorname{Agg}_{t\le k}
E_c(C(X_t,q_{i,t})).
$$

A stronger option is confidence-gated context pooling:

$$
c_i
=
\frac{
\sum_{t\le k}w_{i,t}E_c(C(X_t,q_{i,t}))
}{
\sum_{t\le k}w_{i,t}+\varepsilon
}.
$$

If uncertainty is important, use a product-of-experts static content posterior:

$$
q(c_i\mid X_{1:k})
\propto
p(c_i)
\prod_{t\le k}
q(c_i\mid X_t,q_{i,t})^{w_{i,t}}.
$$

Do not use naive full-sequence temporal pooling as the default unless tracking is already stable, because identity switches can mix object appearances in the pooled content.

#### Stage 5: select best autoencoder

Select the best autoencoder/proposal/content combination before introducing dynamics. The selection should not be based only on reconstruction or position Pearson. It should include derivative-level and equivariance metrics:

$$
\mathcal E_{\mathrm{enc}}(\delta),
\qquad
\operatorname{RMSE}(q),
\qquad
\operatorname{RMSE}(\Delta q),
\qquad
\operatorname{RMSE}(\Delta^2 q),
$$

$$
\operatorname{corr}(\Delta^2\hat q,\Delta^2q^\star),
\qquad
\text{Acceleration RMS ratio},
\qquad
\text{identity switches}.
$$

The selected model should have stable enough extracted trajectories that training a dynamics prior will not simply learn encoder noise or slot-switching artifacts.

Optionally fine-tune the selected autoencoder with a conservative schedule:

$$
\texttt{warmup\_epoch}=0\text{ or }1,
$$

no dynamics loss, small content dimension, and no scale/depth/object-on losses.

#### Stage 6: add `v2_mode_b` prior

After selecting a stable autoencoder, add the first position-only dynamics prior. Use `v2_mode_b`: keep a PINT-style temporal-attention skeleton if useful, but change its interface.

The latent partition is

$$
z_t=\{q_{i,t}\}_{i=1}^K,
\qquad
c=\{c_i\}_{i=1}^K,
\qquad
B(x)=b_0.
$$

The prior should receive only relative/invariant position tokens and output displacements:

$$
v_{i,t}=q_{i,t}-q_{i,t-1},
$$

$$
q_{j,t}-q_{i,t},
$$

$$
v_{j,t}-v_{i,t},
$$

$$
\mu_{i,t+1}
=
q_{i,t}
+
\Delta q_{i,t+1}.
$$

Do not feed absolute positions, content, background, scale, depth, object-on variables, absolute coordinate embeddings, or particle-index bias to the position-prior path.

Use delayed dynamics:

$$
\texttt{start\_dyn\_epoch}=20\text{--}40
$$

for a 150-epoch run, or train in two phases:

1. autoencoder-only pretraining;
2. dynamics-prior training or fine-tuning.

Ramp the dynamics weight:

$$
\beta_{\mathrm{dyn}}(e)
=
\beta_{\mathrm{dyn}}^{\max}
\operatorname{ramp}(e-\texttt{start\_dyn\_epoch}).
$$

Start with

$$
\beta_{\mathrm{dyn}}^{\max}=0.05\text{--}0.1.
$$

Use a lower rollout reconstruction weight initially:

$$
\texttt{beta\_dyn\_rec}=0.1\text{--}0.5,
$$

and increase only if one-step and short-horizon rollouts are stable.

For two- or three-body systems, reduce PINT capacity relative to the original full DDLP config:

$$
\texttt{pint\_layers}=2\text{--}4,
\qquad
\texttt{pint\_heads}=4,
\qquad
\texttt{pint\_dim}=64\text{--}128.
$$

Evaluate one-step position prediction, multi-step latent rollout, translation generalization, energy drift, and acceleration-level stability.

#### Stage 7: add `v2_mode_a` prior

After `v2_mode_b` is stable, implement the stronger position-only relative temporal prior.

For a context window

$$
\mathcal W_t=\{t-L+1,\ldots,t\},
$$

construct translation-invariant system tokens

$$
\chi_s
=
\operatorname{Embed}
\left(
\{q_{j,s}-q_{i,s}\}_{i,j=1}^K,
\{v_{i,s}\}_{i=1}^K
\right).
$$

Then use a causal temporal model:

$$
H_{t-L+1:t}
=
\operatorname{CausalTemporalTransformer}_\psi
(\chi_{t-L+1},\ldots,\chi_t),
$$

$$
(\Delta q_{1:K,t+1},\log\sigma^2_{1:K,t+1})
=
\operatorname{Head}_\psi(H_t),
$$

$$
\mu_{i,t+1}
=
q_{i,t}
+
\Delta q_{i,t+1}.
$$

This prior is cleaner than retrofitting PINT because it is explicitly position-only and translation invariant by construction.

Evaluate whether this improves long-horizon rollout beyond the modified PINT-style prior.

#### Stage 8: physics-guidance evaluation

Finally, evaluate whether the extracted latent trajectories are useful for downstream physics guidance. This is not an early training diagnostic; it should be run only after the position extractor and prior are stable.

Compute:

$$
\operatorname{RMSE}(q),
\qquad
\operatorname{RMSE}(\Delta q),
\qquad
\operatorname{RMSE}(\Delta^2 q),
$$

$$
\operatorname{corr}(\Delta^2\hat q,\Delta^2q^\star),
$$

$$
\text{Acceleration RMS ratio}.
$$

Then evaluate a physics score such as a DEL residual:

$$
\mathcal V_{\mathrm{DEL}}(q)
=
\sum_t
\left\|
D_2L_d(q_{t-1},q_t)
+
D_1L_d(q_t,q_{t+1})
\right\|^2.
$$

The key question is whether the score separates:

$$
\text{real trajectories}
$$

from

$$
\text{drifted or generated trajectories}.
$$

This determines whether the modified DDLP is useful as an auxiliary model for physics-guided video diffusion.


### Practical parallelization

The early proposal comparisons can be run in parallel after Stage 1a is complete:

- Stage 1b: native DDLP patch proposal + local-offset encoder control;
- Stage 2a: full-image heatmap proposal;
- Stage 2b: mask-to-centroid proposal.

These three runs should share the same clean decoder/crop/rendering stack, content strategy, fixed background, optimizer family, training budget, and no-dynamics schedule. This directly tests whether the patch-wise proposal is the main encoder-side bottleneck.

Stage 3, the assignment/tracking ablation, can also be run in parallel for any proposal family that shows identity instability. For example, one may run soft assignment on top of the native proposal and separately on top of the full-image heatmap proposal.

Stage 4, the static content inference ablation, can be run either after selecting the strongest proposal family or in parallel across proposal families if compute allows. The safest low-cost path is to first run context-only static content, then add confidence-gated content only for the strongest proposal/tracking configuration.

Stages 6 and 7 should not be run until a stable autoencoder has been selected in Stage 5. Running dynamics priors before the extracted $q_{1:T}$ is stable risks training the prior to model encoder noise, identity switches, or acceleration artifacts. Stage 6 should precede Stage 7 because `v2_mode_b` preserves more of the original PINT-style engineering, whereas `v2_mode_a` is a stronger architectural replacement.

Version 1 content-conditioned dynamics should be treated as an optional later branch rather than part of the reference pipeline. It should only be introduced if object appearance or identity carries physical information such as mass, charge, or radius.

## 16. Proving Approximate Translational Equivariance
## 16. Proving Approximate Translational Equivariance

### 16.0 Common notation

Let the image domain be either $\Omega=\mathbb R^2$, a sufficiently large domain away from boundaries, or a torus $\mathbb T^2$ if one wants exact translations without boundary effects.

For an image $X:\Omega\to\mathbb R^C$, define the translation operator

$$
(\mathcal T_\delta X)(x)
=
X(x-\delta),
\qquad
\delta\in\mathbb R^2.
$$

For a position $q\in\mathbb R^2$, the corresponding latent translation action is

$$
\tau_\delta q=q+\delta.
$$

For $K$ particles,

$$
q=(q_1,\ldots,q_K),
\qquad
\tau_\delta q=(q_1+\delta,\ldots,q_K+\delta).
$$

The simplified latent particle is

$$
z_i=(q_i,c_i),
$$

where $q_i\in\mathbb R^2$ is the image-plane position and $c_i$ is content/appearance. The simplified model disables scale, depth, and occupancy/object-on variables.

---

### 16.1 Proposal-prior equivariance

The proposal module maps an image to candidate object positions. In the strongest modified version, the fixed patch-grid proposal is replaced by a fully convolutional heatmap or mask-to-centroid detector.

#### 16.1.1 Theorem: fully convolutional heatmap proposal equivariance

**Assumptions.** Let

$$
H_i(X):\Omega\to\mathbb R
$$

be the heatmap for object slot $i$. Assume the heatmap network is translation equivariant:

$$
H_i(\mathcal T_\delta X)(x)
=
H_i(X)(x-\delta).
$$

Define the spatial-softmax density

$$
\rho_i^X(x)
=
\frac{\exp(H_i(X)(x))}
{\int_\Omega \exp(H_i(X)(y))\,dy}.
$$

Define the proposed coordinate by the heatmap barycenter

$$
P_i(X)
=
\int_\Omega x\,\rho_i^X(x)\,dx.
$$

**Claim.** If the heatmap network is translation equivariant and the domain is translation-compatible, then

$$
P_i(\mathcal T_\delta X)
=
P_i(X)+\delta.
$$

**Proof.** By heatmap equivariance,

$$
H_i(\mathcal T_\delta X)(x)
=
H_i(X)(x-\delta).
$$

Therefore,

$$
\rho_i^{\mathcal T_\delta X}(x)
=
\frac{\exp(H_i(X)(x-\delta))}
{\int_\Omega \exp(H_i(X)(y-\delta))\,dy}.
$$

By the change of variables $u=y-\delta$, the denominator is unchanged:

$$
\int_\Omega \exp(H_i(X)(y-\delta))\,dy
=
\int_\Omega \exp(H_i(X)(u))\,du.
$$

Hence

$$
\rho_i^{\mathcal T_\delta X}(x)
=
\rho_i^X(x-\delta).
$$

Then

$$
\begin{aligned}
P_i(\mathcal T_\delta X)
&=
\int_\Omega x\,\rho_i^{\mathcal T_\delta X}(x)\,dx\\
&=
\int_\Omega x\,\rho_i^X(x-\delta)\,dx.
\end{aligned}
$$

Let $u=x-\delta$, so $x=u+\delta$. Then

$$
\begin{aligned}
P_i(\mathcal T_\delta X)
&=
\int_\Omega (u+\delta)\rho_i^X(u)\,du\\
&=
\int_\Omega u\rho_i^X(u)\,du
+
\delta
\int_\Omega \rho_i^X(u)\,du\\
&=
P_i(X)+\delta.
\end{aligned}
$$

Thus

$$
P_i(\mathcal T_\delta X)=P_i(X)+\delta.
$$

#### 16.1.2 Theorem: mask-to-centroid proposal equivariance

**Assumptions.** Let a mask network produce

$$
m_i^X(x)\ge 0.
$$

Assume mask equivariance:

$$
m_i^{\mathcal T_\delta X}(x)
=
m_i^X(x-\delta).
$$

Define the centroid

$$
P_i(X)
=
\frac{\int_\Omega x\,m_i^X(x)\,dx}
{\int_\Omega m_i^X(x)\,dx}.
$$

Assume the mass is nonzero:

$$
M_i(X)=\int_\Omega m_i^X(x)\,dx>0.
$$

**Claim.**

$$
P_i(\mathcal T_\delta X)=P_i(X)+\delta.
$$

**Proof.** The mass after translation is

$$
\begin{aligned}
M_i(\mathcal T_\delta X)
&=
\int_\Omega m_i^{\mathcal T_\delta X}(x)\,dx\\
&=
\int_\Omega m_i^X(x-\delta)\,dx\\
&=
M_i(X).
\end{aligned}
$$

The numerator is

$$
\begin{aligned}
\int_\Omega x\,m_i^{\mathcal T_\delta X}(x)\,dx
&=
\int_\Omega x\,m_i^X(x-\delta)\,dx\\
&=
\int_\Omega (u+\delta)m_i^X(u)\,du\\
&=
\int_\Omega u\,m_i^X(u)\,du
+
\delta M_i(X).
\end{aligned}
$$

Dividing by $M_i(X)$ gives

$$
P_i(\mathcal T_\delta X)=P_i(X)+\delta.
$$

#### 16.1.3 Approximate proposal theorem

In finite images, padding, boundaries, interpolation, and imperfect CNN equivariance introduce errors. Suppose the proposal module satisfies

$$
\|P_i(\mathcal T_\delta X)-P_i(X)-\delta\|
\le
\varepsilon_{\mathrm{prop}}(\delta).
$$

Then the proposal is $\varepsilon_{\mathrm{prop}}$-approximately translation equivariant.

For a mask centroid, one can derive this from mask error. Suppose

$$
\|m_i^{\mathcal T_\delta X}
-
\mathcal T_\delta m_i^X\|_{L^1}
\le
\eta,
$$

the mask support lies inside a ball of radius $R$, and both masses are bounded below by

$$
M_i(X),M_i(\mathcal T_\delta X)\ge m_0>0.
$$

Then

$$
\|P_i(\mathcal T_\delta X)-P_i(X)-\delta\|
\le
\frac{2R}{m_0}\eta
+
O(\eta^2).
$$

---

### 16.2 Soft assignment / anchor equivariance

The posterior offset encoder usually needs an anchor $a_{i,t}$. In the strongest DDLP-compatible modification, this anchor is obtained by assigning current-frame proposals to previous tracks using a soft, relation-based assignment.

#### 16.2.1 Theorem: soft track assignment is translation equivariant

**Assumptions.** Let the proposal set be

$$
\mathcal P_t(X_t)=\{p_{j,t}\}_{j=1}^M.
$$

Assume proposal equivariance:

$$
p_{j,t}(\mathcal T_\delta X_t)
=
p_{j,t}(X_t)+\delta.
$$

Let the predicted track anchor be

$$
\mu_{i,t}^\psi
=
\mu_i^\psi(q_{1:K,1:t-1}).
$$

Assume dynamics-anchor equivariance:

$$
\mu_i^\psi(q_{1:K,1:t-1}+\delta)
=
\mu_i^\psi(q_{1:K,1:t-1})+\delta.
$$

Define assignment logits

$$
s_{ij,t}
=
-\frac{\|p_{j,t}-\mu^\psi_{i,t}\|^2}{2\sigma^2}
+
\operatorname{sim}(r_{i,t-1},C(X_t,p_{j,t})),
$$

where $r_{i,t-1}$ is a translation-invariant reference feature and $C$ is a translation-covariant crop:

$$
C(\mathcal T_\delta X_t,p_{j,t}+\delta)
=
C(X_t,p_{j,t}).
$$

Define

$$
\pi_{ij,t}
=
\frac{\exp(s_{ij,t})}
{\sum_{\ell=1}^M\exp(s_{i\ell,t})},
$$

and

$$
a_{i,t}
=
\sum_{j=1}^M \pi_{ij,t}p_{j,t}.
$$

**Claim.**

$$
a_{i,t}(\mathcal T_\delta X_{1:t})
=
a_{i,t}(X_{1:t})+\delta.
$$

**Proof.** Under global translation,

$$
p_{j,t}'=p_{j,t}+\delta,
\qquad
\mu_{i,t}^{\psi\prime}=\mu_{i,t}^{\psi}+\delta.
$$

Therefore,

$$
p_{j,t}'-\mu_{i,t}^{\psi\prime}
=
p_{j,t}-\mu_{i,t}^{\psi},
$$

so the distance term in the assignment logit is unchanged.

By crop covariance,

$$
C(\mathcal T_\delta X_t,p_{j,t}+\delta)
=
C(X_t,p_{j,t}),
$$

so the similarity term is also unchanged. Therefore,

$$
s_{ij,t}'=s_{ij,t},
\qquad
\pi_{ij,t}'=\pi_{ij,t}.
$$

Then

$$
\begin{aligned}
a_{i,t}'
&=
\sum_j \pi_{ij,t}'p_{j,t}'\\
&=
\sum_j \pi_{ij,t}(p_{j,t}+\delta)\\
&=
\sum_j\pi_{ij,t}p_{j,t}
+
\delta\sum_j\pi_{ij,t}\\
&=
a_{i,t}+\delta.
\end{aligned}
$$

Thus the anchor is exactly translation equivariant.

#### 16.2.2 Approximate anchor theorem

If

$$
\|p_{j,t}'-(p_{j,t}+\delta)\|\le \varepsilon_p,
$$

$$
\|\mu_{i,t}^{\psi\prime}-(\mu_{i,t}^{\psi}+\delta)\|
\le
\varepsilon_\mu,
$$

and assignment weights are stable,

$$
\sum_j |\pi_{ij,t}'-\pi_{ij,t}|
\le
\varepsilon_\pi,
$$

with proposals contained in a bounded region of radius $R$, then

$$
\|a_{i,t}'-a_{i,t}-\delta\|
\le
\varepsilon_p
+
R\varepsilon_\pi.
$$

If $\varepsilon_\pi$ is itself caused by proposal and crop errors, it can be bounded through the Lipschitz constant of the softmax logits, but the clean theorem only needs weight stability.

---

### 16.3 Crop covariance theorem

This is the spatial result underlying the offset encoder. It does not guarantee temporal tracking; it only says that cropping is compatible with global image translation.

#### Theorem: fixed-scale canonical crop is translation covariant

**Assumptions.** Define the crop operator

$$
C(X,a)(u)=X(a+S_0u),
\qquad
u\in[-1,1]^2,
$$

where $S_0$ is fixed. Assume $a+S_0u\in\Omega$ for all relevant $u$, so there are no boundary effects.

**Claim.**

$$
C(\mathcal T_\delta X,a+\delta)=C(X,a).
$$

**Proof.**

$$
\begin{aligned}
C(\mathcal T_\delta X,a+\delta)(u)
&=
(\mathcal T_\delta X)(a+\delta+S_0u)\\
&=
X(a+\delta+S_0u-\delta)\\
&=
X(a+S_0u)\\
&=
C(X,a)(u).
\end{aligned}
$$

So the crop is exactly translation covariant.

#### Approximate finite-grid version

In a finite-grid implementation using bilinear `grid_sample`, padding, and continuous coordinates, assume

$$
\|C(\mathcal T_\delta X,a+\delta)-C(X,a)\|
\le
\varepsilon_{\mathrm{crop}}(\delta).
$$

This error captures interpolation, padding, discretization, and boundary effects.

---

### 16.4 Posterior offset encoder equivariance

The posterior offset encoder is the main encoder-side theorem. It includes the anchor theorem and crop theorem as sub-results.

#### 16.4.1 Exact theorem: anchor-based offset posterior

**Assumptions.** Let the posterior position be

$$
E^q_{i,t}(X_{1:t})
=
a_{i,t}(X_{1:t})
+
\Delta_\phi
\left(
C(X_t,a_{i,t}),
R_{i,t-1}
\right).
$$

Assume:

1. **Anchor equivariance**

   $$
   a_{i,t}(\mathcal T_\delta X_{1:t})
   =
   a_{i,t}(X_{1:t})+\delta.
   $$

2. **Crop covariance**

   $$
   C(\mathcal T_\delta X_t,a_{i,t}+\delta)
   =
   C(X_t,a_{i,t}).
   $$

3. **Reference invariance**

   $$
   R_{i,t-1}(\mathcal T_\delta X_{1:t-1})
   =
   R_{i,t-1}(X_{1:t-1}).
   $$

4. **No absolute coordinate input to $\Delta_\phi$**. That is, $\Delta_\phi$ only sees canonical crops, local correlations, and translation-invariant reference features.

**Claim.**

$$
E^q_{i,t}(\mathcal T_\delta X_{1:t})
=
E^q_{i,t}(X_{1:t})+\delta.
$$

**Proof.** Let

$$
a'_{i,t}=a_{i,t}(\mathcal T_\delta X_{1:t}).
$$

By anchor equivariance,

$$
a'_{i,t}=a_{i,t}+\delta.
$$

Then

$$
\begin{aligned}
E^q_{i,t}(\mathcal T_\delta X_{1:t})
&=
a'_{i,t}
+
\Delta_\phi
\left(
C(\mathcal T_\delta X_t,a'_{i,t}),
R'_{i,t-1}
\right)\\
&=
a_{i,t}+\delta
+
\Delta_\phi
\left(
C(\mathcal T_\delta X_t,a_{i,t}+\delta),
R_{i,t-1}
\right)\\
&=
a_{i,t}+\delta
+
\Delta_\phi
\left(
C(X_t,a_{i,t}),
R_{i,t-1}
\right)\\
&=
E^q_{i,t}(X_{1:t})+\delta.
\end{aligned}
$$

Thus the posterior position is exactly translation equivariant.

#### 16.4.2 Approximate theorem: posterior offset encoder

**Assumptions.** Let

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C_{i,t},R_{i,t-1}),
$$

and define translated quantities

$$
q'_{i,t}=E^q_{i,t}(\mathcal T_\delta X_{1:t}).
$$

Assume:

$$
\|a'_{i,t}-a_{i,t}-\delta\|
\le
\varepsilon_{\mathrm{anchor}},
$$

$$
\|C(\mathcal T_\delta X_t,a'_{i,t})-C(X_t,a_{i,t})\|
\le
\varepsilon_{\mathrm{crop}},
$$

$$
\|R'_{i,t-1}-R_{i,t-1}\|
\le
\varepsilon_R.
$$

Assume $\Delta_\phi$ is Lipschitz:

$$
\|\Delta_\phi(C_1,R_1)-\Delta_\phi(C_2,R_2)\|
\le
L_C\|C_1-C_2\|+L_R\|R_1-R_2\|.
$$

**Claim.**

$$
\|q'_{i,t}-q_{i,t}-\delta\|
\le
\varepsilon_{\mathrm{anchor}}
+
L_C\varepsilon_{\mathrm{crop}}
+
L_R\varepsilon_R.
$$

**Proof.**

$$
\begin{aligned}
q'_{i,t}-q_{i,t}-\delta
&=
(a'_{i,t}-a_{i,t}-\delta)\\
&\quad+
\Delta_\phi(C',R')
-
\Delta_\phi(C,R).
\end{aligned}
$$

Taking norms and applying the triangle inequality,

$$
\|q'_{i,t}-q_{i,t}-\delta\|
\le
\|a'_{i,t}-a_{i,t}-\delta\|
+
\|\Delta_\phi(C',R')-\Delta_\phi(C,R)\|.
$$

Using the assumptions,

$$
\|q'_{i,t}-q_{i,t}-\delta\|
\le
\varepsilon_{\mathrm{anchor}}
+
L_C\varepsilon_{\mathrm{crop}}
+
L_R\varepsilon_R.
$$

---

### 16.5 Content encoder invariance theorem

Although the main quantity of interest is position, the object content branch also matters because translation can leak into appearance if content is not extracted from canonical crops.

#### Theorem: canonical-crop content encoder is translation invariant

**Assumptions.** Let the content code be

$$
c_i(X_{1:T})
=
\operatorname{Pool}_{t=1}^T
F_c(C(X_t,q_{i,t})),
$$

where $F_c$ is any deterministic feature encoder and $\operatorname{Pool}$ is permutation/time pooling, such as averaging.

Assume

$$
q_{i,t}(\mathcal T_\delta X_{1:T})
=
q_{i,t}(X_{1:T})+\delta,
$$

and crop covariance:

$$
C(\mathcal T_\delta X_t,q_{i,t}+\delta)
=
C(X_t,q_{i,t}).
$$

**Claim.**

$$
c_i(\mathcal T_\delta X_{1:T})
=
c_i(X_{1:T}).
$$

**Proof.** For every $t$,

$$
C(\mathcal T_\delta X_t,q_{i,t}+\delta)
=
C(X_t,q_{i,t}).
$$

Therefore,

$$
F_c(C(\mathcal T_\delta X_t,q_{i,t}+\delta))
=
F_c(C(X_t,q_{i,t})).
$$

Pooling identical inputs gives identical content:

$$
c_i(\mathcal T_\delta X_{1:T})=c_i(X_{1:T}).
$$

---

### 16.6 Decoder equivariance theorem

The decoder theorem is the cleanest part.

#### 16.6.1 Patch warp equivariance lemma

**Assumptions.** Let the fixed-scale warp be

$$
W_{q,S_0}[g](x)
=
g(S_0^{-1}(x-q)).
$$

Assume the translated image action is

$$
(\mathcal T_\delta f)(x)=f(x-\delta).
$$

**Claim.**

$$
W_{q+\delta,S_0}[g]
=
\mathcal T_\delta W_{q,S_0}[g].
$$

**Proof.**

$$
W_{q+\delta,S_0}[g](x)
=
g(S_0^{-1}(x-q-\delta)).
$$

On the other hand,

$$
\begin{aligned}
(\mathcal T_\delta W_{q,S_0}[g])(x)
&=
W_{q,S_0}[g](x-\delta)\\
&=
g(S_0^{-1}(x-\delta-q)).
\end{aligned}
$$

The two expressions are equal. Therefore,

$$
W_{q+\delta,S_0}[g]
=
\mathcal T_\delta W_{q,S_0}[g].
$$

#### 16.6.2 Patch recentering lemma

**Assumptions.** Let the object decoder output a local patch

$$
\tilde g_i(u)=(\tilde\alpha_i(u),\tilde r_i(u)).
$$

Define the local alpha centroid

$$
\mu_i
=
\frac{\int u\,\tilde\alpha_i(u)\,du}
{\int \tilde\alpha_i(u)\,du}.
$$

Define the recentered patch

$$
g_i^{\mathrm{can}}(u)
=
\tilde g_i(u+\mu_i),
$$

and corrected position

$$
q_i^{\mathrm{can}}
=
q_i+S_0\mu_i.
$$

**Claim 1: Rendering is preserved.**

$$
W_{q_i^{\mathrm{can}},S_0}[g_i^{\mathrm{can}}]
=
W_{q_i,S_0}[\tilde g_i].
$$

**Proof.**

$$
\begin{aligned}
W_{q_i^{\mathrm{can}},S_0}[g_i^{\mathrm{can}}](x)
&=
g_i^{\mathrm{can}}(S_0^{-1}(x-q_i-S_0\mu_i))\\
&=
\tilde g_i(S_0^{-1}(x-q_i-S_0\mu_i)+\mu_i)\\
&=
\tilde g_i(S_0^{-1}(x-q_i))\\
&=
W_{q_i,S_0}[\tilde g_i](x).
\end{aligned}
$$

**Claim 2: The canonical local alpha centroid is zero.**

The canonical alpha is

$$
\alpha_i^{\mathrm{can}}(u)=\tilde\alpha_i(u+\mu_i).
$$

Its centroid is

$$
\begin{aligned}
\frac{\int u\,\alpha_i^{\mathrm{can}}(u)\,du}
{\int \alpha_i^{\mathrm{can}}(u)\,du}
&=
\frac{\int u\,\tilde\alpha_i(u+\mu_i)\,du}
{\int \tilde\alpha_i(u+\mu_i)\,du}.
\end{aligned}
$$

Let $v=u+\mu_i$, so $u=v-\mu_i$. Then

$$
\begin{aligned}
\frac{\int (v-\mu_i)\tilde\alpha_i(v)\,dv}
{\int \tilde\alpha_i(v)\,dv}
&=
\frac{\int v\tilde\alpha_i(v)\,dv}
{\int \tilde\alpha_i(v)\,dv}
-
\mu_i\\
&=
\mu_i-\mu_i\\
&=
0.
\end{aligned}
$$

Thus the recentering layer removes the local translation gauge.

#### 16.6.3 Theorem: object-centric decoder equivariance

**Assumptions.** Let the decoder be

$$
G(q,c,b)(x)
=
B_b(x)
+
\mathcal C\left(
\left\{
W_{q_i,S_0}[D(c_i)]
\right\}_{i=1}^K
\right)(x),
$$

where:

1. $S_0$ is fixed;
2. $D(c_i)$ does not depend on $q_i$;
3. object patches are recentered;
4. $\mathcal C$ is translation-equivariant compositing:

   $$
   \mathcal C(\{\mathcal T_\delta O_i\}_i)
   =
   \mathcal T_\delta\mathcal C(\{O_i\}_i);
   $$

5. the background is translation invariant, e.g.

   $$
   B_b(x)=b_0
   $$

   constant, or one is proving foreground-only equivariance.

**Claim.** If $B_b$ is translation invariant, then

$$
G(q+\delta,c,b)
=
\mathcal T_\delta G(q,c,b).
$$

**Proof.** Using the warp lemma,

$$
W_{q_i+\delta,S_0}[D(c_i)]
=
\mathcal T_\delta W_{q_i,S_0}[D(c_i)].
$$

Therefore,

$$
\begin{aligned}
G(q+\delta,c,b)
&=
B_b
+
\mathcal C\left(
\left\{
W_{q_i+\delta,S_0}[D(c_i)]
\right\}_i
\right)\\
&=
B_b
+
\mathcal C\left(
\left\{
\mathcal T_\delta W_{q_i,S_0}[D(c_i)]
\right\}_i
\right)\\
&=
B_b
+
\mathcal T_\delta
\mathcal C\left(
\left\{
W_{q_i,S_0}[D(c_i)]
\right\}_i
\right).
\end{aligned}
$$

If $B_b$ is translation invariant,

$$
B_b=\mathcal T_\delta B_b.
$$

Hence

$$
G(q+\delta,c,b)
=
\mathcal T_\delta
\left[
B_b+
\mathcal C\left(
\left\{
W_{q_i,S_0}[D(c_i)]
\right\}_i
\right)
\right]
=
\mathcal T_\delta G(q,c,b).
$$

#### 16.6.4 Approximate decoder theorem

In finite images with STN interpolation, boundary effects, and imperfect compositing, define

$$
\varepsilon_{\mathrm{dec}}(\delta)
=
\|G(q+\delta,c,b)-\mathcal T_\delta G(q,c,b)\|.
$$

If the implementation has errors

$$
\varepsilon_{\mathrm{STN}},
\quad
\varepsilon_{\mathrm{interp}},
\quad
\varepsilon_{\mathrm{boundary}},
\quad
\varepsilon_{\mathrm{comp}},
\quad
\varepsilon_{\mathrm{bg}},
$$

then by repeated triangle inequalities,

$$
\varepsilon_{\mathrm{dec}}(\delta)
\le
\varepsilon_{\mathrm{STN}}
+
\varepsilon_{\mathrm{interp}}
+
\varepsilon_{\mathrm{boundary}}
+
\varepsilon_{\mathrm{comp}}
+
\varepsilon_{\mathrm{bg}}.
$$

---

### 16.7 Dynamics-prior equivariance theorem

There are two useful variants: a relative-coordinate neural prior and a discrete-Lagrangian prior.

#### 16.7.1 Theorem: relative-coordinate displacement prior

**Assumptions.** Let

$$
v_{i,t}=q_{i,t}-q_{i,t-1}.
$$

Let

$$
R_{i,t}
=
\left(
v_{i,t},
\{q_{j,t}-q_{i,t}\}_{j\ne i},
\{v_{j,t}-v_{i,t}\}_{j\ne i}
\right)
$$

be the relative state of particle $i$. Define

$$
\Delta q_{i,t+1}
=
f_\psi(R_{i,t}),
$$

and

$$
\mu_{i,t+1}(q_{1:K,1:t})
=
q_{i,t}+\Delta q_{i,t+1}.
$$

**Claim.**

$$
\mu_{i,t+1}(q_{1:K,1:t}+\delta)
=
\mu_{i,t+1}(q_{1:K,1:t})+\delta.
$$

**Proof.** Under global translation,

$$
q'_{i,t}=q_{i,t}+\delta.
$$

Velocities are invariant:

$$
v'_{i,t}
=
q'_{i,t}-q'_{i,t-1}
=
(q_{i,t}+\delta)-(q_{i,t-1}+\delta)
=
v_{i,t}.
$$

Relative positions are invariant:

$$
q'_{j,t}-q'_{i,t}
=
(q_{j,t}+\delta)-(q_{i,t}+\delta)
=
q_{j,t}-q_{i,t}.
$$

Relative velocities are invariant:

$$
v'_{j,t}-v'_{i,t}
=
v_{j,t}-v_{i,t}.
$$

Therefore,

$$
R'_{i,t}=R_{i,t},
$$

and

$$
f_\psi(R'_{i,t})=f_\psi(R_{i,t}).
$$

Hence

$$
\begin{aligned}
\mu'_{i,t+1}
&=
q'_{i,t}+f_\psi(R'_{i,t})\\
&=
q_{i,t}+\delta+f_\psi(R_{i,t})\\
&=
\mu_{i,t+1}+\delta.
\end{aligned}
$$

So the mean dynamics is exactly translation equivariant.

#### 16.7.2 Theorem: Gaussian dynamics-prior equivariance

**Assumptions.** Let

$$
p_\psi(q_{t+1}\mid q_{1:t})
=
\mathcal N(\mu_\psi(q_{1:t}),\Sigma_\psi(q_{1:t})).
$$

Assume

$$
\mu_\psi(q_{1:t}+\delta)
=
\mu_\psi(q_{1:t})+\delta,
$$

and

$$
\Sigma_\psi(q_{1:t}+\delta)
=
\Sigma_\psi(q_{1:t}).
$$

Let $\tau_\delta(q)=q+\delta$, and let $\tau_{\delta\#}p$ denote the pushforward of a distribution $p$ under $\tau_\delta$.

**Claim.**

$$
p_\psi(\cdot\mid q_{1:t}+\delta)
=
\tau_{\delta\#}p_\psi(\cdot\mid q_{1:t}).
$$

Equivalently,

$$
p_\psi(q_{t+1}+\delta\mid q_{1:t}+\delta)
=
p_\psi(q_{t+1}\mid q_{1:t}).
$$

**Proof.** If

$$
Y\sim\mathcal N(\mu,\Sigma),
$$

then

$$
Y+\delta\sim\mathcal N(\mu+\delta,\Sigma).
$$

By the assumptions,

$$
p_\psi(\cdot\mid q_{1:t}+\delta)
=
\mathcal N(\mu_\psi(q_{1:t})+\delta,\Sigma_\psi(q_{1:t})).
$$

This is exactly the pushforward of

$$
\mathcal N(\mu_\psi(q_{1:t}),\Sigma_\psi(q_{1:t}))
$$

under $q\mapsto q+\delta$. Therefore,

$$
p_\psi(\cdot\mid q_{1:t}+\delta)
=
\tau_{\delta\#}p_\psi(\cdot\mid q_{1:t}).
$$

#### 16.7.3 Approximate Gaussian dynamics theorem

Assume

$$
\|\mu_\psi(q+\delta)-\mu_\psi(q)-\delta\|
\le
\varepsilon_\mu,
$$

and

$$
\|\Sigma_\psi(q+\delta)-\Sigma_\psi(q)\|_{\mathrm{F}}
\le
\varepsilon_\Sigma.
$$

If covariance eigenvalues are uniformly bounded below,

$$
\Sigma_\psi(q)\succeq \lambda I,
$$

then the Wasserstein distance between the translated and original conditional priors satisfies a bound of the form

$$
W_2
\left(
p_\psi(\cdot\mid q+\delta),
\tau_{\delta\#}p_\psi(\cdot\mid q)
\right)
\le
\varepsilon_\mu
+
C_\lambda \varepsilon_\Sigma.
$$

For Gaussians, this follows from the closed-form formula

$$
W_2^2(\mathcal N(m_1,\Sigma_1),\mathcal N(m_2,\Sigma_2))
=
\|m_1-m_2\|^2
+
\operatorname{tr}
\left(
\Sigma_1+\Sigma_2
-
2(\Sigma_2^{1/2}\Sigma_1\Sigma_2^{1/2})^{1/2}
\right),
$$

and Lipschitz continuity of the matrix square root on positive definite matrices with eigenvalues bounded below.

#### 16.7.4 Theorem: translation-invariant DEL prior

**Assumptions.** Let a discrete Lagrangian satisfy

$$
L_d(q_k+\delta,q_{k+1}+\delta)
=
L_d(q_k,q_{k+1})
$$

for all $\delta$. Define the DEL residual

$$
r_k(q_{k-1},q_k,q_{k+1})
=
D_2L_d(q_{k-1},q_k)
+
D_1L_d(q_k,q_{k+1}).
$$

Assume the implicit equation

$$
r_k(q_{k-1},q_k,q_{k+1})=0
$$

has a locally unique solution

$$
q_{k+1}=F(q_{k-1},q_k).
$$

**Claim.**

$$
F(q_{k-1}+\delta,q_k+\delta)
=
F(q_{k-1},q_k)+\delta.
$$

**Proof.** By translation invariance of $L_d$, its derivatives transform equivariantly:

$$
D_2L_d(q_{k-1}+\delta,q_k+\delta)
=
D_2L_d(q_{k-1},q_k),
$$

and

$$
D_1L_d(q_k+\delta,q_{k+1}+\delta)
=
D_1L_d(q_k,q_{k+1}).
$$

Therefore,

$$
r_k(q_{k-1}+\delta,q_k+\delta,q_{k+1}+\delta)
=
r_k(q_{k-1},q_k,q_{k+1}).
$$

If

$$
q_{k+1}=F(q_{k-1},q_k)
$$

solves the original DEL equation, then

$$
q_{k+1}+\delta
$$

solves the translated DEL equation. By local uniqueness,

$$
F(q_{k-1}+\delta,q_k+\delta)
=
F(q_{k-1},q_k)+\delta.
$$

Thus the DEL transition map is translation equivariant.

---

### 16.8 Full encoder equivariance theorem

The full encoder consists of proposal, assignment/anchor, crop, offset, and content modules.

#### Theorem: full modified encoder is translation equivariant

**Assumptions.** For every object $i$ and time $t$:

1. Proposal is equivariant:

   $$
   P(\mathcal T_\delta X_t)=P(X_t)+\delta.
   $$

2. Assignment/anchor is equivariant:

   $$
   a_{i,t}(\mathcal T_\delta X_{1:t})=a_{i,t}(X_{1:t})+\delta.
   $$

3. Crop is covariant:

   $$
   C(\mathcal T_\delta X_t,a_{i,t}+\delta)=C(X_t,a_{i,t}).
   $$

4. Reference features are invariant:

   $$
   R_{i,t-1}(\mathcal T_\delta X_{1:t-1})
   =
   R_{i,t-1}(X_{1:t-1}).
   $$

5. Offset head receives no absolute coordinate input.

6. Content is extracted from canonical crops.

**Claim.** The full position encoder satisfies

$$
E_q(\mathcal T_\delta X_{1:T})
=
E_q(X_{1:T})+\delta,
$$

and the content encoder satisfies

$$
E_c(\mathcal T_\delta X_{1:T})
=
E_c(X_{1:T}).
$$

**Proof.** The position result follows from the posterior offset theorem applied at every $t$. The content result follows from the content encoder theorem. Therefore, the full encoder is equivariant in position and invariant in content.

#### Approximate full encoder theorem

Suppose for all $i,t$,

$$
\|a'_{i,t}-a_{i,t}-\delta\|\le\varepsilon_{\mathrm{anchor}},
$$

$$
\|C'-C\|\le\varepsilon_{\mathrm{crop}},
$$

$$
\|R'-R\|\le\varepsilon_R,
$$

and $\Delta_\phi$ is Lipschitz. Then

$$
\|E_q(\mathcal T_\delta X)-E_q(X)-\delta\|
\le
\varepsilon_{\mathrm{anchor}}
+
L_C\varepsilon_{\mathrm{crop}}
+
L_R\varepsilon_R.
$$

If the content encoder $F_c$ is $L_c$-Lipschitz, then

$$
\|E_c(\mathcal T_\delta X)-E_c(X)\|
\le
L_c\varepsilon_{\mathrm{crop}}
+
\varepsilon_{\mathrm{pool}}.
$$

---

### 16.9 Full encode-decode equivariance theorem

This is the theorem for the complete autoencoding pipeline.

#### Theorem: modified DDLP autoencoder is translation equivariant

**Assumptions.** Let

$$
A(X)=G(E_q(X),E_c(X),E_b(X))
$$

be the reconstructed image or video.

Assume:

$$
E_q(\mathcal T_\delta X)=E_q(X)+\delta,
$$

$$
E_c(\mathcal T_\delta X)=E_c(X),
$$

$$
E_b(\mathcal T_\delta X)=E_b(X),
$$

and

$$
G(q+\delta,c,b)=\mathcal T_\delta G(q,c,b).
$$

**Claim.**

$$
A(\mathcal T_\delta X)
=
\mathcal T_\delta A(X).
$$

**Proof.**

$$
\begin{aligned}
A(\mathcal T_\delta X)
&=
G(E_q(\mathcal T_\delta X),E_c(\mathcal T_\delta X),E_b(\mathcal T_\delta X))\\
&=
G(E_q(X)+\delta,E_c(X),E_b(X))\\
&=
\mathcal T_\delta G(E_q(X),E_c(X),E_b(X))\\
&=
\mathcal T_\delta A(X).
\end{aligned}
$$

#### Approximate theorem

Assume

$$
\|E_q(\mathcal T_\delta X)-E_q(X)-\delta\|
\le
\varepsilon_q,
$$

$$
\|E_c(\mathcal T_\delta X)-E_c(X)\|
\le
\varepsilon_c,
$$

$$
\|E_b(\mathcal T_\delta X)-E_b(X)\|
\le
\varepsilon_b,
$$

and decoder approximate equivariance

$$
\|G(q+\delta,c,b)-\mathcal T_\delta G(q,c,b)\|
\le
\varepsilon_{\mathrm{dec}}.
$$

Assume $G$ is Lipschitz in its latent arguments:

$$
\|G(q_1,c_1,b_1)-G(q_2,c_2,b_2)\|
\le
L_q\|q_1-q_2\|
+
L_c\|c_1-c_2\|
+
L_b\|b_1-b_2\|.
$$

Then

$$
\|A(\mathcal T_\delta X)-\mathcal T_\delta A(X)\|
\le
L_q\varepsilon_q
+
L_c\varepsilon_c
+
L_b\varepsilon_b
+
\varepsilon_{\mathrm{dec}}.
$$

**Proof.** Let

$$
q=E_q(X),\quad c=E_c(X),\quad b=E_b(X),
$$

and

$$
q'=E_q(\mathcal T_\delta X),\quad c'=E_c(\mathcal T_\delta X),\quad b'=E_b(\mathcal T_\delta X).
$$

Then

$$
\begin{aligned}
&\|G(q',c',b')-\mathcal T_\delta G(q,c,b)\|\\
&\le
\|G(q',c',b')-G(q+\delta,c,b)\|\\
&\quad+
\|G(q+\delta,c,b)-\mathcal T_\delta G(q,c,b)\|.
\end{aligned}
$$

The first term is bounded by Lipschitzness:

$$
L_q\varepsilon_q+L_c\varepsilon_c+L_b\varepsilon_b.
$$

The second term is $\varepsilon_{\mathrm{dec}}$. This proves the result.

---

### 16.10 Full sequential DDLP equivariance theorem

Finally, combine encoder, decoder, and dynamics prior.

#### Theorem: full modified sequential DDLP is translation equivariant

**Assumptions.** The simplified modified DDLP satisfies:

1. proposal equivariance;
2. anchor/assignment equivariance;
3. crop covariance;
4. posterior offset equivariance;
5. content invariance;
6. decoder equivariance;
7. dynamics-prior equivariance:

   $$
   p_\psi(\cdot\mid q_{1:t}+\delta)
   =
   \tau_{\delta\#}p_\psi(\cdot\mid q_{1:t});
   $$

8. background invariance or translation-compatible background.

**Claim.** The full sequential model is translation equivariant in the following sense:

$$
q_{1:T}(\mathcal T_\delta X_{1:T})
=
q_{1:T}(X_{1:T})+\delta,
$$

$$
c(\mathcal T_\delta X_{1:T})
=
c(X_{1:T}),
$$

$$
G(q_{1:T}+\delta,c,b)
=
\mathcal T_\delta G(q_{1:T},c,b),
$$

and

$$
p_\psi(q_{t+1}+\delta\mid q_{1:t}+\delta)
=
p_\psi(q_{t+1}\mid q_{1:t}).
$$

**Proof.** The first statement follows from the full encoder theorem. The second follows from content invariance. The third follows from decoder equivariance applied framewise. The fourth follows from the dynamics-prior theorem. Therefore, every component commutes with the translation action, so the full sequential DDLP architecture is translation equivariant.

#### Approximate full sequential theorem

Let the component errors be:

$$
\varepsilon_{\mathrm{prop}},
\quad
\varepsilon_{\mathrm{anchor}},
\quad
\varepsilon_{\mathrm{crop}},
\quad
\varepsilon_R,
\quad
\varepsilon_c,
\quad
\varepsilon_b,
\quad
\varepsilon_{\mathrm{dec}},
\quad
\varepsilon_{\mathrm{dyn}}.
$$

Then the full model satisfies:

$$
\|E_q(\mathcal T_\delta X)-E_q(X)-\delta\|
\le
\varepsilon_{\mathrm{anchor}}
+
L_C\varepsilon_{\mathrm{crop}}
+
L_R\varepsilon_R,
$$

$$
\|A(\mathcal T_\delta X)-\mathcal T_\delta A(X)\|
\le
L_q\varepsilon_q
+
L_c\varepsilon_c
+
L_b\varepsilon_b
+
\varepsilon_{\mathrm{dec}},
$$

and

$$
W_2\left(
p_\psi(\cdot\mid q+\delta),
\tau_{\delta\#}p_\psi(\cdot\mid q)
\right)
\le
\varepsilon_{\mathrm{dyn}}.
$$

This is the rigorous version of the claim: if each modified submodule is exactly or approximately equivariant, then the composed DDLP encoder, decoder, and dynamics prior are exactly or approximately equivariant.

---

### 16.11 Important limitations of these theorems

These are **equivariance theorems**, not **position-identifiability theorems**.

They prove statements of the form

$$
E_q(\mathcal T_\delta X)=E_q(X)+\delta.
$$

They do not prove

$$
E_q(X)=q^\star(X).
$$

An encoder could be perfectly translation equivariant and still return the wrong landmark, for example a boundary point instead of the object center. For physics guidance, the stronger target remains an identification and error-propagation theorem:

$$
\|\hat q_t-q_t^\star\|\le\varepsilon_q,
\qquad
\|\Delta^2\hat q_t-\Delta^2q_t^\star\|\le\varepsilon_a.
$$

The theorem hierarchy should be:

$$
\boxed{
\text{translation equivariance}
\quad\Rightarrow\quad
\text{better-structured hypothesis class}
}
$$

but not

$$
\boxed{
\text{translation equivariance}
\quad\Rightarrow\quad
\text{position identification}.
}
$$

For identification, one additionally needs object separation, centered masks, one-particle-per-object structure, reconstruction consistency, anti-leakage constraints, and inverse stability of the renderer.

## 17. Soft Assignment Tracking

### 17.0 Purpose and scope

This note describes a **soft differentiable assignment / tracking layer** intended to improve object-identity consistency in DDLP-style object-centric video models. The target setting is a rendered physical-system dataset with a small number of persistent objects. The goal is to infer object trajectories

$$
Q_{1:T}=\{q_{i,t}\}_{i=1,t=1}^{K,T},
\qquad q_{i,t}\in\mathbb R^2,
$$

such that the same slot index $i$ corresponds to the same physical object throughout a sequence.

The proposed layer is designed to complement, not necessarily replace, the DDLP-native tracking posterior. DDLP already uses important tracking biases: anchors, local crops, cross-correlation-like features, and offset prediction. However, these mechanisms mainly perform **local anchor refinement**. They do not explicitly solve the global data-association problem:

$$
\text{which current-frame proposal belongs to which persistent object identity?}
$$

The proposed layer introduces an explicit, differentiable, approximately one-to-one assignment matrix

$$
A_t\in[0,1]^{K\times K}
$$

that maps an unordered set of current-frame object proposals to persistent identity-indexed tracks.

The central construction is

$$
A_t=\operatorname{Sinkhorn}(\ell_t/\tau),
$$

followed by

$$
q_{i,t}=\sum_{j=1}^K A_{ij,t}p_{j,t},
$$

where $p_{j,t}$ are unordered or weakly ordered current-frame proposals, and $q_{i,t}$ is the identity-consistent position for track $i$ at time $t$.

The easiest way to optimize this layer is **implicit optimization**: insert it into the amortized posterior computation and train the whole model with the usual DDLP/sequential ELBO. Gradients from reconstruction and prior-posterior KL terms flow through $A_t$ into its logits and parameters. Explicit auxiliary losses can be added later if identity switches persist, but they are not the first required step.

---

### 17.1 Identity consistency as a sequence-level requirement

In object-centric video modelling, object labels are arbitrary across different videos. Therefore, identity consistency should not mean that slot $1$ always corresponds to a specific global semantic object across the whole dataset. Instead, it means that within a single sequence there should exist one global permutation of slots that aligns inferred tracks with physical objects across all time.

Let $q^\star_{j,t}$ be the true physical object trajectory, and let $\hat q_{i,t}$ be the inferred trajectory. Identity consistency means that there exists a single permutation $\Pi\in S_K$ such that

$$
\hat q_{i,t}\approx q^\star_{\Pi(i),t}
\qquad \forall i,t.
$$

The failure mode is a time-dependent permutation

$$
\Pi_t,
$$

such that

$$
\hat q_{i,t}\approx q^\star_{\Pi_t(i),t},
\qquad \Pi_t\neq \Pi_{t+1}.
$$

This produces identity switches. Even if frame reconstruction remains accurate, the latent trajectory becomes dynamically discontinuous. This is particularly damaging for system identification, because dynamics priors and physics losses act on the inferred trajectories $q_{i,t}$.

---

### 17.2 Current DDLP-style tracking and its limitation

A simplified abstraction of DDLP-native tracking is

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}),
$$

where:

- $a_{i,t}$ is an anchor for object $i$ at time $t$;
- $C(X_t,a_{i,t})$ is a crop around the anchor;
- $R_{i,t-1}$ is previous-frame information, such as a previous crop, template, or correlation feature;
- $\Delta_\phi$ predicts a local offset from the anchor.

This is an effective local tracking mechanism. It says: given an approximate location for object $i$, crop around that location and refine it.

However, this does not explicitly solve the problem of assigning current-frame detections/proposals to persistent identities. In difficult cases, such as close interactions, crossings, visually identical bodies, or noisy proposals, there may be multiple candidate positions in the current frame. A local tracker can attach to the wrong object if the anchor is ambiguous or if two objects enter the same local search region.

Thus the native tracking bias is best understood as

$$
\boxed{\text{local anchor refinement}.}
$$

The proposed assignment layer adds

$$
\boxed{\text{global differentiable data association}.}
$$

---

### 17.3 Proposal set and identity-indexed tracks

At each frame $t$, suppose an equivariant proposal network or detector produces a set of candidate object positions

$$
P_t=\{p_{j,t}\}_{j=1}^K,
\qquad p_{j,t}\in\mathbb R^2.
$$

The index $j$ is a proposal index. It should not be trusted as a persistent object identity. For example, a detector may output

$$
p_{1,t}\approx \text{object B},
\qquad
p_{2,t}\approx \text{object A},
$$

even if track $1$ previously corresponded to object A and track $2$ to object B.

The goal is to construct identity-indexed positions

$$
Q_t=\{q_{i,t}\}_{i=1}^K
$$

where $i$ is a persistent track identity.

The soft assignment layer introduces a matrix

$$
A_t\in[0,1]^{K\times K},
$$

where

$$
A_{ij,t}
$$

is the degree to which current-frame proposal $p_{j,t}$ is assigned to persistent track $i$.

Then

$$
\boxed{
q_{i,t}=\sum_{j=1}^K A_{ij,t}p_{j,t}.
}
$$

In matrix form, if $P_t\in\mathbb R^{K\times 2}$ has rows $p_{j,t}^\top$, and $Q_t\in\mathbb R^{K\times 2}$ has rows $q_{i,t}^\top$, then

$$
\boxed{
Q_t=A_tP_t.
}
$$

If $A_t$ is close to a permutation matrix, this operation simply reorders the proposals into persistent identity order. If $A_t$ is soft, it provides a differentiable relaxation of that reordering.

---

### 17.4 Semantic meaning of the assignment matrix

The row index $i$ corresponds to the previous/persistent object track. The column index $j$ corresponds to a current-frame proposal.

Thus

$$
A_{ij,t}\approx 1
$$

means

$$
\text{proposal }j\text{ at time }t\text{ belongs to track }i.
$$

Off-diagonal entries are not necessarily errors. They are necessary whenever the proposal ordering does not match the persistent track ordering.

For two objects, the assignment

$$
A_t\approx
\begin{pmatrix}
0 & 1\\
1 & 0
\end{pmatrix}
$$

means:

- proposal $2$ belongs to track $1$;
- proposal $1$ belongs to track $2$.

This is exactly the kind of correction needed when detector/proposal ordering is unstable.

---

### 17.5 Assignment logits

The assignment logits should combine at least two cues:

1. **motion consistency**: a current proposal should be close to where the dynamics or tracker predicts track $i$ should be;
2. **appearance/content consistency**: the proposal should look like the object previously assigned to track $i$.

A useful form is

$$
\boxed{
\ell_{ij,t}
=
-\frac{\|p_{j,t}-\mu^{\mathrm{dyn}}_{i,t}\|^2}{2\sigma_q^2}
+
\beta\operatorname{sim}(r_{i,t-1},e_{j,t}).
}
$$

Here:

- $\mu^{\mathrm{dyn}}_{i,t}$ is a predicted location for track $i$ at time $t$;
- $e_{j,t}$ is a feature extracted around proposal $p_{j,t}$;
- $r_{i,t-1}$ is a persistent memory/template for track $i$ from previous frames;
- $\operatorname{sim}(\cdot,\cdot)$ is a similarity function, such as cosine similarity;
- $\sigma_q$ controls how strongly spatial proximity is weighted;
- $\beta$ controls how strongly appearance similarity is weighted.

The dynamics prediction may be as simple as constant velocity:

$$
\mu^{\mathrm{dyn}}_{i,t}
=
q_{i,t-1}+(q_{i,t-1}-q_{i,t-2}),
$$

or may come from a learned dynamics prior:

$$
\mu^{\mathrm{dyn}}_{i,t}
=F_\eta(Q_{1:t-1})_i.
$$

The proposal feature can be computed as

$$
e_{j,t}=E_{\mathrm{crop}}(C(X_t,p_{j,t})),
$$

where $C(X_t,p_{j,t})$ denotes a canonical crop around the proposal. The object memory can be updated by an exponential moving average:

$$
r_{i,t}=(1-\alpha)r_{i,t-1}+\alpha e_{i,t}^{\mathrm{assigned}},
$$

where

$$
e_{i,t}^{\mathrm{assigned}}=\sum_j A_{ij,t}e_{j,t}.
$$

The variables $e_{j,t}$ and $r_{i,t}$ are auxiliary tracking features. They need not be treated as new physical latent variables in the generative model. Their purpose is to stabilize identity assignment.

---

### 17.6 Sinkhorn normalization

The logits $\ell_t\in\mathbb R^{K\times K}$ are converted into a soft assignment matrix using Sinkhorn normalization:

$$
\boxed{
A_t=\operatorname{Sinkhorn}(\ell_t/\tau).
}
$$

The temperature $\tau>0$ controls assignment sharpness. Lower $\tau$ makes $A_t$ closer to a permutation matrix; higher $\tau$ makes it more diffuse.

Sinkhorn normalization approximately projects positive scores onto the Birkhoff polytope:

$$
\mathcal B_K
=
\{A\in\mathbb R_+^{K\times K}:A\mathbf 1=\mathbf 1,
A^\top\mathbf 1=\mathbf 1\}.
$$

The constraints mean:

$$
\sum_j A_{ij,t}=1
\qquad \text{for each track }i,
$$

and

$$
\sum_i A_{ij,t}=1
\qquad \text{for each proposal }j.
$$

Thus every track receives one proposal softly, and every proposal is used by one track softly. This is the differentiable relaxation of a one-to-one bipartite matching.

The computational order is:

1. generate proposals $p_{j,t}$ and features $e_{j,t}$;
2. compute logits $\ell_{ij,t}$;
3. compute normalized assignment $A_t=\operatorname{Sinkhorn}(\ell_t/\tau)$;
4. compute identity-indexed positions $q_{i,t}=\sum_jA_{ij,t}p_{j,t}$;
5. optionally refine with a local DDLP-style offset.

---

### 17.7 Optional local refinement after assignment

The assignment layer can be used to generate identity-consistent anchors

$$
a_{i,t}=\sum_j A_{ij,t}p_{j,t}.
$$

Then one can keep the DDLP-native local-offset refinement:

$$
\boxed{
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}).
}
$$

This hybrid is often preferable to replacing DDLP tracking entirely. The assignment layer solves global data association, while the local offset encoder provides sub-pixel refinement and local visual correction.

The full posterior-side computation becomes:

$$
P_t=\operatorname{Proposal}_\phi(X_t),
$$

$$
\ell_{ij,t}
=
-\frac{\|p_{j,t}-\mu^{\mathrm{dyn}}_{i,t}\|^2}{2\sigma_q^2}
+
\beta\operatorname{sim}(r_{i,t-1},e_{j,t}),
$$

$$
A_t=\operatorname{Sinkhorn}(\ell_t/\tau),
$$

$$
a_{i,t}=\sum_j A_{ij,t}p_{j,t},
$$

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}).
$$

This preserves the useful DDLP tracking structure while adding explicit global association.

---

### 17.8 Relation to DDLP-native tracking

The native DDLP tracking posterior can be summarized as:

$$
\text{previous/current anchor}
\longrightarrow
\text{local crop/correlation}
\longrightarrow
\text{offset prediction}.
$$

The proposed layer adds:

$$
\text{current proposals}
\longrightarrow
\text{global track-to-proposal assignment}
\longrightarrow
\text{identity-indexed anchors}.
$$

Therefore, the proposed layer is stronger for identity consistency for several reasons.

#### 17.8.1 It explicitly separates detection and identity assignment

Framewise proposals answer:

$$
\text{where are the objects in this frame?}
$$

The assignment layer answers:

$$
\text{which proposal belongs to which persistent track?}
$$

DDLP-native tracking entangles these two operations inside local anchor refinement.

#### 17.8.2 It imposes approximate one-to-one matching

The Sinkhorn constraints prevent multiple tracks from collapsing onto the same proposal and prevent one proposal from being assigned to many tracks:

$$
A_t\mathbf 1=\mathbf 1,
\qquad
A_t^\top\mathbf 1=\mathbf 1.
$$

This is a stronger global constraint than independent local offset prediction.

#### 17.8.3 It can correct unstable proposal ordering

If detector order changes across frames, the assignment matrix can represent that reordering explicitly. Native tracking has no explicit assignment matrix and may therefore rely on fragile slot-index continuity.

#### 17.8.4 It combines dynamics and appearance cues

The logit

$$
\ell_{ij,t}
=
-\frac{\|p_{j,t}-\mu^{\mathrm{dyn}}_{i,t}\|^2}{2\sigma_q^2}
+
\beta\operatorname{sim}(r_{i,t-1},e_{j,t})
$$

uses both motion and appearance. This is useful because identity can be preserved by appearance when objects are visually distinct, and by dynamics when objects are visually identical.

#### 17.8.5 It is more robust to crossings and close interactions

When objects are close, local crops can be ambiguous. A global assignment compares all tracks to all proposals before deciding. This makes identity switches less likely, provided the proposal set remains reliable.

---

### 17.9 Limitations and caveats

The layer is stronger than DDLP-native tracking for data association, but it does not guarantee perfect identity consistency.

#### 17.9.1 Dependence on proposal quality

If the proposal set misses an object, duplicates an object, or contains poor candidates, assignment cannot recover the correct track.

#### 17.9.2 Diffuse assignments can produce non-object positions

If

$$
A_{i1,t}=A_{i2,t}=0.5,
$$

then

$$
q_{i,t}=0.5p_{1,t}+0.5p_{2,t},
$$

which may lie between two objects. Therefore assignments should usually be encouraged to become sharp through low temperature, annealing, entropy control, or hard matching at evaluation time.

#### 17.9.3 Appearance may be uninformative for identical objects

For visually identical bodies, the appearance similarity term

$$
\operatorname{sim}(r_{i,t-1},e_{j,t})
$$

may not distinguish identities. In that case, dynamics and temporal continuity must dominate.

#### 17.9.4 It adds architectural complexity

The layer requires proposals, proposal features, track memories, assignment logits, Sinkhorn normalization, and possibly memory updates. This is more complex than native DDLP tracking.

---

### 17.10 Implicit optimization inside the DDLP / sequential ELBO

The easiest way to optimize the parameters of this layer is to treat it as part of the amortized posterior network.

That is, instead of introducing a new supervised tracking loss, define

$$
Q_{1:T}=F_\phi(X_{1:T})
$$

where $F_\phi$ includes:

1. proposal generation;
2. feature extraction;
3. assignment-logit computation;
4. Sinkhorn normalization;
5. identity-indexed position construction;
6. optional local offset refinement.

Then train the DDLP model using the standard sequential ELBO:

$$
\mathcal L_{\mathrm{ELBO}}
=
\mathbb E_{q_\phi(Z_{1:T}\mid X_{1:T})}
\left[
\sum_{t=1}^T \log p_\psi(X_t\mid Z_t)
\right]
-
\sum_{t=1}^T
D_{\mathrm{KL}}
\left(
q_\phi(Z_t\mid X_{\leq t},Z_{<t})
\|p_\eta(Z_t\mid Z_{<t})
\right).
$$

Here

$$
Z_t=(Q_t,C_t,B_t)
$$

or in a simplified version

$$
Z_t=(Q_t,C,B).
$$

The assignment parameters are optimized implicitly because gradients flow through

$$
A_t\rightarrow Q_t\rightarrow \log p_\psi(X_t\mid Z_t),
$$

and through

$$
A_t\rightarrow Q_t\rightarrow \log p_\eta(Z_t\mid Z_{<t}).
$$

Thus reconstruction rewards assignments that place objects where they reconstruct the frame well, while the dynamics KL rewards assignments that produce predictable, temporally consistent trajectories.

This is the simplest implementation:

$$
\boxed{
\text{no explicit auxiliary assignment loss is required initially.}
}
$$

The layer is trained implicitly as part of the posterior inference network.

---

### 17.11 Why implicit optimization is the preferred first step

Implicit optimization is preferred initially for three reasons.

#### 17.11.1 It preserves the original variational objective

The model remains close to the DDLP/sequential VAE formalism. The assignment layer is just an architectural component of the posterior.

#### 17.11.2 It avoids hand-tuning auxiliary identity losses

Auxiliary losses such as switch penalties, entropy penalties, or contrastive identity losses introduce additional hyperparameters. Implicit optimization first tests whether the standard reconstruction and dynamics KL terms are already sufficient.

#### 17.11.3 It gives a clean ablation

One can compare:

$$
\text{DDLP-native tracking}
$$

against

$$
\text{DDLP + soft assignment tracking}
$$

under the same ELBO objective. If identity consistency improves, the gain can be attributed to the architecture rather than to extra losses.

---

### 17.12 Optional ELBO-native explicit assignment formulation

If implicit optimization is insufficient, one can include assignment variables in an augmented ELBO.

Introduce a relaxed assignment latent

$$
A_t\in\mathcal B_K.
$$

The posterior becomes

$$
q_\phi(A_{1:T},Q_{1:T},C,B\mid X_{1:T})
=
q_\phi(C,B\mid X)
\prod_t q_\phi(A_t\mid X_{\leq t},A_{<t})
\prod_t \delta(Q_t-A_tP_t).
$$

Then add an assignment prior

$$
p_\gamma(A_t\mid A_{t-1})
\propto
\exp\left(-\lambda_{\mathrm{sw}}\|A_t-A_{t-1}\|_F^2\right).
$$

The ELBO contains

$$
\sum_t \mathbb E_q[\log p_\gamma(A_t\mid A_{t-1})]
-
\sum_t \mathbb E_q[\log q_\phi(A_t\mid X_{\leq t},A_{<t})].
$$

The usual switch penalty

$$
\sum_t\|A_t-A_{t-1}\|_F^2
$$

then becomes the negative log-density of a sticky assignment prior, rather than an arbitrary auxiliary term.

However, this explicit assignment-ELBO formulation is more complex and should be treated as a second-stage refinement. The recommended first implementation remains implicit optimization through the standard ELBO.

---

### 17.13 Diagnostics for identity consistency

Reconstruction alone does not reveal identity switches. The following diagnostics should be tracked.

#### 17.13.1 Global-vs-framewise matching gap

If ground-truth object states are available, compute

$$
E_{\mathrm{global}}
=
\min_{\Pi\in S_K}
\sum_{i,t}\|\hat q_{i,t}-q^\star_{\Pi(i),t}\|^2,
$$

and

$$
E_{\mathrm{frame}}
=
\sum_t
\min_{\Pi_t\in S_K}
\sum_i\|\hat q_{i,t}-q^\star_{\Pi_t(i),t}\|^2.
$$

The gap

$$
E_{\mathrm{global}}-E_{\mathrm{frame}}
$$

measures identity inconsistency. A large gap means framewise positions are accurate but track identity is unstable.

#### 17.13.2 Switch count

Infer the best framewise permutations $\Pi_t$ and count

$$
\#\{t:\Pi_t\neq\Pi_{t-1}\}.
$$

#### 17.13.3 Assignment entropy

Measure

$$
H(A_t)=-\sum_{i,j}A_{ij,t}\log A_{ij,t}.
$$

High entropy indicates ambiguous assignment.

#### 17.13.4 Velocity and acceleration spikes

Identity switches often create spikes in

$$
\|q_{i,t+1}-q_{i,t}\|
$$

or

$$
\|q_{i,t+1}-2q_{i,t}+q_{i,t-1}\|.
$$

These diagnostics are useful even without ground-truth identities.

---

### 17.14 Recommended implementation hierarchy

#### 17.14.1 Stage 1: implicit soft assignment layer

Use

$$
A_t=\operatorname{Sinkhorn}(\ell_t/\tau),
\qquad
q_{i,t}=\sum_jA_{ij,t}p_{j,t},
$$

inside the DDLP posterior and train with the unchanged ELBO.

#### 17.14.2 Stage 2: assignment anchors plus DDLP local offset refinement

Use

$$
a_{i,t}=\sum_jA_{ij,t}p_{j,t},
$$

then

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}).
$$

This is the strongest practical hybrid.

#### 17.14.3 Stage 3: anneal the assignment temperature

Begin with softer assignments and gradually reduce

$$
\tau.
$$

This stabilizes early training and encourages near-permutation assignments later.

#### 17.14.4 Stage 4: add explicit assignment priors only if needed

If identity switches persist, introduce

$$
p_\gamma(A_t\mid A_{t-1})
\propto
\exp(-\lambda_{\mathrm{sw}}\|A_t-A_{t-1}\|_F^2)
$$

inside an augmented ELBO.

#### 17.14.5 Stage 5: hard assignment at evaluation if desired

At evaluation time, one may replace Sinkhorn with Hungarian matching:

$$
A_t\leftarrow \operatorname{Hungarian}(\ell_t),
$$

while keeping Sinkhorn during training for differentiability.

---

### 17.15 Summary

The proposed soft differentiable assignment/tracking layer strengthens DDLP-style tracking by adding explicit global data association. It introduces a matrix

$$
A_t=\operatorname{Sinkhorn}(\ell_t/\tau)
$$

that softly matches current-frame proposals to persistent tracks, and forms identity-indexed positions

$$
q_{i,t}=\sum_jA_{ij,t}p_{j,t}.
$$

Compared with the current DDLP-native tracking posterior, this construction is stronger for identity consistency because it:

1. separates detection from identity assignment;
2. imposes approximate one-to-one matching;
3. can correct unstable proposal ordering;
4. combines motion and appearance cues;
5. can be hybridized with DDLP's local offset refinement.

The easiest optimization strategy is implicit optimization: insert the layer into the amortized posterior and train the model with the usual sequential ELBO. Reconstruction and dynamics KL terms provide gradients through the assignment matrix. If this implicit pressure is insufficient, an explicit assignment prior can later be added inside an augmented ELBO.

## 18. Main Conclusion

In the simplified setting, patch recentering and fixed scale make the **decoder** approximately translation equivariant with respect to the corrected position latent. However, they do not make the **whole DDLP model** translation equivariant.

The main remaining obstacles are:

1. fixed-grid patch-wise keypoint proposals;
2. hard proposal filtering / top-$K$ selection;
3. posterior anchors that are not guaranteed to be equivariant;
4. absolute keypoint embeddings in the offset path;
5. PINT position dynamics depending on absolute positions or non-position attributes;
6. learned particle-index bias that breaks permutation symmetry;
7. background leakage.

The strongest modified architecture is therefore:

$$
\boxed{
\text{fully convolutional or mask-centroid proposals}
+\text{soft assignment tracking}
+\text{local-offset posterior}
+\text{recentered fixed-scale decoder}
+\text{relative-coordinate position dynamics prior}.
}
$$

This architecture gives a defensible approximate translation-equivariance claim on finite images and an exact claim in an idealized continuous/no-boundary setting. The equivariance proof is compositional: proposal equivariance, anchor equivariance, crop covariance, offset equivariance, decoder equivariance, and dynamics-prior equivariance combine to yield full model equivariance. In implementation, the result is approximate because of finite grids, interpolation, boundary effects, optimization error, and possible assignment discontinuities.

The resulting theorem is useful but should not be confused with a position-identifiability theorem. Translation equivariance states that the inferred position transforms correctly under global image translations:

$$
E_q(\mathcal T_\delta X)\approx E_q(X)+\delta.
$$

It does not by itself prove that

$$
E_q(X)\approx q^\star(X).
$$

For the downstream physics-guidance objective, the stronger target remains:

$$
\|\hat q_t-q_t^\star\|\le\varepsilon_q,
\qquad
\|\Delta^2\hat q_t-\Delta^2q_t^\star\|\le\varepsilon_a.
$$

The modifications in this document are therefore best interpreted as architectural restrictions that make such an identification theorem more plausible by reducing leakage channels and making the position latent the natural geometric carrier of object translation.

## Sources consulted

- Official DDLP repository: <https://github.com/taldatech/ddlp>
- `models.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/models.py>
- `modules/modules.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/modules/modules.py>
- `modules/dynamics_modules.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/modules/dynamics_modules.py>
- `utils/util_func.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/utils/util_func.py>
- DDLP OpenReview page: <https://openreview.net/forum?id=Wqn8zirthg>
- DDLP arXiv/ar5iv text: <https://arxiv.org/abs/2306.05957>, <https://ar5iv.labs.arxiv.org/html/2306.05957>
