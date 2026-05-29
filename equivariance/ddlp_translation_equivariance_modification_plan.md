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

In the original DLPv2/DDLP formulation, a foreground latent particle includes:

$$
z_{i,t}=(z^{\mathrm{pos}}_{i,t},z^{\mathrm{scale}}_{i,t},z^{\mathrm{depth}}_{i,t},z^{\mathrm{obj\_on}}_{i,t},z^{\mathrm{feat}}_{i,t}).
$$

The current code reflects this structure: the foreground model predicts position, offset, scale, object-on/transparency, depth, and features; the object decoder produces RGBA patches; and the dynamics module projects and predicts multiple particle attributes.

### Desired simplified latent

Use

$$
z_{i,t}=(q_{i,t},c_i),
$$

or, if content is framewise encoded before temporal pooling,

$$
z_{i,t}=(q_{i,t},c_{i,t}),\qquad c_{i,t}\approx c_i.
$$

Set

$$
z^{\mathrm{scale}}_{i,t}=S_0,
\qquad
z^{\mathrm{depth}}_{i,t}=0,
\qquad
z^{\mathrm{obj\_on}}_{i,t}=1.
$$

### Required code-level changes

Modify or bypass:

- `ParticleAttributeEncoder` heads for `scale_xy_head`, `obj_on_head`, and `depth_head`;
- corresponding posterior outputs `mu_scale`, `logvar_scale`, `obj_on_a`, `obj_on_b`, `mu_depth`, `logvar_depth`;
- corresponding reparameterizations in `FgDLP.encode_all`;
- corresponding KL terms in the training objective;
- `get_objects_alpha_rgb_with_depth` and depth/object-on based alpha compositing;
- PINT projections and output heads for non-position attributes.

### Ranking of options

1. **Most effective: remove scale/depth/object-on from the computational graph.**
   - Exact architectural simplification.
   - Best for theory because there are fewer leakage paths.

2. **Second best: keep dummy tensors but set constants and zero KL weights.**
   - Easier engineering if the code expects these tensors.
   - Less clean because unused branches may still accidentally affect computation.

3. **Least effective: keep the branches and regularize them to constants.**
   - Only approximate.
   - Leaves motion leakage channels in the model.

### Theoretical consequence

Removing non-position attributes reduces the hypothesis space. In the simplified model, the only time-varying object variable available to explain object translation is $q_{i,t}$. This is necessary, although not sufficient, for identifying $q_{i,t}$ as a true image-plane position.

---

## 2. Keypoint proposal / image-conditioned position prior

### Relevant current sub-modules

- `VariationalKeyPointPatchEncoder`
- `ImagePatcher`
- `KeyPointCNNOriginal`
- `AlternativeSpatialSoftmaxKP`
- `FgDLP.encode_prior`
- `ParticleFilterMixer` when `filtering_heuristic == 'none'`
- top-$K$ filtering by variance, distance, random selection, or no filtering

### Current implementation

The current DLP/DLPv2 proposal mechanism is patch-wise. The image is divided into fixed patches. A CNN is applied to each patch, followed by a spatial-softmax operation that produces local keypoint coordinates. These local coordinates are converted to global image coordinates by adding the fixed patch origin.

Mathematically, for patch $m$,

$$
P_m(X_t)
\mapsto
h_m=\operatorname{CNN}_\theta(P_m(X_t))
\mapsto
\mu_m=\sum_{u\in\Omega_{\mathrm{patch}}}u\,\operatorname{softmax}(h_m)(u),
$$

and then

$$
p_{m,t}=a_m+S_{\mathrm{patch}}\mu_m,
$$

where $a_m$ is the fixed patch origin.

This module is not merely a softmax operation. The spatial softmax is deterministic, but the heatmap on which it acts is produced by a neural network.

### Equivariance issue

For exact translation equivariance, one would like

$$
\operatorname{Proposal}(\mathcal T_\delta X)
=
\operatorname{Proposal}(X)+\delta.
$$

A fixed patch grid generally violates this. If the object moves across a patch boundary under $\mathcal T_\delta$, then the content is processed by a different patch CNN instance / patch coordinate frame, and top-$K$ filtering may select a different proposal. Thus, the patch-wise proposal is at best piecewise approximately equivariant away from patch boundaries.

### Ranked modifications

#### 1. Most effective: replace patch-wise proposals with a fully convolutional heatmap or mask-to-centroid detector

Use a fully convolutional detector:

$$
h_i(x)=\operatorname{CNN}_\theta(X)(x),
\qquad
q_i=\sum_x x\,\operatorname{softmax}(h_i)(x).
$$

Or a mask-to-centroid extractor:

$$
m_i(x)=\operatorname{SegNet}_i(X)(x),
\qquad
q_i=\frac{\sum_x x\,m_i(x)}{\sum_x m_i(x)+\varepsilon}.
$$

If the mask network is translation equivariant,

$$
m_i(\mathcal T_\delta X)(x)=m_i(X)(x-\delta),
$$

then the centroid satisfies

$$
q_i(\mathcal T_\delta X)=q_i(X)+\delta.
$$

**Equivariance status:** exact in the continuous idealization; approximate on finite grids due to padding, boundaries, and interpolation.

**Difference from current implementation:** removes the fixed patch-grid proposal and top-$K$ patch selection.

#### 2. Strong practical option: keep dense proposals but replace hard top-$K$ by soft equivariant assignment

Let the proposal set be

$$
\mathcal P_t=\{p_{j,t}\}_{j=1}^M.
$$

Use a soft assignment to tracks:

$$
\pi_{ij,t}
\propto
\exp\left(
-\frac{\|p_{j,t}-\mu^\psi_{i,t}\|^2}{2\sigma_q^2}
+
\operatorname{sim}(r_{i,t-1},\operatorname{Crop}(X_t,p_{j,t}))
\right),
$$

$$
a_{i,t}=\sum_j\pi_{ij,t}p_{j,t}.
$$

Here $\mu^\psi_{i,t}$ is a dynamics-predicted anchor and $r_{i,t-1}$ is a reference object representation.

**Equivariance status:** approximate, provided the proposal set transforms approximately equivariantly and assignment uses only relative distances and appearance similarities.

**Difference from current implementation:** replaces hard filtering with differentiable track-conditioned assignment.

#### 3. Moderate option: keep the patch-wise proposal, but increase overlap and remove hard discontinuities

Use overlapping patches, soft aggregation, and no hard top-$K$. This reduces but does not eliminate grid effects.

**Equivariance status:** approximate; still not theorem-clean.

#### 4. Least effective: keep current patch-wise proposal and top-$K$

This is closest to current DDLP but weakest for equivariance. It can work empirically in small-motion regimes, but it does not support a strong translation-equivariance theorem.

### Assumptions for approximate equivariance

- Objects remain away from image boundaries.
- Translations are small relative to patch size if patch-wise proposals are retained.
- Top-$K$ filtering does not change selected identities under small translations.
- Padding is consistent.

---

## 3. Tracking posterior and posterior offset encoder

### Relevant current sub-modules

- `FgDLP.encode_all`
- `ParticleAttributeEncoder`
- `spatial_transform`
- `generate_correlation_maps`
- `x_head`, `y_head`
- optional scale/depth/object-on heads
- optional encoder attention and absolute keypoint positional embedding
- `cropped_objects_prev`
- `scale_prev`

### Current implementation

The tracking posterior uses an anchor $z^{\mathrm{base}}_{i,t}$, crops around that anchor, optionally uses previous object crops to generate cross-correlation maps, and predicts an offset:

$$
q_{i,t}=z^{\mathrm{base}}_{i,t}+\Delta q_{i,t}.
$$

In the code, this appears as

$$
\mu_{\mathrm{tot}}=z_{\mathrm{base}}+\mu_{\mathrm{offset}}.
$$

The current implementation can also predict scale, depth, and object-on variables from the same particle-attribute encoder. If encoder attention is enabled, the model may add absolute keypoint positional embeddings to particle features.

### Correct equivariant abstraction

A more general anchor-based posterior is

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}),
$$

where:

- $a_{i,t}$ is an anchor for object $i$ at time $t$;
- $C(X_t,a_{i,t})$ is a local crop around the anchor;
- $R_{i,t-1}$ is previous-frame information, such as a crop, template, content code, or correlation feature;
- $\Delta_\phi$ predicts a local offset relative to the anchor.

The anchor can be:

$$
a_{i,t}=q_{i,t-1}
$$

for small-motion tracking,

$$
a_{i,t}=q_{i,t-1}+f_\psi(q_{1:K,t-1},q_{1:K,t-2})
$$

for dynamics-predicted tracking, or

$$
a_{i,t}=\operatorname{Assign}(\operatorname{Proposal}(X_t),\mu^\psi_{1:K,t},R_{1:K,t-1})
$$

for a proposal-plus-tracking scheme.

### Important correction: crop covariance is not temporal tracking

The crop operator can satisfy

$$
C(\mathcal T_\delta X,q+\delta)(u)=C(X,q)(u).
$$

This is a spatial covariance property for the same image under global translation. It does **not** guarantee that cropping two different frames at the same position will contain the object if the object has moved far between frames.

The local-offset tracking model assumes either:

$$
\|q^\star_{i,t}-a_{i,t}\|\le r_{\mathrm{crop}}-r_{\mathrm{object}},
$$

or a better anchor $a_{i,t}$ obtained from dynamics prediction or current-frame proposals.

### Ranked modifications

#### 1. Most effective: equivariant anchor + local offset + soft assignment

Use current-frame proposals and previous-frame identity information:

$$
\mathcal P_t=\operatorname{Proposal}(X_t),
\qquad
\mu^\psi_{i,t}=q_{i,t-1}+f_\psi(q_{t-1},q_{t-2}),
$$

$$
a_{i,t}=\sum_j\pi_{ij,t}p_{j,t},
$$

where $\pi_{ij,t}$ depends on relative distances and appearance/template similarity.

Then

$$
q_{i,t}=a_{i,t}+\Delta_\phi(C(X_t,a_{i,t}),R_{i,t-1}).
$$

**Equivariance status:** approximate to strong approximate, depending on proposal equivariance and assignment stability.

**Difference from current implementation:** makes anchoring explicitly track-conditioned and differentiable rather than relying only on patch prior/top-$K$ or previous anchor.

#### 2. Strong small-motion option: previous-position anchor with local offset

$$
q_{i,t}=q_{i,t-1}+\Delta_\phi(C(X_t,q_{i,t-1}),C(X_{t-1},q_{i,t-1})).
$$

**Equivariance status:** approximate under bounded inter-frame motion and crop covariance.

**Difference from current implementation:** removes patch proposals after initialization and uses pure tracking.

**Limitation:** fails when objects move outside the local search window.

#### 3. Practical DDLP-compatible option: keep current tracking posterior but remove absolute-coordinate leakage

Keep DDLP's cross-correlation idea but enforce:

- fixed crop scale $S_0$;
- no scale/depth/object-on heads;
- no absolute keypoint positional embeddings in the position-offset path;
- offset head sees only local crops, local correlation maps, or relative information;
- posterior covariance predicted only from local features.

**Equivariance status:** approximate.

#### 4. Least effective: current posterior with absolute positional embeddings and full attribute heads

This is weakest for translation equivariance because the offset can depend on absolute location and non-position variables can absorb motion.

### Theoretical property

If:

$$
a_{i,t}(\mathcal T_\delta X_{1:t})=a_{i,t}(X_{1:t})+\delta,
$$

and

$$
C(\mathcal T_\delta X_t,a_{i,t}+\delta)=C(X_t,a_{i,t}),
$$

and $\Delta_\phi$ receives no absolute coordinate input, then

$$
q_{i,t}(\mathcal T_\delta X_{1:t})=q_{i,t}(X_{1:t})+\delta.
$$

This is exact in a continuous/no-boundary idealization and approximate with finite-grid STNs.

---

## 4. Crop operator and STN implementation

### Relevant current sub-modules

- `spatial_transform` in `utils/util_func.py`
- STN-based cropping inside `ParticleAttributeEncoder`
- STN-based patch placement inside `translate_patches`

### Desired crop covariance

Define

$$
C(X,q)(u)=X(q+S_0u),\qquad u\in[-1,1]^2.
$$

Then

$$
C(\mathcal T_\delta X,q+\delta)(u)=C(X,q)(u),
$$

provided the crop is away from boundaries and interpolation is ideal.

### Ranked modifications

#### 1. Most effective: fixed-scale STN with canonical local coordinates and no absolute coordinate channels

Use fixed $S_0$ and crop only as a function of $(X,q)$:

$$
C(X,q)=\operatorname{STNCrop}(X,q,S_0).
$$

Do not concatenate $q$ or Fourier features of $q$ to the offset network.

**Equivariance status:** exact in continuous idealization; approximate in implementation.

#### 2. Strong practical option: use equivariance augmentation/losses

Train with random translations $\delta$ and penalize:

$$
\mathcal L_{\mathrm{crop\text{-}eq}}
=
\|C(\mathcal T_\delta X,q+\delta)-C(X,q)\|^2.
$$

For the offset network:

$$
\mathcal L_{\Delta\text{-}eq}
=
\|\Delta_\phi(C(\mathcal T_\delta X,q+\delta))-\Delta_\phi(C(X,q))\|^2.
$$

**Equivariance status:** learned approximate equivariance.

#### 3. Exact discrete option: integer-pixel crop/shift with circular or consistent padding

For exact finite-grid equivariance, restrict $\delta$ to integer-pixel translations and implement cropping/shifting using discrete indexing rather than bilinear interpolation.

**Equivariance status:** exact for the chosen discrete group, away from boundary complications if circular padding is used.

**Limitation:** less flexible and less compatible with continuous coordinate latents.

### Practical assumptions

- Crops do not touch image boundaries.
- The anchor is close enough that the target object is inside the crop.
- Padding is consistent.
- Scale is fixed.

---

## 5. Object feature/content encoder

### Relevant current sub-modules

- `ParticleFeaturesEncoder`
- STN crop around refined position
- optional encoder attention
- feature posterior heads for `mu_features`, `logvar_features`
- `cropped_objects`

### Current implementation

After the position is refined, the model crops around the inferred position and encodes object appearance features. In the full model, these features can be frame-dependent and are later decoded into object patches.

### Desired modification

For rendered conservative systems with static object appearance, use a sequence-static content code:

$$
c_i=\operatorname{Pool}_{t}\,E_c(C(X_t,q_{i,t})).
$$

Then decode each frame with the same $c_i$:

$$
\hat X_t=G_\theta(q_{1:K,t},c_{1:K},b).
$$

### Ranked modifications

#### 1. Most effective: sequence-static content code with temporal pooling

$$
c_i=\frac1T\sum_t E_c(C(X_t,q_{i,t})).
$$

or with attention pooling over valid/non-occluded crops.

**Equivariance status:** content becomes translation invariant if crops are translation covariant.

**Difference from current implementation:** prevents frame-to-frame motion from being encoded as changing appearance.

#### 2. Strong option: per-frame features with temporal consistency penalty

Allow $c_{i,t}$, but penalize:

$$
\mathcal L_{\mathrm{static\text{-}c}}
=\sum_{i,t}\|c_{i,t+1}-c_{i,t}\|^2.
$$

**Equivariance status:** approximate; less clean than static content.

#### 3. Least effective: unconstrained per-frame features

This permits leakage: object motion or patch miscentering can be absorbed by changing appearance.

### Theoretical property

If content is static and extracted from canonical crops, then the only time-varying variable available for object translation is $q_{i,t}$. This supports position identifiability and decoder translation equivariance.

---

## 6. Object decoder and patch recentering

### Relevant current sub-modules

- `ObjectDecoderCNN`
- `FgDLP.get_objects_alpha_rgb`
- `FgDLP.translate_patches`
- `spatial_transform`
- `FgDLP.decode_objects`
- `FgDLP.decode_all`

### Current implementation

The object decoder maps visual features to local RGBA patches, then `translate_patches` places them on the full canvas at the particle position using an STN. With scale disabled, this placement should use a fixed scale $S_0$.

### Core problem: translation gauge

Without recentering, the same rendered image can be produced by shifting content inside the local patch and compensating in the global position:

$$
W_{q+S_0\mu,S_0}[g(\cdot+\mu)](x)=W_{q,S_0}[g](x).
$$

Thus $q$ need not equal the object centroid.

### Required modification: patch recentering

Let the decoded local patch be

$$
\tilde g_i(u)=(\tilde \alpha_i(u),\tilde r_i(u)).
$$

Compute the local alpha centroid:

$$
\mu_i=
\frac{\sum_u u\,\tilde\alpha_i(u)}{\sum_u\tilde\alpha_i(u)+\varepsilon}.
$$

Recenter the patch:

$$
g_i^{\mathrm{can}}(u)=\tilde g_i(u+\mu_i),
$$

and update the position:

$$
q_i^{\mathrm{can}}=q_i+S_0\mu_i.
$$

Render with

$$
W_{q_i^{\mathrm{can}},S_0}[g_i^{\mathrm{can}}].
$$

This preserves the rendered image in the continuous idealization but sets the local alpha centroid to zero.

### Ranked modifications

#### 1. Most effective: architectural recentering layer plus fixed scale

Apply recentering every time the object decoder outputs a patch.

**Equivariance status:** decoder becomes approximately translation equivariant with respect to $q_i^{\mathrm{can}}$, up to interpolation/boundaries.

**Difference from current implementation:** removes the position/content translation gauge.

#### 2. Strong option: add centroid penalty without exact recentering

Penalize

$$
\mathcal L_{\mathrm{centroid}}
=\sum_i\|\mu_i\|^2.
$$

**Equivariance status:** approximate and weaker; the model may violate the penalty.

#### 3. Least effective: no recentering

Position remains ambiguous because local patch content can shift.

### Additional requirements

- Object decoder must not receive $q_i$ as input.
- Object decoder can use local canonical coordinates, but not absolute image coordinates.
- Object patches should have nonzero alpha mass and visible boundaries.

---

## 7. Compositing and foreground rendering

### Relevant current sub-modules

- `get_objects_alpha_rgb`
- `get_objects_alpha_rgb_with_depth`
- `decode_objects`
- `decode_all`

### Current implementation

The full model uses alpha, object-on/transparency, and depth to stitch patches:

- object-on gates alpha;
- depth affects an importance map;
- normalized importance weights determine soft compositing.

### Desired simplified compositing

Since depth and occupancy are disabled, use translation-covariant alpha compositing:

$$
F_t(x)=\sum_i \alpha_i(x-q_{i,t})r_i(x-q_{i,t}),
$$

or, under object separation,

$$
F_t(x)=\sum_i W_{q_{i,t},S_0}[\alpha_i r_i](x).
$$

If overlaps are impossible or negligible, this is clean. If overlaps occur, use a deterministic translation-covariant compositing rule independent of absolute location.

### Ranked modifications

#### 1. Most effective: assume object separation and use additive premultiplied alpha compositing

**Equivariance status:** exact in continuous idealization.

#### 2. Strong option: use deterministic shared alpha-over compositing with a fixed ordering only if identities are fixed

This is translation equivariant but may not be permutation equivariant.

#### 3. Least effective: retain learned depth/importance compositing

This reintroduces a non-position attribute that can absorb spatial structure.

### Theoretical property

A shared compositing rule $\mathcal C$ is translation equivariant if

$$
\mathcal C(\{\mathcal T_\delta O_i\}_i)=\mathcal T_\delta \mathcal C(\{O_i\}_i).
$$

Additive compositing satisfies this property under fixed/background-independent weights.

---

## 8. Background model

### Relevant current sub-modules

- background encoder/decoder in the full DLP/DDLP model;
- background latent features;
- background reconstruction path;
- background mask from foreground compositing.

### Equivariance issue

For foreground-object translation with a static camera, the desired property is often:

$$
G(b,\{q_i+\delta,c_i\})
=
B+\mathcal T_\delta F(\{q_i,c_i\}).
$$

The background remains fixed. For full-image translation equivariance, a nonconstant background must also translate:

$$
B'(x)=B(x-\delta).
$$

These are different goals.

### Ranked modifications

#### 1. Most effective for rendered systems: remove background encoder and use fixed constant background

Use

$$
B(x)=b_0,
$$

where $b_0$ is either known or learned as a global dataset parameter.

**Equivariance status:** exact for foreground-only translation equivariance.

**Difference from current implementation:** removes per-sequence background latent, eliminating a leakage channel.

#### 2. Strong option: broadcast per-sequence constant color

Estimate one color vector per sequence:

$$
b=E_{\mathrm{bg}}(X_{1:T})\in\mathbb R^3,
\qquad
B_t(x)=b.
$$

Restrict the decoder to broadcast $b$ spatially.

**Equivariance status:** exact for foreground-only translation equivariance if $b$ is invariant to object translation.

**Risk:** encoder may leak object information into $b$ unless masked or low-dimensional.

#### 3. Moderate option: masked sequence-static background

Use foreground masks to aggregate background evidence:

$$
z_{\mathrm{bg}}
=E_{\mathrm{bg}}\left(\operatorname{Pool}_t[(1-M_t)\odot X_t]\right),
$$

$$
B_t=D_{\mathrm{bg}}(z_{\mathrm{bg}})\quad \forall t.
$$

Add background shuffling / anti-leakage losses.

**Equivariance status:** approximate.

#### 4. Least effective: encode background from the first frame only

This enforces temporal reuse but not anti-leakage. If the first frame contains foreground objects, $z_{\mathrm{bg}}$ can encode object location and appearance.

### Practical recommendation

For rendered conservative-system datasets, use either a fixed background or broadcast-constant background. This is the cleanest way to avoid background absorbing object motion.

---

## 9. PINT dynamics prior

### Relevant current sub-modules

- `DynamicsDLP`
- `ParticleFeatureProjection`
- `ParticleTransformer`
- `CausalSelfAttention`
- `SimpleRelativePositionalBias`
- output heads for position, scale, object-on, depth, features, and background features

### Current implementation

PINT is a causal Transformer over particle-time tokens. It models the temporal prior distribution over particles. In the current implementation, the projection can receive position, scale, object-on, depth, features, and background features. Attention is applied over particle-time tokens, and a learned relative positional bias is added to attention logits. This bias decomposes into a temporal relative bias and a particle-index relative bias.

The particle-index bias has the form

$$
b_p(i-j),
$$

where $i,j$ are particle slot indices. This is not a function of physical relative position $q_j-q_i$.

### Equivariance issue

A generic MLP or Transformer over absolute positions does not guarantee

$$
\mu_\psi(q_{1:t}+\delta)=\mu_\psi(q_{1:t})+\delta.
$$

Moreover, if position prediction attends to appearance/features/depth/scale, the position prior can become entangled with non-position factors. The particle-index bias can break permutation equivariance across identical objects because arbitrary slot order affects the attention logits.

### Ranked modifications

#### 1. Most effective: replace PINT position prior with a relative-coordinate displacement model

Use

$$
v_{i,t}=q_{i,t}-q_{i,t-1},
$$

$$
\Delta q_{i,t+1}
=f_\psi\left(v_{i,t},\{q_{j,t}-q_{i,t},v_{j,t}-v_{i,t}\}_{j\ne i}\right),
$$

$$
\mu_{i,t+1}=q_{i,t}+\Delta q_{i,t+1}.
$$

Then

$$
\mu_\psi(q_{1:t}+\delta)=\mu_\psi(q_{1:t})+\delta.
$$

Use a Gaussian prior:

$$
p_\psi(q_{t+1}\mid q_{1:t})
=\mathcal N(\mu_\psi(q_{1:t}),\Sigma_\psi(\operatorname{rel}(q_{1:t}))).
$$

**Equivariance status:** exact in coordinate algebra; approximate only due to numerical implementation.

**Difference from current implementation:** removes all-attribute tokenization and absolute-coordinate processing.

#### 2. Strong option: keep PINT but feed only relative/invariant tokens and output displacements

Replace token inputs with:

$$
(v_{i,t},\{q_{j,t}-q_{i,t}\}_j,\{v_{j,t}-v_{i,t}\}_j),
$$

or use relative-pair attention.

Output $\Delta q_{i,t+1}$, then add to $q_{i,t}$.

Remove scale/depth/object-on/features from the position-prior path.

**Equivariance status:** exact in principle if all inputs are relative and output is displacement; approximate in implementation.

#### 3. Strong option for physical systems: DEL transition prior

Use a learned discrete Lagrangian $L_{d,\psi}$. The transition solves

$$
D_2L_{d,\psi}(q_{t-1},q_t)
+
D_1L_{d,\psi}(q_t,q_{t+1})=0.
$$

If the mixed Hessian is nonsingular, this defines a local map

$$
q_{t+1}=F_\psi(q_{t-1},q_t).
$$

Use

$$
p_\psi(q_{t+1}\mid q_t,q_{t-1})
=\mathcal N(F_\psi(q_{t-1},q_t),\Sigma_\psi).
$$

To make this translation equivariant, parameterize $L_d$ using relative positions and velocity-like differences, or remove absolute-position dependence when the physics is translation invariant.

**Equivariance status:** exact if the discrete Lagrangian is translation invariant; approximate otherwise.

#### 4. Moderate option: retain current PINT but remove particle-index bias and non-position attributes

Use only position tokens, remove particle-index bias, output displacement instead of absolute position.

**Equivariance status:** approximate unless absolute positions are still passed through generic MLPs.

#### 5. Least effective: retain current all-attribute PINT and add equivariance losses

Add

$$
\mathcal L_{\mathrm{dyn\text{-}eq}}
=
\|\mu_\psi(q_{1:t}+\delta)-\mu_\psi(q_{1:t})-\delta\|^2.
$$

This may improve behavior, but it does not architecturally enforce equivariance.

### Theoretical property

A position prior of the form

$$
q_{i,t+1}=q_{i,t}+f_\psi(\operatorname{rel}(q_{1:K,1:t}))
$$

is translation equivariant because relative inputs are invariant under $q\mapsto q+\delta$, and the final addition of $q_{i,t}$ carries the global translation.

---

## 10. Particle-index bias and permutation equivariance

### Relevant current sub-module

- `SimpleRelativePositionalBias`
- attention logits inside `CausalSelfAttention`

### Current implementation

PINT attention logits have the schematic form

$$
A_{i,t,j,s}=\frac{Q_{i,t}^\top K_{j,s}}{\sqrt d}+b_t(t-s)+b_p(i-j).
$$

The particle component $b_p(i-j)$ is a learned table indexed by slot-index difference.

### Problem

For identical particles, a permutation-equivariant dynamics model should satisfy

$$
F(\Pi q)=\Pi F(q)
$$

for every permutation $\Pi$. But under permutation,

$$
b_p(i-j)\mapsto b_p(\Pi(i)-\Pi(j)),
$$

which is not generally equal to $b_p(i-j)$. Therefore the model can develop slot-index-specific interaction patterns.

This does not directly break spatial translation equivariance, because $i-j$ is unchanged under $q_i\mapsto q_i+\delta$. However, it can indirectly damage position consistency by encouraging arbitrary slot conventions, especially near crossings or interactions of identical objects.

### Ranked modifications

#### 1. Most effective: remove particle-index bias entirely

Use temporal bias only:

$$
A_{i,t,j,s}=\frac{Q_{i,t}^\top K_{j,s}}{\sqrt d}+b_t(t-s).
$$

**Permutation status:** attention remains permutation equivariant if token functions are shared and no slot-specific embeddings are used.

#### 2. Strong option: replace index bias with physical relation bias

Use

$$
b_\theta(q_{j,s}-q_{i,t},v_{j,s}-v_{i,t}).
$$

Then the bias is translation invariant and permutation equivariant if $b_\theta$ is shared across pairs.

#### 3. Least effective: retain learned slot-index bias

May work empirically but weakens theoretical claims about identical-object symmetry.

---

## 11. Object decoder independence from position

### Relevant current sub-module

- `ObjectDecoderCNN`

### Required property

The object decoder should be

$$
D_\theta^{\mathrm{obj}}:c_i\mapsto g_i,
$$

not

$$
D_\theta^{\mathrm{obj}}:(c_i,q_i)\mapsto g_i.
$$

### Ranked modifications

#### 1. Most effective: no position input, no absolute coordinate channels

The object decoder receives only canonical content code $c_i$ and local coordinates if needed.

**Equivariance status:** supports decoder equivariance.

#### 2. Moderate option: allow local canonical coordinate channels

The decoder may know local patch coordinates $u\in[-1,1]^2$, but not absolute image position.

**Equivariance status:** still compatible with translation equivariance.

#### 3. Least effective: concatenate $q_i$ or absolute image coordinates

Breaks strict translation equivariance because the decoded object appearance may depend on absolute location.

---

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

## 14. Consolidated implementation roadmap

### Stage 1: decoder-side equivariance

1. Disable depth, occupancy, and scale.
2. Fix patch scale $S_0$.
3. Ensure object decoder receives only content code $c_i$.
4. Insert patch-recentering layer after object decoder.
5. Replace depth/object-on compositing with additive premultiplied alpha compositing.
6. Use fixed or broadcast-constant background.

### Stage 2: posterior-side equivariance

1. Remove non-position attribute heads from `ParticleAttributeEncoder`.
2. Use fixed-scale STN crops.
3. Disable absolute keypoint positional embeddings in the position-offset path.
4. Use local crops/correlation maps only.
5. Use an equivariant anchor:
   - best: proposal-plus-dynamics soft assignment;
   - small-motion: previous-position anchor;
   - weaker: current patch proposal anchor.

### Stage 3: proposal-side equivariance

1. Best: replace patch-wise proposal with fully convolutional heatmap or mask-centroid detector.
2. Second: use dense proposals plus soft track assignment.
3. Third: keep patch proposals but remove hard top-$K$, use overlap/soft aggregation.
4. Last: keep current patch-wise top-$K$, only claim weak approximate equivariance.

### Stage 4: dynamics-prior equivariance

1. Best: replace PINT position prior with relative-coordinate displacement model.
2. Strong: keep PINT architecture but feed only relative tokens and output displacement.
3. Optional physics route: use a translation-invariant DEL transition prior.
4. Remove particle-index bias or replace it with physical relation bias.
5. Remove non-position attributes from the position-prior path.

### Stage 5: validation

Run tests for:

- decoder equivariance;
- encoder/posterior equivariance;
- crop covariance;
- dynamics prior equivariance;
- full reconstruction equivariance;
- identity consistency under object interactions.

---

## 15. Summary table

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

---

## 16. Main conclusion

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
+\text{soft track assignment}
+\text{local-offset posterior}
+\text{recentered fixed-scale decoder}
+\text{relative-coordinate position dynamics prior}.
}
$$

This architecture gives a defensible approximate translation-equivariance claim on finite images, and an exact claim in an idealized continuous/no-boundary setting.

---

## Sources consulted

- Official DDLP repository: <https://github.com/taldatech/ddlp>
- `models.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/models.py>
- `modules/modules.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/modules/modules.py>
- `modules/dynamics_modules.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/modules/dynamics_modules.py>
- `utils/util_func.py`: <https://raw.githubusercontent.com/taldatech/ddlp/main/utils/util_func.py>
- DDLP OpenReview page: <https://openreview.net/forum?id=Wqn8zirthg>
- DDLP arXiv/ar5iv text: <https://arxiv.org/abs/2306.05957>, <https://ar5iv.labs.arxiv.org/html/2306.05957>
