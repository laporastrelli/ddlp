# Frame-Space Auxiliary Model Guidance for Video Diffusion on Rendered Physical Systems

**Purpose.** This note summarizes and extends the technical discussion around the frame-space auxiliary guidance diagram. It has three goals:

1. describe the initial MAP-based auxiliary inference and guidance method, including its mathematical structure, strengths, and weaknesses;
2. formulate a probabilistic version of the method, including posterior choices, inference choices, target distributions, and two main mechanisms for injecting the physics signal: gradient guidance and physics-guided re-noising/re-denoising;
3. identify the main challenges that remain unsolved or only partially solved by the probabilistic reformulation.

The intended reader is familiar with diffusion or flow-based video generation, object-centric representation learning, and Hamiltonian/Lagrangian mechanics.

---

## 0. Notation and problem setting

Let

$$
X_{1:T} = (X_1,\ldots,X_T), \qquad X_t \in \mathbb R^{H\times W\times C}
$$

be a rendered video clip of a conservative physical system. A pixel location is denoted by

$$
p \in \Omega := \{1,\ldots,H\}\times\{1,\ldots,W\}.
$$

For a forecasting problem, we distinguish a context segment and a future segment:

$$
X_{1:T_c} \quad \text{context},
\qquad
X_{T_c+1:T_c+H_f} \quad \text{future forecast window}.
$$

A trained video diffusion model defines an approximate conditional generative distribution

$$
p_{\mathrm{diff}}(X_{T_c+1:T_c+H_f}\mid X_{1:T_c}).
$$

At inference time, the model produces a noisy latent or noisy video variable, denoted generically by

$$
z_s,
$$

at reverse-time noise level or sampler step $s$. The model also produces a clean prediction, denoted

$$
\widehat X_0(z_s).
$$

In a DDPM/DDIM-like sampler, $\widehat X_0(z_s)$ is the predicted clean sample. In a flow-matching sampler, an analogous endpoint prediction or denoised video estimate may be available. The precise sampler details are not essential for the high-level formulation.

The goal is to modify the inference-time sampling process so that generated futures are not only visually plausible under the diffusion prior, but also physically plausible according to an auxiliary physical criterion.

---

# Part I. Initial MAP-based frame-space auxiliary model

## 1. Core idea of the initial diagram

The initial diagram proposes a frame-space auxiliary analyzer whose role is to infer object masks, object-level translations, centroid trajectories, and a physics residual from a video clip. The method can be summarized as

$$
X_{1:T}
\longrightarrow
(M^\star,U^\star)
\longrightarrow
Q^\star
\longrightarrow
\mathcal R_{\mathrm{phys}}(Q^\star)
\longrightarrow
\nabla_X \Psi(X)
\longrightarrow
\text{guided diffusion update}.
$$

Here:

- $M$ denotes a collection of soft masks;
- $U$ denotes a collection of optical-flow or object-motion variables;
- $Q$ denotes object centroid trajectories extracted from the masks;
- $\mathcal R_{\mathrm{phys}}$ denotes a physics inconsistency residual, often based on a learned discrete Lagrangian;
- $\Psi(X)$ denotes the scalar auxiliary guidance objective applied to the generated video.

The method is introduced through a posterior factorization:

$$
P_\Theta(M,U\mid X)
\propto
p_{\mathrm{obs},\Theta_{\mathrm{obs}}}(X\mid M,U)
\,p_{\mathrm{cons},\theta}(U,M),
$$

where:

- $p_{\mathrm{obs},\Theta_{\mathrm{obs}}}(X\mid M,U)$ measures whether the inferred masks and flows explain the observed video;
- $p_{\mathrm{cons},\theta}(U,M)$ encodes the conservative physics prior;
- $\Theta=(\Theta_{\mathrm{obs}},\theta)$ collects auxiliary model parameters.

Equivalently, the MAP estimate is obtained by minimizing an energy:

$$
(M^\star,U^\star)
=
\arg\min_{M,U}
\mathcal E(M,U;X,\Theta),
$$

with

$$
\mathcal E(M,U;X,\Theta)
=
\mathcal L_{\mathrm{obs}}(X;M,U)
+
\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}(M,U;\theta).
$$

The test-time guidance objective is then the profiled energy

$$
\Psi_{\mathrm{MAP}}(X)
=
\mathcal E(M^\star(X),U^\star(X);X,\Theta),
$$

or, in a more physics-specific version,

$$
\Psi_{\mathrm{MAP}}(X)
=
\mathcal L_{\mathrm{phys}}(M^\star(X),U^\star(X);\theta).
$$

The diffusion sampler is modified by a gradient step of the schematic form

$$
z_{s-1}
=
\operatorname{BaseStep}(z_s)
-
\gamma_s\nabla_{z_s}\Psi_{\mathrm{MAP}}(\widehat X_0(z_s)),
$$

where

$$
\nabla_{z_s}\Psi_{\mathrm{MAP}}(\widehat X_0(z_s))
=
\left(\frac{\partial \widehat X_0}{\partial z_s}\right)^\top
\nabla_X\Psi_{\mathrm{MAP}}(X)\bigg|_{X=\widehat X_0(z_s)}.
$$

This is a physics-guided correction to the reverse diffusion dynamics.

---

## 2. Auxiliary inference: masks, rigid translations, and centroids

### 2.1 Soft masks

The auxiliary model produces soft object masks. A typical parameterization is

$$
m_{k,t}(p)
=
\operatorname{softmax}_k\,\ell_{k,t}(p),
$$

where $\ell_{k,t}(p)$ is a logit for object or layer $k$ at pixel $p$ and time $t$. Usually the layers include $K$ moving objects and possibly a background layer.

Thus

$$
m_{k,t}(p)\ge 0,
\qquad
\sum_{k=1}^{K+1}m_{k,t}(p)=1.
$$

The masks are image-aligned variables. They do not yet directly define physical state variables, but they can be used to extract object centroids.

### 2.2 Rigid object translations

The diagram assumes a simple object-centric flow model. For object $k$ at time $t$, the object-level translation is

$$
a_{k,t}\in\mathbb R^2.
$$

The pixel-space flow is then represented as a mask-weighted sum of object translations:

$$
v_t(p)
=
\sum_{k=1}^K m_{k,t}(p)a_{k,t}.
$$

This is a layered rigid-translation approximation. It assumes that each moving body is translated as a rigid object between consecutive frames. For rendered disks or particles, this is often reasonable. For rotating, deforming, occluding, or nonrigid objects, it is restrictive.

### 2.3 Centroid extraction

From the masks, one extracts object centroids:

$$
q_{k,t}
=
\frac{\sum_{p\in\Omega}p\,m_{k,t}(p)}{\sum_{p\in\Omega}m_{k,t}(p)+\varepsilon}.
$$

Stacking all object centroids gives

$$
Q_t
=
(q_{1,t},\ldots,q_{K,t})\in\mathbb R^{2K},
$$

and the full trajectory is

$$
Q_{1:T}=(Q_1,\ldots,Q_T).
$$

This is the bridge from image-space variables to mechanics-level variables.

---

## 3. Observation model

The observation term enforces that the inferred masks and flows explain the video. A standard brightness-constancy or warping objective is

$$
\mathcal L_{\mathrm{obs}}(X;M,U)
=
\sum_{t=1}^{T-1}\sum_{p\in\Omega}
\rho\left(
X_{t+1}(p)-X_t(p-v_t(p))
\right),
$$

where $\rho$ is a robust penalty and $X_t(p-v_t(p))$ is evaluated by differentiable interpolation.

Equivalently, using a forward warp, one may write

$$
X_{t+1}(p+v_t(p))\approx X_t(p).
$$

The role of this term is to prevent the auxiliary model from choosing physically plausible but visually irrelevant masks and trajectories. It anchors the inferred variables to the actual frames.

---

## 4. Physics model through a learned discrete Lagrangian

The diagram uses a learned discrete Lagrangian

$$
L_{d,\theta}(Q_t,Q_{t+1}).
$$

For a trajectory satisfying the discrete Euler-Lagrange equations, one has

$$
D_2L_{d,\theta}(Q_{t-1},Q_t)
+
D_1L_{d,\theta}(Q_t,Q_{t+1})
=0.
$$

Define the residual

$$
r_t(Q)
=
D_2L_{d,\theta}(Q_{t-1},Q_t)
+
D_1L_{d,\theta}(Q_t,Q_{t+1}).
$$

Then the physics loss can be written as

$$
\mathcal L_{\mathrm{phys}}(Q_{1:T};\theta)
=
\sum_{t=2}^{T-1}\omega_t\|r_t(Q)\|^2.
$$

Since $Q$ is extracted from $(M,U)$, this becomes

$$
\mathcal L_{\mathrm{phys}}(M,U;\theta)
=
\sum_{t=2}^{T-1}\omega_t
\left\|
D_2L_{d,\theta}(Q_{t-1}(M),Q_t(M))
+
D_1L_{d,\theta}(Q_t(M),Q_{t+1}(M))
\right\|^2.
$$

This is a residual-based physics criterion rather than a direct energy conservation criterion.

This distinction is important. The scalar optimization energy

$$
\mathcal E
=
\mathcal L_{\mathrm{obs}}+\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}
$$

is not the physical Hamiltonian energy. It is a negative-log-posterior or auxiliary inference energy. Moreover, a discrete variational system typically preserves symplectic structure and often approximately conserves a modified Hamiltonian, not necessarily the exact continuous-time Hamiltonian.

---

## 5. Forecast-time guidance in the MAP formulation

Given a generated forecast window

$$
\widehat X^{(s)}_{1:T}=\widehat X_0(z_s),
$$

the auxiliary model computes

$$
(M^\star,U^\star)
=
\arg\min_{M,U}\mathcal E(M,U;\widehat X^{(s)},\Theta).
$$

Then one defines

$$
\Psi_{\mathrm{MAP}}(\widehat X^{(s)})
=
\mathcal E(M^\star,U^\star;\widehat X^{(s)},\Theta)
$$

or simply

$$
\Psi_{\mathrm{MAP}}(\widehat X^{(s)})
=
\mathcal L_{\mathrm{phys}}(M^\star,U^\star;\theta).
$$

The guided sampler update is

$$
z_{s-1}
=
\operatorname{BaseStep}(z_s)
-
\gamma_s
\nabla_{z_s}\Psi_{\mathrm{MAP}}(\widehat X_0(z_s)).
$$

This can be interpreted as approximately sampling from a modified target distribution

$$
p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
\propto
p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
\exp\{-\eta \Psi_{\mathrm{MAP}}(X)\}.
$$

In score form,

$$
\nabla_X\log p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
=
\nabla_X\log p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
-
\eta\nabla_X\Psi_{\mathrm{MAP}}(X).
$$

---

## 6. Strengths of the initial MAP idea

### 6.1 It avoids imposing physics directly in raw pixel space

A raw video frame lives in a high-dimensional image space:

$$
X_t\in\mathbb R^{H\times W\times C}.
$$

The physically relevant variables usually live in a much lower-dimensional state space:

$$
Q_t\in\mathbb R^{2K},
$$

possibly with momenta $P_t\in\mathbb R^{2K}$. The auxiliary model creates a differentiable bridge from pixels to physical coordinates:

$$
X_{1:T}\to M_{1:T}\to Q_{1:T}.
$$

This is conceptually much cleaner than defining a conservation loss directly on pixels.

### 6.2 It uses image-aligned intermediate variables

The intermediate variables $m_{k,t}(p)$ and $v_t(p)$ are interpretable. They can be visualized and debugged. Failure can be decomposed into:

1. mask failure;
2. flow failure;
3. centroid extraction failure;
4. learned dynamics failure;
5. sampler-guidance failure.

This interpretability is a significant advantage over an opaque learned physical discriminator.

### 6.3 It can avoid explicit momentum estimation

Momentum estimates such as

$$
P_t\approx m\frac{Q_{t+1}-Q_{t-1}}{2\Delta t}
$$

are noise-sensitive. A discrete Lagrangian residual works directly on position triples:

$$
(Q_{t-1},Q_t,Q_{t+1}).
$$

This can be more stable than constructing velocities or momenta from noisy centroid trajectories.

### 6.4 It is modular

The base video diffusion model does not need to be retrained. The auxiliary model acts as a plug-in test-time correction.

### 6.5 It naturally supports local diagnostics

The residuals

$$
\|r_t(Q)\|^2
$$

are time-local. This means one can diagnose where the generated forecast becomes physically inconsistent.

---

## 7. Weaknesses of the initial MAP idea

### 7.1 MAP inference discards uncertainty

The MAP method uses a single point estimate:

$$
(M^\star,U^\star).
$$

If there are multiple plausible segmentations, identities, or trajectories, the MAP estimate may choose one arbitrarily. The guidance loss then acts as if this single choice were certain.

This is dangerous when there is ambiguity due to:

- object identity permutation;
- partial occlusion;
- blurry generated objects;
- uncertain masks;
- multimodal physical continuations.

### 7.2 The guidance gradient is only as reliable as the auxiliary analyzer

If the generated forecast is poor, the auxiliary inference may also be poor. Then

$$
X\ \text{bad}
\quad\Rightarrow\quad
(M^\star,U^\star)\ \text{bad}
\quad\Rightarrow\quad
\nabla_X\Psi_{\mathrm{MAP}}(X)\ \text{misleading}.
$$

This is the central practical risk of the method.

### 7.3 Differentiating through MAP inference is subtle

Because

$$
\Psi_{\mathrm{MAP}}(X)
=
\mathcal E(M^\star(X),U^\star(X);X,\Theta),
$$

the full derivative is

$$
\nabla_X\Psi_{\mathrm{MAP}}(X)
=
\frac{\partial\mathcal E}{\partial X}
+
\frac{\partial\mathcal E}{\partial M^\star}\frac{\partial M^\star}{\partial X}
+
\frac{\partial\mathcal E}{\partial U^\star}\frac{\partial U^\star}{\partial X}.
$$

If $(M^\star,U^\star)$ is an exact interior minimizer, the envelope theorem gives

$$
\frac{\partial\mathcal E}{\partial M^\star}=0,
\qquad
\frac{\partial\mathcal E}{\partial U^\star}=0,
$$

so that

$$
\nabla_X\Psi_{\mathrm{MAP}}(X)
=
\left.\frac{\partial\mathcal E}{\partial X}\right|_{M^\star,U^\star}.
$$

But in practice $M^\star,U^\star$ are produced by approximate inference, amortized networks, or finite unrolling. Then the envelope simplification may not hold. One must choose among:

- unrolled differentiation;
- implicit differentiation;
- direct amortized backpropagation;
- stop-gradient through inferred variables.

These choices can produce different guidance vector fields.

### 7.4 The learned discrete Lagrangian has gauge and regularity issues

The discrete Lagrangian is not unique. The transformation

$$
L_d(Q_t,Q_{t+1})
\mapsto
L_d(Q_t,Q_{t+1})+F(Q_{t+1})-F(Q_t)
$$

leaves the discrete Euler-Lagrange equations unchanged.

Moreover, to define a well-posed discrete update map, one typically needs a non-degenerate mixed Hessian:

$$
\det D_{12}L_d(Q_t,Q_{t+1})\neq 0.
$$

Without this, the implicit equation

$$
D_2L_d(Q_{t-1},Q_t)+D_1L_d(Q_t,Q_{t+1})=0
$$

may not locally determine $Q_{t+1}$ from $(Q_{t-1},Q_t)$.

### 7.5 Local physics residuals do not guarantee long-horizon correctness

A small local residual

$$
\sum_t\|r_t(Q)\|^2
$$

does not guarantee correct phase, orbit, or long-horizon forecast accuracy. Local consistency is necessary but not sufficient.

### 7.6 Strong gradient guidance can move samples off the diffusion manifold

The base diffusion model implicitly defines a learned video prior. If the guidance step

$$
-\gamma_s\nabla_{z_s}\Psi(X)
$$

is too strong, the sample may move away from regions where the denoiser is reliable. The result can be lower physics residual but worse visual quality.

### 7.7 The proxy objective can be adversarially exploited

The sampler optimizes

$$
\Psi_{\mathrm{MAP}}(X)=\mathcal R_{\mathrm{phys}}(A_\phi(X)),
$$

where $A_\phi$ is the auxiliary analyzer. If $A_\phi$ is imperfect, the model may produce frames that fool the analyzer rather than genuinely improve physical realism.

---

# Part II. Probabilistic reformulation

## 8. Motivation for a probabilistic version

The central limitation of the MAP formulation is that it treats inferred masks, identities, flows, and physical states as certain. A probabilistic formulation instead represents uncertainty explicitly.

The key replacement is

$$
(M^\star,U^\star,Q^\star)
\quad\leadsto\quad
q_\phi(Z\mid X),
$$

where $Z$ denotes latent explanatory variables such as masks, object identities, centroid distributions, flows, or physical states.

The physical guidance objective then becomes an expectation, free energy, or posterior plausibility under this inferred distribution.

A particularly attractive hybrid is not to infer an arbitrary compressed physical state directly. Instead, infer image-aligned stochastic masks or normalized spatial distributions, then deterministically extract physical variables through fixed geometric maps.

---

## 9. Why not directly infer a full abstract physical state posterior?

One could define

$$
q_\phi(S_{1:T}\mid X_{1:T}),
$$

where

$$
S_t=(Q_t,P_t,C_t,M_t,A_t)
$$

contains positions, momenta, content variables, masks, and object identities.

However, if $S_t$ is a generic low-dimensional latent state, this creates an identifiability problem. If a decoder satisfies

$$
X_t=D_\psi(S_t),
$$

then for an invertible transformation $\Phi$,

$$
\widetilde S_t=\Phi(S_t),
\qquad
\widetilde D_\psi(\widetilde S_t)=D_\psi(\Phi^{-1}(\widetilde S_t))
$$

gives the same reconstructed frames. Thus, without strong architectural constraints, the coordinates named “position” or “momentum” may not correspond to physical coordinates.

A full latent-state posterior is justifiable only if strong assumptions are enforced, such as:

1. position enters the decoder only through an explicit translation or pose operator;
2. content variables cannot encode position;
3. the decoder is locally injective in the relevant variables;
4. the dynamics prior restricts the allowed latent trajectories;
5. object identity is temporally consistent up to known permutation symmetries.

A safer alternative is to infer image-aligned variables and extract physics variables from them.

---

## 10. Hybrid probabilistic formulation: posterior over normalized spatial distributions

For each object $k$ and time $t$, define a normalized spatial distribution

$$
\mu_{k,t}\in\Delta^{HW-1},
$$

where

$$
\Delta^{HW-1}
=
\left\{\mu\in\mathbb R^{HW}:\mu(p)\ge 0,\ \sum_{p\in\Omega}\mu(p)=1\right\}.
$$

The extracted centroid is

$$
q_{k,t}
=
\sum_{p\in\Omega}p\,\mu_{k,t}(p).
$$

This map is linear in $\mu_{k,t}$. If the posterior is

$$
q_\phi(\mu_{1:T},I_{1:T}\mid X_{1:T}),
$$

where $I_{1:T}$ denotes object identity or slot-assignment variables, then the posterior over physical positions is induced by

$$
Q_{1:T}=\mathcal C(\mu_{1:T},I_{1:T}).
$$

For a fixed identity assignment, the extraction map is

$$
\mathcal C_k(\mu_{k,t})
=
\sum_p p\,\mu_{k,t}(p).
$$

Because this is linear,

$$
\mathbb E[q_{k,t}\mid X]
=
\sum_p p\,\mathbb E[\mu_{k,t}(p)\mid X],
$$

and

$$
\operatorname{Cov}(q_{k,t}\mid X)
=
\sum_{p,p'}p\,p'^\top
\operatorname{Cov}(\mu_{k,t}(p),\mu_{k,t}(p')\mid X).
$$

This is a major advantage: uncertainty in image-aligned variables propagates cleanly to uncertainty over physical states.

### 10.1 Difference between opacity masks and normalized centroid distributions

A soft opacity mask may be defined by

$$
\alpha_{k,t}(p)=\sigma(\ell_{k,t}(p))\in(0,1).
$$

This does not satisfy a simplex constraint. It gives an occupancy or segmentation probability, not a normalized spatial probability distribution.

A normalized spatial distribution can be obtained by a spatial softmax:

$$
\mu_{k,t}(p)
=
\frac{\exp(\ell_{k,t}(p))}{\sum_{p'}\exp(\ell_{k,t}(p'))}.
$$

Alternatively, one may normalize a positive opacity mask:

$$
\mu_{k,t}(p)
=
\frac{\alpha_{k,t}(p)}{\sum_{p'}\alpha_{k,t}(p')+\varepsilon}.
$$

For a deterministic mask, this gives the usual soft centroid:

$$
q_{k,t}
=
\frac{\sum_p p\,\alpha_{k,t}(p)}{\sum_p\alpha_{k,t}(p)+\varepsilon}.
$$

But if $\alpha$ is random, this ratio is nonlinear. Making $\mu$ the primitive posterior variable avoids this nonlinearity.

### 10.2 Stochastic parameterizations

The posterior over $\mu$ can be parameterized in several ways.

A logistic-normal posterior uses random logits:

$$
\ell_{k,t}=\bar\ell_{k,t}(X)+\sigma_{k,t}(X)\odot\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I),
$$

followed by

$$
\mu_{k,t}=\operatorname{softmax}_p(\ell_{k,t}).
$$

A Dirichlet posterior is another option:

$$
\mu_{k,t}\sim\operatorname{Dirichlet}(\alpha_{k,t}(X)).
$$

A Gumbel-softmax or Concrete distribution may be useful if the model should represent near-discrete object centers.

---

## 11. Posterior factorization choices

There are several possible posterior families. They make different tradeoffs between tractability, expressiveness, and identifiability.

### 11.1 Pure mask posterior

The simplest probabilistic replacement is

$$
q_\phi(\mu_{1:T},I_{1:T}\mid X_{1:T}).
$$

The physical state is induced by

$$
Q_{1:T}=\mathcal C(\mu_{1:T},I_{1:T}).
$$

This is the cleanest formulation if one wants to avoid arbitrary latent compression.

### 11.2 Opacity-plus-centroid posterior

One may separate image reconstruction from centroid extraction:

$$
q_\phi(\alpha_{1:T},\mu_{1:T},I_{1:T}\mid X_{1:T}).
$$

Here:

- $\alpha_{k,t}(p)$ is an opacity/segmentation mask used for explaining pixels;
- $\mu_{k,t}(p)$ is a normalized centroid-mass distribution used for extracting $q_{k,t}$.

This distinction is useful because the pixels belonging to an object and the pixels most informative about its center need not be identical.

### 11.3 Layered inverse-graphics posterior

A more structured model introduces canonical object variables:

$$
Z_t=\{q_{k,t},\theta_{k,t},c_k,s_k,d_{k,t}\}_{k=1}^K,
$$

where $q$ is position, $\theta$ is orientation, $c$ is appearance/content, $s$ is shape, and $d$ is depth or layer order.

The renderer has the form

$$
\widetilde X_t=R_\psi(Z_t).
$$

For pure translations, a generic layered renderer is

$$
\widetilde X_t(p)
=
B(p)+\sum_{k=1}^K m_{k,t}(p)
\left[o_k(p-q_{k,t};c_k)-B(p)\right].
$$

A disk-specific mask would be

$$
m_{k,t}(p)=\sigma\left(\frac{r_k^2-\|p-q_{k,t}\|^2}{\tau_m}\right),
$$

but this assumes disk-like objects. A more general shape model uses a canonical opacity field

$$
\alpha_k(\xi;c_k)\in[0,1]
$$

and a pose map

$$
g_{k,t}(\xi)=R_{\theta_{k,t}}\xi+q_{k,t}.
$$

Then

$$
m_{k,t}(p)=\alpha_k(g_{k,t}^{-1}(p);c_k).
$$

This formulation is more general but introduces more latent variables and stronger identifiability demands.

### 11.4 Dynamics-coupled posterior

A posterior can include dynamics directly:

$$
q_\phi(Q,M,I\mid X)
\propto
q_{\mathrm{vis},\phi}(M,I\mid X)
\,\delta(Q=\mathcal C(M,I))
\,p_{\mathrm{dyn}}(Q).
$$

In practice, this may be approximated by amortized inference followed by gradient refinement:

$$
(M,I)^{(0)}\sim q_{\mathrm{vis},\phi}(M,I\mid X),
$$

then

$$
(M,I)^{(r+1)}
=
(M,I)^{(r)}
-
\eta_r\nabla_{M,I}
\left[
\mathcal L_{\mathrm{obs}}(X;M,I)
+\lambda\mathcal R_{\mathrm{phys}}(\mathcal C(M,I))
\right].
$$

This hybrid combines amortized perception with physical refinement.

---

## 12. Dynamics prior and physical residuals

A probabilistic dynamics prior can be written as

$$
p_{\mathrm{dyn}}(Q_{1:T})
\propto
\exp\{-\mathcal R_{\mathrm{phys}}(Q_{1:T})\}.
$$

The physical residual should be interpretable. It should not merely be an arbitrary learned scalar unless carefully calibrated.

### 12.1 Discrete Euler-Lagrange residual

The main residual is

$$
\mathcal R_{\mathrm{DEL}}(Q)
=
\sum_{t=2}^{T-1}\omega_t
\left\|
D_2L_{d,\theta}(Q_{t-1},Q_t)
+
D_1L_{d,\theta}(Q_t,Q_{t+1})
\right\|_{\Sigma^{-1}}^2.
$$

The norm is

$$
\|x\|_{\Sigma^{-1}}^2=x^\top\Sigma^{-1}x.
$$

This permits uncertainty-aware weighting if different coordinates or time steps have different noise levels.

### 12.2 Nondegeneracy regularization for the learned discrete Lagrangian

Let

$$
A_t=D_{12}L_{d,\theta}(Q_t,Q_{t+1}).
$$

A regular discrete Lagrangian should satisfy

$$
\det A_t\neq 0.
$$

One can add a nondegeneracy penalty:

$$
\mathcal B_{\mathrm{nd}}(A_t)
=
-\log\det(A_t^\top A_t+\varepsilon I),
$$

or a thresholded singular-value penalty:

$$
\mathcal B_{\mathrm{sv}}(A_t)
=
\sum_i
\operatorname{softplus}\left(\frac{\delta-\sigma_i(A_t)}{\beta}\right)^2.
$$

Because $-\log\det(A^\top A+\varepsilon I)$ can encourage excessively large singular values, it should often be paired with a scale penalty:

$$
\mathcal B_{\mathrm{scale}}(A_t)=\|A_t\|_F^2.
$$

A regularized physics residual becomes

$$
\mathcal R_{\mathrm{phys}}(Q)
=
\lambda_{\mathrm{DEL}}\mathcal R_{\mathrm{DEL}}(Q)
+
\lambda_{\mathrm{nd}}\sum_t\mathcal B_{\mathrm{nd}}(A_t)
+
\lambda_{\mathrm{scale}}\sum_t\mathcal B_{\mathrm{scale}}(A_t).
$$

The nondegeneracy term is most important during training of $L_{d,\theta}$. At inference time, it only evaluates regularity along the generated trajectory.

### 12.3 Hamiltonian or invariant residuals

If momenta are available or inferred,

$$
S_t=(Q_t,P_t),
$$

one can define a Hamiltonian residual using a learned Hamiltonian $H_\theta$ and a symplectic integrator $\Phi_{H_\theta,h}$:

$$
\mathcal R_{\mathrm{Ham}}(S)
=
\sum_t
\left\|
S_{t+1}-\Phi_{H_\theta,h}(S_t)
\right\|^2.
$$

Invariant penalties may also be useful:

$$
\mathcal R_H(S)
=
\operatorname{Var}_t[H_\theta(Q_t,P_t)].
$$

For systems with angular momentum conservation,

$$
\mathcal R_L(S)
=
\operatorname{Var}_t
\left[\sum_k Q_{k,t}\times P_{k,t}\right].
$$

However, invariant conservation alone is insufficient. A trajectory can conserve energy while having the wrong phase, wrong orbit, or wrong force law. Dynamics residuals should usually be primary.

---

## 13. Target distribution formulations

The probabilistic formulation enables several increasingly principled target distributions.

### 13.1 Energy-tilted diffusion target

The simplest guided target is

$$
p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
\propto
p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
\exp\{-\eta\Psi(X)\}.
$$

The question becomes how to define $\Psi(X)$.

### 13.2 Expected physical residual

Given a posterior $q_\phi(Z\mid X)$, define

$$
\Psi_{\mathrm{mean}}(X)
=
\mathbb E_{q_\phi(Z\mid X)}
\left[
\mathcal R_{\mathrm{phys}}(\mathcal C(Z))
\right].
$$

This penalizes the average physical inconsistency under the posterior. It is conservative: if the posterior is uncertain and many explanations are physically bad, the score is high.

### 13.3 Marginal physical plausibility / posterior sampling target

Define the event

$$
\mathcal O_{\mathrm{phys}}=1
$$

to mean that the video admits a physically plausible explanation. Then set

$$
p(\mathcal O_{\mathrm{phys}}=1\mid X)
=
\mathbb E_{q_\phi(Z\mid X)}
\left[
\exp\{-\lambda\mathcal R_{\mathrm{phys}}(\mathcal C(Z))\}
\right].
$$

The guided target is

$$
p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
\propto
p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
\,p(\mathcal O_{\mathrm{phys}}=1\mid X).
$$

This gives the guided score

$$
\nabla_X\log p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
=
\nabla_X\log p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
+
\nabla_X\log p(\mathcal O_{\mathrm{phys}}=1\mid X).
$$

This is more principled than adding an arbitrary gradient penalty: it is posterior sampling under an additional physical-plausibility likelihood.

### 13.4 Free-energy objective

The free-energy version is

$$
\Psi_\tau(X)
=
-\tau\log
\mathbb E_{q_\phi(Z\mid X)}
\left[
\exp\left(-\frac{1}{\tau}
\mathcal R_{\mathrm{phys}}(\mathcal C(Z))
\right)
\right].
$$

Let

$$
Z_\tau(X)=
\mathbb E_{q_\phi(Z\mid X)}
\left[
\exp\left(-\frac{1}{\tau}\mathcal R_{\mathrm{phys}}(\mathcal C(Z))\right)
\right].
$$

Then

$$
\Psi_\tau(X)=-\tau\log Z_\tau(X).
$$

The tilted posterior is

$$
\widetilde q_\tau(Z\mid X)
=
\frac{
q_\phi(Z\mid X)
\exp\left(-\mathcal R_{\mathrm{phys}}(\mathcal C(Z))/\tau\right)
}{
Z_\tau(X)
}.
$$

This tilted posterior reweights visually plausible explanations according to physical plausibility.

The variational identity is

$$
\Psi_\tau(X)
=
\min_{\rho(Z)}
\left\{
\mathbb E_{\rho}
[\mathcal R_{\mathrm{phys}}(\mathcal C(Z))]
+
\tau\operatorname{KL}(\rho\|q_\phi(\cdot\mid X))
\right\},
$$

and the minimizer is

$$
\rho^\star(Z)=\widetilde q_\tau(Z\mid X).
$$

Therefore, $\Psi_\tau$ measures the best achievable physical residual after reweighting the posterior while paying a KL cost for moving away from the visual posterior.

As $\tau\to 0$,

$$
\Psi_\tau(X)
\to
\min_{Z\in \operatorname{supp}q_\phi(Z\mid X)}
\mathcal R_{\mathrm{phys}}(\mathcal C(Z)).
$$

As $\tau\to\infty$,

$$
\Psi_\tau(X)
=
\mathbb E[\mathcal R_{\mathrm{phys}}]
-
\frac{1}{2\tau}\operatorname{Var}(\mathcal R_{\mathrm{phys}})
+O(\tau^{-2}).
$$

Thus:

- the expected residual is uncertainty-penalizing;
- the free energy is ambiguity-tolerant and mode-seeking;
- the temperature $\tau$ controls the compromise.

---

## 14. Physics injection mechanism I: gradient guidance

In gradient-guided sampling, one uses

$$
\nabla_X\log p(\mathcal O_{\mathrm{phys}}=1\mid X)
$$

or equivalently

$$
-\nabla_X\Psi_\tau(X)
$$

as an additional guidance vector.

For Monte Carlo samples

$$
Z^{(r)}\sim q_\phi(Z\mid X),\qquad r=1,\ldots,R,
$$

define

$$
R^{(r)}=\mathcal R_{\mathrm{phys}}(\mathcal C(Z^{(r)})).
$$

A Monte Carlo estimate of the physical plausibility is

$$
\widehat G(X)
=
\frac{1}{R}\sum_{r=1}^R\exp\{-\lambda R^{(r)}\}.
$$

Then

$$
\nabla_X\log \widehat G(X)
$$

can be backpropagated through the reparameterized samples $Z^{(r)}=g_\phi(X,\epsilon^{(r)})$.

For the free-energy version, define weights

$$
w_r
=
\frac{\exp(-R^{(r)}/\tau)}{\sum_{j=1}^R\exp(-R^{(j)}/\tau)}.
$$

Ignoring explicit score-function terms for notational simplicity, the gradient behaves like a weighted average

$$
\nabla_X\Psi_\tau(X)
\approx
\sum_{r=1}^R w_r\nabla_X R^{(r)}.
$$

Low-residual posterior samples get larger weights. This is the operational meaning of the tilted posterior.

The reverse sampler then uses

$$
z_{s-1}
=
\operatorname{BaseStep}(z_s)
+\gamma_s
\left(\frac{\partial \widehat X_0}{\partial z_s}\right)^\top
\nabla_X\log p(\mathcal O_{\mathrm{phys}}=1\mid X)
\bigg|_{X=\widehat X_0(z_s)}.
$$

Equivalently, in energy form,

$$
z_{s-1}
=
\operatorname{BaseStep}(z_s)
-
\gamma_s
\left(\frac{\partial \widehat X_0}{\partial z_s}\right)^\top
\nabla_X\Psi_\tau(X)
\bigg|_{X=\widehat X_0(z_s)}.
$$

### 14.1 Confidence-weighted guidance

Let

$$
\Sigma_{k,t}(X)=\operatorname{Cov}(q_{k,t}\mid X).
$$

A confidence weight can be defined by

$$
w_{k,t}^{\mathrm{conf}}(X)
=
\exp\{-\alpha\operatorname{tr}\Sigma_{k,t}(X)\}.
$$

Then the residual can be weighted as

$$
\mathcal R_{\mathrm{phys}}^{\mathrm{conf}}(Q)
=
\sum_t
w_t^{\mathrm{conf}}(X)
\|r_t(Q)\|^2.
$$

Thus guidance weakens when the inferred state is uncertain.

This is one of the main advantages of the probabilistic formulation.

---

## 15. Physics injection mechanism II: physics-guided re-noising and re-denoising

An alternative to direct gradient guidance is to use the physics residual to identify suspicious regions or time windows, then re-noise and re-denoise them using the base video generator.

This is inspired by recent self-refinement ideas in video sampling, especially methods that perturb a clean prediction back to a noisier state and let the model denoise it again. The physics-guided variant changes the refinement criterion: instead of refining only regions of model-internal uncertainty or self-inconsistency, refine regions whose inferred physical residual is high.

Let

$$
\widehat X^{(0)}_{1:T}
$$

be the initially generated forecast. At refinement iteration $j$, we have

$$
\widehat X^{(j)}_{1:T}.
$$

Infer

$$
q_\phi(Z\mid \widehat X^{(j)}).
$$

Compute local residual scores, for example

$$
c_t^{(j)}
=
\mathbb E_{q_\phi(Z\mid \widehat X^{(j)})}
\left[
\|r_t(\mathcal C(Z))\|^2
\right].
$$

Object-local scores can be defined as

$$
c_{k,t}^{(j)}
=
\mathbb E
\left[
\|r_{k,t}(\mathcal C(Z))\|^2
\mid \widehat X^{(j)}
\right].
$$

A spatiotemporal refinement mask can then be built as

$$
R_t^{(j)}(p)
=
\sum_k
\sigma\left(\frac{c_{k,t}^{(j)}-\tau_c}{\beta}\right)
\mathbb E[m_{k,t}(p)\mid \widehat X^{(j)}].
$$

The selected regions are re-noised:

$$
\widetilde X_s^{(j)}
=(1-R^{(j)})\odot \widehat X^{(j)}
+R^{(j)}\odot
\left(
\sqrt{\bar\alpha_s}\widehat X^{(j)}
+
\sqrt{1-\bar\alpha_s}\epsilon
\right),
$$

where $\epsilon\sim\mathcal N(0,I)$.

Then the video model denoises again:

$$
\widehat X^{(j+1)}
=
\operatorname{Denoise}_\theta(\widetilde X_s^{(j)};X_{\mathrm{ctx}}).
$$

An accept/reject criterion can be used:

$$
A(\widehat X)
=
\log p(\mathcal O_{\mathrm{phys}}=1\mid \widehat X)
-\beta_{\mathrm{vis}}\mathcal D_{\mathrm{vis}}(\widehat X,\widehat X^{(0)}),
$$

where $\mathcal D_{\mathrm{vis}}$ prevents excessive visual deviation from the initial sample or context.

Accept if

$$
A(\widehat X^{(j+1)})>A(\widehat X^{(j)}),
$$

or use a Metropolis-style rule:

$$
P(\text{accept})
=
\min\left\{1,
\exp(A(\widehat X^{(j+1)})-A(\widehat X^{(j)}))
\right\}.
$$

### 15.1 Why re-noising may be safer than raw gradient guidance

Raw gradient guidance performs

$$
X\leftarrow X-\eta\nabla_X\Psi(X).
$$

This can create adversarial pixel perturbations or off-manifold artifacts. Re-noising and re-denoising instead asks the base video model to repair suspicious regions. The correction remains closer to the learned video prior.

Thus, the physics signal is used as a selection or scoring mechanism rather than as a direct pixel-space force.

### 15.2 Population-based version

Generate candidates

$$
\widehat X^{(1)},\ldots,\widehat X^{(N)}\sim p_{\mathrm{diff}}(\cdot\mid X_{\mathrm{ctx}}).
$$

Assign weights

$$
w_i
\propto
p(\mathcal O_{\mathrm{phys}}=1\mid \widehat X^{(i)}).
$$

Resample candidates proportional to $w_i$, re-noise high-residual windows, and denoise again. This approximates sampling from

$$
p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
\propto
p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
p(\mathcal O_{\mathrm{phys}}=1\mid X).
$$

This sequential-Monte-Carlo-like view is especially attractive when the physics objective is non-smooth or when differentiating through the auxiliary posterior is unreliable.

---

## 16. Physics injection mechanism III: transport- or warp-consistent guidance

A further improvement is to constrain guidance to directions consistent with object motion or frame warping.

Suppose object $k$ moves by $\delta q_{k,t}$. The induced first-order change in the image is approximately

$$
\delta X_t(p)
\approx
-\sum_k m_{k,t}(p)\nabla X_t(p)^\top\delta q_{k,t}.
$$

Thus a physically meaningful image perturbation lies in the tangent space of the renderer or warp manifold. Instead of applying an arbitrary pixel-space gradient

$$
g_X=\nabla_X\Psi(X),
$$

one can project it onto the transport-consistent tangent space:

$$
g_X^{\mathrm{proj}}=P_{\mathcal T_X}g_X.
$$

For object-centric warps,

$$
W_tX_t(p)=X_t(p-u_t(p)),
\qquad
u_t(p)=\sum_km_{k,t}(p)a_{k,t}.
$$

One may add a transport consistency term

$$
\mathcal L_{\mathrm{warp}}(X,M,U)
=
\sum_{t,p}
\rho\left(X_{t+1}(p)-X_t(p-u_t(p))\right),
$$

or an equivariance-style consistency term for the denoiser:

$$
\mathcal L_{\mathrm{eq}}(X_s)
=
\left\|D_s(WX_s)-WD_s(X_s)\right\|^2.
$$

This kind of term is inspired by warping-based diffusion approaches for video inverse problems. Its role here would not be to replace the physics objective, but to stabilize the physical guidance direction by forcing it to respect coherent motion.

---

## 17. Advantages of the probabilistic formulation

### 17.1 Uncertainty-aware guidance

The model no longer treats a single mask or trajectory as certain. Instead, it can weight the guidance by posterior uncertainty:

$$
\operatorname{Cov}(Q_t\mid X),
\qquad
H(M_t\mid X),
\qquad
\operatorname{Var}(\mathcal R_{\mathrm{phys}}\mid X).
$$

Guidance can be weakened when the physical state estimate is unreliable.

### 17.2 Cleaner Bayesian target distribution

Instead of a heuristic loss, one obtains

$$
p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
\propto
p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
\,p(\mathcal O_{\mathrm{phys}}=1\mid X).
$$

The added term has the interpretation of a physical-plausibility likelihood.

### 17.3 Ambiguity-tolerant treatment of masks and identities

If there are multiple plausible object assignments, the free-energy or marginal plausibility objective can integrate over them:

$$
\mathbb E_{q_\phi(Z\mid X)}[e^{-\lambda\mathcal R(Z)}].
$$

This is superior to committing to a single MAP assignment.

### 17.4 Better handling of object identity uncertainty

The posterior can explicitly include identity variables:

$$
I_{1:T}\in\mathfrak S_K^T,
$$

where $\mathfrak S_K$ is the permutation group over $K$ object slots. The physical residual can be marginalized over possible identity assignments instead of being destroyed by a single slot swap.

### 17.5 Reduced identifiability burden via image-aligned variables

Inferring $\mu_{k,t}$ or masks is not trivial, but it is more geometrically anchored than inferring an arbitrary latent coordinate. The map

$$
q_{k,t}=\sum_p p\mu_{k,t}(p)
$$

uses the known image coordinate system. This reduces the burden on latent identifiability.

### 17.6 Localized refinement

The probabilistic residual can be made local in object and time:

$$
c_{k,t}=\mathbb E[\|r_{k,t}\|^2\mid X].
$$

This supports targeted re-noising/re-denoising rather than global modification.

### 17.7 Reduced risk of adversarial gradients

Re-noising/re-denoising and warp-projected guidance can reduce the risk of arbitrary pixel-space optimization against an imperfect auxiliary analyzer.

---

# Part III. Challenges that remain potentially unsolved

## 18. Unsupervised physical-state recovery remains non-identifiable without assumptions

Even with a posterior over masks, unsupervised recovery of physically meaningful variables is not guaranteed.

If the model is too flexible, it can explain the same frames with different latent decompositions. To obtain identifiable positions, one likely needs strong restrictions:

- static or simple background;
- object-centric compositional rendering;
- position enters only through spatial translation or pose;
- appearance cannot encode position;
- no severe occlusions or overlaps, unless explicitly modeled;
- temporal consistency or identity constraints.

Without such assumptions, the problem is mathematically non-identifiable.

This is one of the most fundamental unresolved challenges.

---

## 19. The posterior must be calibrated, not merely stochastic

A stochastic posterior is useful only if its uncertainty is meaningful. If the model outputs high-entropy masks for the wrong reasons, or low-entropy masks when it is wrong, uncertainty-aware guidance will be misleading.

The method requires calibration of quantities such as

$$
q_\phi(\mu\mid X),
\qquad
\operatorname{Cov}(q_{k,t}\mid X),
\qquad
p(\mathcal O_{\mathrm{phys}}=1\mid X).
$$

Poor calibration can make the probabilistic method no better than MAP.

---

## 20. The auxiliary posterior is most fragile exactly when guidance is most needed

When the generated video is physically wrong or visually degraded, the auxiliary posterior may also fail:

$$
\widehat X\ \text{off manifold}
\quad\Rightarrow\quad
q_\phi(Z\mid \widehat X)\ \text{unreliable}
\quad\Rightarrow\quad
\text{bad guidance or bad refinement decisions}.
$$

This is not solved by making the posterior probabilistic. The model must be trained or adapted to generated and partially denoised samples.

One possible training objective is consistency under diffusion-like corruptions:

$$
\mathcal L_{\mathrm{cons}}
=
\mathbb E_s
D_{\mathrm{KL}}\left(
q_\phi(Z\mid X_0)\,
\|\,
q_\phi(Z\mid \widehat X_0(z_s))
\right).
$$

But this requires access to realistic generated samples and careful training design.

---

## 21. Differentiating through posterior inference remains difficult

For gradient guidance, one needs

$$
\nabla_X\log
\mathbb E_{q_\phi(Z\mid X)}[e^{-\lambda\mathcal R(Z)}].
$$

This derivative contains two dependencies:

1. the explicit dependence of $\mathcal R$ on $X$ through $Z=g_\phi(X,\epsilon)$;
2. the dependence of the posterior density $q_\phi(Z\mid X)$ on $X$.

Reparameterization can handle some cases, but discrete identity variables may require score-function estimators, relaxations, or enumeration. These can be high variance or biased.

---

## 22. Free-energy objectives can be too optimistic

The free-energy objective

$$
\Psi_\tau(X)=-\tau\log\mathbb E[e^{-\mathcal R/\tau}]
$$

is robust to ambiguity, but it can be exploited by spurious low-residual posterior modes.

If the posterior assigns even a small amount of mass to an incorrect but low-residual explanation, then for small $\tau$ that mode can dominate. Therefore, temperature selection is critical.

A practical method may need both:

$$
\mathbb E[\mathcal R]
\quad\text{and}\quad
-\tau\log\mathbb E[e^{-\mathcal R/\tau}],
$$

or a risk-sensitive criterion such as a quantile or CVaR-like residual.

---

## 23. Learned dynamics priors can generalize poorly

A learned discrete Lagrangian may fit the training trajectories but fail off-distribution. Since generated forecasts are precisely the inputs where the prior is used for correction, this is dangerous.

The learned $L_{d,\theta}$ must be tested for:

- residual accuracy on held-out true trajectories;
- robustness to noisy centroids;
- regularity of $D_{12}L_d$;
- stability of the induced discrete flow;
- meaningful extrapolation beyond the training state distribution.

Gauge non-identifiability is not necessarily fatal, but degeneracy of the induced equations is.

---

## 24. Local physical consistency does not guarantee global forecast correctness

Even if

$$
\|r_t(Q)\|\approx 0
$$

for all local triples, the long-horizon forecast can still have wrong phase or wrong orbit. This is especially true for orbital or chaotic systems.

For a system with flow map $\Phi^t$, an initial error evolves as

$$
\delta z_t\approx D\Phi^t(z_0)\delta z_0.
$$

In a chaotic system,

$$
\|\delta z_t\|\sim e^{\lambda t}\|\delta z_0\|,
\qquad \lambda>0.
$$

Therefore, exact long-horizon trajectory forecasting may be impossible beyond a finite horizon. The correct target may be distributional physical plausibility rather than pointwise trajectory matching.

---

## 25. Guidance can still conflict with the diffusion prior

The guided target is

$$
p_{\mathrm{guided}}(X)
\propto
p_{\mathrm{diff}}(X)p(\mathcal O_{\mathrm{phys}}=1\mid X).
$$

If the physical likelihood is too sharp, it can dominate the diffusion prior and cause artifacts. If it is too weak, it has no effect.

This creates a difficult tuning problem involving:

$$
\lambda,
\quad
\tau,
\quad
\gamma_s,
\quad
\lambda_{\mathrm{phys}},
\quad
\text{refinement noise level},
\quad
\text{acceptance threshold}.
$$

---

## 26. Re-noising/re-denoising introduces new design choices

Physics-guided refinement avoids some issues of raw gradients, but introduces others:

- How large should the refinement mask be?
- Should selection be object-local, time-local, or window-local?
- How much noise should be added?
- How many refinement iterations are allowed?
- How should one prevent context inconsistency?
- Should corrections be accepted greedily or probabilistically?

A poor refinement policy can damage visually good regions or fail to repair globally inconsistent trajectories.

---

## 27. Evaluation must use independent metrics

It is insufficient to report that guidance reduces the same residual used for guidance. The method must be evaluated with independent metrics:

1. ground-truth centroid error when simulator states are available;
2. energy or invariant drift under the true simulator, if known;
3. phase error and orbital geometry error;
4. long-horizon stability;
5. visual fidelity metrics;
6. diversity metrics;
7. auxiliary failure diagnostics;
8. gradient-alignment tests.

A useful diagnostic is whether the guidance direction improves a true metric $J_{\mathrm{true}}$:

$$
\Delta J_{\mathrm{true}}
=
J_{\mathrm{true}}(z-\gamma\nabla_z\Psi)-J_{\mathrm{true}}(z).
$$

One wants

$$
\Delta J_{\mathrm{true}}<0
$$

for a large fraction of samples and denoising steps.

---

# 28. Recommended research path

A disciplined research path should separate the major uncertainties.

## 28.1 Oracle and semi-oracle state guidance

First test whether physics guidance works when the physical state is reliable. Use:

1. ground-truth simulator positions, if available;
2. color-thresholded centroids;
3. supervised or near-perfect centroid extractors.

If these do not improve forecast quality, the physics objective or guidance mechanism is misaligned.

## 28.2 Probabilistic mask posterior

Next replace deterministic centroids with

$$
q_\phi(\mu,I\mid X)
$$

and use

$$
q_{k,t}=\sum_p p\mu_{k,t}(p).
$$

Evaluate posterior calibration and uncertainty propagation.

## 28.3 Compare guidance and refinement

Compare:

1. raw gradient guidance;
2. confidence-weighted gradient guidance;
3. physics-guided re-noising/re-denoising;
4. hybrid refinement plus small gradients;
5. transport-projected gradients.

The safest likely route is:

$$
\text{physics residual identifies where to refine}
\quad+\quad
\text{base generator performs the repair}.
$$

## 28.4 Use independent physical metrics

Never evaluate only with the guidance loss. Measure whether samples become more correct according to metrics not used during guidance.

---

# 29. Summary

The initial MAP method is attractive because it creates a structured bridge:

$$
\text{video frames}
\to
\text{masks and flows}
\to
\text{centroid trajectories}
\to
\text{discrete variational residuals}
\to
\text{diffusion guidance}.
$$

Its main weakness is that it relies on a single auxiliary point estimate and may produce misleading gradients when masks, identities, or centroids are uncertain.

The probabilistic version replaces this with

$$
q_\phi(Z\mid X),
$$

preferably with $Z$ chosen as image-aligned variables such as normalized spatial distributions and object identities. The physical state is then induced by a fixed geometric map:

$$
Q=\mathcal C(Z).
$$

The cleanest guided target is

$$
p_{\mathrm{guided}}(X\mid X_{\mathrm{ctx}})
\propto
p_{\mathrm{diff}}(X\mid X_{\mathrm{ctx}})
\mathbb E_{q_\phi(Z\mid X)}
\left[
\exp\{-\lambda\mathcal R_{\mathrm{phys}}(\mathcal C(Z))\}
\right].
$$

This can be implemented either by gradient guidance or by physics-guided re-noising/re-denoising. The latter may be more robust because it lets the video generator repair physically suspicious regions instead of directly applying arbitrary pixel-space gradients.

The probabilistic formulation improves the method by enabling:

- uncertainty-aware guidance;
- posterior-sampling interpretation;
- ambiguity tolerance;
- identity marginalization;
- localized refinement;
- cleaner separation between perception, physics, and generation.

However, it does not solve all problems. The hardest remaining challenges are:

- identifiability of physical state from pixels;
- calibration of the auxiliary posterior;
- robustness on generated/off-manifold frames;
- learned dynamics generalization;
- differentiation through stochastic inference;
- conflict between physical guidance and the diffusion prior;
- impossibility of exact long-horizon trajectory prediction for chaotic systems.

Thus the probabilistic version is not a complete solution, but it is a more principled and research-worthy formulation than the original deterministic MAP pipeline.

---

## References and related inspirations

- **Warped Diffusion: Solving Video Inverse Problems with Image Diffusion Models**. NeurIPS 2024. Relevant for transport-consistent and self-equivariant guidance ideas.
- **Self-Refining Video Sampling**. arXiv:2601.18577. Relevant for predict-and-perturb style re-noising/re-denoising and selective refinement.
- Standard references on discrete variational mechanics and variational integrators are relevant for the discrete Euler-Lagrange residual and nondegenerate mixed-Hessian condition.
