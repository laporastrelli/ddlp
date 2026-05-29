# Posterior-Predictive Latent Formulations for Video Diffusion Models

**Purpose.** This note consolidates the posterior-predictive latent-variable formulation discussed in the chat. It is written as a self-contained technical document for PhD students and academic staff interested in combining frame-specific noising, diffusion-based video forecasting, and structured dynamical latent variables.

The document has four main goals:

1. Recast the original motivation in a clean mathematical story aligned with the initial problem setup.
2. Develop the **noise-indexed latent video model**, including graphical model, generative model, inference mechanism, posterior-predictive denoising, ELBO-vs-posterior-mean training, the “same prior for all noisy sequences” principle, and the underdetermination of noisy latent inference.
3. Develop the **conditional diffusion decoder** formulation, where diffusion remains the actual sampler rather than becoming merely a data-augmentation device.
4. Compare both formulations with Diffusion Forcing (DF) and Diffusion-Forcing Transformer (DFoT) baselines.

---

## Table of contents

1. [Re-worded initial setup and motivation](#1-re-worded-initial-setup-and-motivation)  
2. [Standard and frame-specific diffusion noising](#2-standard-and-frame-specific-diffusion-noising)  
3. [Why introduce structured latent dynamics?](#3-why-introduce-structured-latent-dynamics)  
4. [Formulation I: noise-indexed latent video model](#4-formulation-i-noise-indexed-latent-video-model)  
5. [Posterior-predictive denoising](#5-posterior-predictive-denoising)  
6. [Full posterior predictive versus latent-only posterior predictive](#6-full-posterior-predictive-versus-latent-only-posterior-predictive)  
7. [Conditional mean derivation](#7-conditional-mean-derivation)  
8. [Training objectives: ELBO versus posterior-mean denoising](#8-training-objectives-elbo-versus-posterior-mean-denoising)  
9. [Why the “same prior for all noisy sequences” leads to a noisy-LVM](#9-why-the-same-prior-for-all-noisy-sequences-leads-to-a-noisy-lvm)  
10. [High-noise inference and posterior underdetermination](#10-high-noise-inference-and-posterior-underdetermination)  
11. [Formulation II: conditional diffusion decoder](#11-formulation-ii-conditional-diffusion-decoder)  
12. [Variant A: infer latent dynamics from clean context only](#12-variant-a-infer-latent-dynamics-from-clean-context-only)  
13. [Variant B: update the latent posterior at every denoising step](#13-variant-b-update-the-latent-posterior-at-every-denoising-step)  
14. [Conditional diffusion training objective](#14-conditional-diffusion-training-objective)  
15. [Conditional diffusion sampling algorithm](#15-conditional-diffusion-sampling-algorithm)  
16. [Comparison with DF and DFoT](#16-comparison-with-df-and-dfot)  
17. [Conceptual summary and recommended positioning](#17-conceptual-summary-and-recommended-positioning)

---

# 1. Re-worded initial setup and motivation

We consider the problem of training diffusion-based generative models for video sequences, with particular interest in rendered physical systems. A video sequence is denoted

$$
x_0^{1:T} = (x_0^1,\dots,x_0^T),
\qquad
x_0^t \in \mathbb{R}^d,
$$

where $t\in\{1,\dots,T\}$ indexes sequence time and $x_0^t$ denotes the clean frame at time $t$. The subscript $0$ denotes zero diffusion noise, not physical time.

A standard diffusion model constructs a noisy observation of the full sequence by sampling a diffusion noise level $\tau\in[0,1]$ and applying a forward corruption process. Under a variance-preserving noising convention, one may write

$$
x_\tau^{1:T}
=
\sqrt{\alpha_\tau}\,x_0^{1:T}
+
\sqrt{1-\alpha_\tau}\,\epsilon_\tau,
\qquad
\epsilon_\tau\sim\mathcal{N}(0,I_{dT}),
$$

where $\alpha_\tau\in[0,1]$ decreases as the noise level increases. Equivalently, using the notation $\beta_\tau=1-\alpha_\tau$,

$$
x_\tau^{1:T}
=
\sqrt{1-\beta_\tau}\,x_0^{1:T}
+
\sqrt{\beta_\tau}\,\epsilon_\tau.
$$

The training objective of an $x$-prediction diffusion model is typically

$$
\mathcal{L}_{\mathrm{diff}}
=
\mathbb{E}_{x_0^{1:T}\sim p_{\mathrm{data}},\;\tau}
\left[
\left\|
x_0^{1:T}
-
x_\theta(x_\tau^{1:T},\tau)
\right\|_2^2
\right].
$$

This trains a denoising network to map a noisy sequence back to its clean counterpart.

Diffusion Forcing (DF) and Diffusion-Forcing Transformer (DFoT) modify this paradigm by allowing different frames in the same sequence to have different noise levels. Instead of one global $\tau$, we sample or prescribe

$$
\tau^{1:T}=(\tau^1,\dots,\tau^T),
$$

and construct framewise noisy observations

$$
x_{\tau^t}^t
=
\sqrt{\alpha_{\tau^t}}\,x_0^t
+
\sqrt{1-\alpha_{\tau^t}}\,\epsilon_{\tau^t}^t,
\qquad
\epsilon_{\tau^t}^t\sim\mathcal{N}(0,I_d).
$$

The noisy sequence is

$$
x_{\tau^{1:T}}^{1:T}
=
(x_{\tau^1}^1,\dots,x_{\tau^T}^T).
$$

The denoising objective becomes

$$
\mathcal{L}_{\mathrm{DF}}
=
\mathbb{E}_{x_0^{1:T},\tau^{1:T}}
\left[
\left\|
x_0^{1:T}
-
x_\theta(x_{\tau^{1:T}}^{1:T},\tau^{1:T})
\right\|_2^2
\right].
$$

The key feature of DF/DFoT is that the model is trained on mixed-noise sequences: some frames may be almost clean while others may be highly corrupted. This is naturally aligned with context-based forecasting, where the context frames are observed cleanly and future frames are unknown.

The central question of this note is:

> Can one combine frame-specific diffusion noising with a structured latent dynamical model so that the same physical latent prior explains clean videos, partially noisy videos, and fully noisy videos?

This question is motivated by two observations.

First, videos of physical systems are highly redundant in pixel space. The true factors of variation are often low-dimensional: positions, velocities, momenta, object identities, masses, or other latent dynamical variables. Therefore, it is natural to seek a latent dynamical model

$$
p_\eta(z^{1:T})
$$

that explains the physical evolution of the scene.

Second, DF/DFoT demonstrate that frame-specific noise levels provide a powerful training signal for sequence modelling. Mixed-noise training lets the model condition on clean or low-noise frames while denoising high-noise frames, which resembles forecasting.

The proposed principle is therefore:

$$
\boxed{
\text{All noisy versions of the same video should be explained by the same latent dynamics prior.}
}
$$

This principle leads naturally to a **noise-indexed latent video model** and its associated posterior-predictive denoising distribution.

---

# 2. Standard and frame-specific diffusion noising

It is useful to distinguish three objects:

1. the clean video $x_0^{1:T}$;
2. a noisy video $x_{\tau^{1:T}}^{1:T}$;
3. a less-noisy target video $x_{s^{1:T}}^{1:T}$, where typically $s^t\leq \tau^t$.

For each frame $t$,

$$
x_{\tau^t}^t
=
\sqrt{\alpha_{\tau^t}}x_0^t
+
\sqrt{1-\alpha_{\tau^t}}\epsilon_{\tau^t}^t,
$$

and

$$
x_{s^t}^t
=
\sqrt{\alpha_{s^t}}x_0^t
+
\sqrt{1-\alpha_{s^t}}\epsilon_{s^t}^t.
$$

The corresponding forward kernels are

$$
q_{\tau^t}(x_{\tau^t}^t\mid x_0^t)
=
\mathcal{N}
\left(
x_{\tau^t}^t;
\sqrt{\alpha_{\tau^t}}x_0^t,
(1-\alpha_{\tau^t})I
\right),
$$

and

$$
q_{s^t}(x_{s^t}^t\mid x_0^t)
=
\mathcal{N}
\left(
x_{s^t}^t;
\sqrt{\alpha_{s^t}}x_0^t,
(1-\alpha_{s^t})I
\right).
$$

For the full sequence,

$$
q_{\tau^{1:T}}(x_{\tau^{1:T}}^{1:T}\mid x_0^{1:T})
=
\prod_{t=1}^T
q_{\tau^t}(x_{\tau^t}^t\mid x_0^t),
$$

and similarly for $q_{s^{1:T}}$.

A noisy-to-less-noisy denoising objective takes the form

$$
x_{\tau^{1:T}}^{1:T}
\longmapsto
x_{s^{1:T}}^{1:T},
$$

rather than necessarily

$$
x_{\tau^{1:T}}^{1:T}
\longmapsto
x_0^{1:T}.
$$

This permits a more general reverse transition

$$
p_\theta(x_{s^{1:T}}^{1:T}\mid x_{\tau^{1:T}}^{1:T}),
\qquad
s^t\leq \tau^t.
$$

---

# 3. Why introduce structured latent dynamics?

A purely diffusion-based model learns a direct denoising map

$$
x_\theta:
(x_{\tau^{1:T}}^{1:T},\tau^{1:T})
\mapsto
x_0^{1:T}
$$

or, more generally,

$$
x_\theta:
(x_{\tau^{1:T}}^{1:T},\tau^{1:T},s^{1:T})
\mapsto
x_{s^{1:T}}^{1:T}.
$$

Such a model can be extremely powerful. However, in physical systems, direct denoising may exploit short-horizon correlations, visual interpolation, and training-distribution regularities without learning a dynamically meaningful latent state.

A structured latent formulation instead asks the model to explain the video through a latent trajectory

$$
z^{1:T}=(z^1,\dots,z^T),
$$

where $z^t$ may represent object positions, velocities, momenta, or other physical state variables. The latent trajectory is governed by a prior

$$
p_\eta(z^{1:T}).
$$

For example, one may use a Markov prior

$$
p_\eta(z^{1:T})
=
p_\eta(z^1)
\prod_{t=1}^{T-1}
p_\eta(z^{t+1}\mid z^t),
$$

or a deterministic dynamical model

$$
z^t=\Phi_\eta(t;\xi),
\qquad
\xi\sim p_\eta(\xi),
$$

where $\xi$ is an initial condition. For Hamiltonian dynamics,

$$
z^t=(q^t,p^t),
$$

with

$$
\dot q
=
\frac{\partial H_\eta(q,p)}{\partial p},
\qquad
\dot p
=
-
\frac{\partial H_\eta(q,p)}{\partial q}.
$$

The motivation is to replace unconstrained sequence denoising with posterior inference over a shared latent physical trajectory.

---

# 4. Formulation I: noise-indexed latent video model

## 4.1 Graphical model

The cleanest graphical model is

$$
z^{1:T}
\longrightarrow
x_0^{1:T}
\longrightarrow
x_{\tau^{1:T}}^{1:T},
$$

with an additional less-noisy target

$$
x_0^{1:T}
\longrightarrow
x_{s^{1:T}}^{1:T}.
$$

For each frame $t$,

$$
z^t
\longrightarrow
x_0^t
\longrightarrow
x_{\tau^t}^t,
$$

and

$$
x_0^t
\longrightarrow
x_{s^t}^t.
$$

The latent trajectory $z^{1:T}$ contains the structured dynamical state. The diffusion noise variables are unstructured Gaussian corruption variables. These two types of latent variable play different roles:

$$
z^{1:T}
=
\text{structured physical latent trajectory},
$$

whereas

$$
\epsilon_u^{1:T}
=
\text{unstructured diffusion noise}.
$$

## 4.2 Generative model

The full joint model is

$$
p_{\eta,\psi}
\left(
z^{1:T},
x_0^{1:T},
x_{\tau^{1:T}}^{1:T},
x_{s^{1:T}}^{1:T}
\right)
=
p_\eta(z^{1:T})
\prod_{t=1}^T
p_\psi(x_0^t\mid z^t)
q_{\tau^t}(x_{\tau^t}^t\mid x_0^t)
q_{s^t}(x_{s^t}^t\mid x_0^t).
$$

Here:

- $p_\eta(z^{1:T})$ is the latent dynamical prior;
- $p_\psi(x_0^t\mid z^t)$ is the clean-frame emission model;
- $q_{\tau^t}(x_{\tau^t}^t\mid x_0^t)$ and $q_{s^t}(x_{s^t}^t\mid x_0^t)$ are fixed diffusion corruption kernels.

If

$$
p_\psi(x_0^t\mid z^t)
=
\mathcal{N}(x_0^t;\mu_\psi(z^t),\sigma_0^2I),
$$

then marginalizing $x_0^t$ gives a noise-indexed emission

$$
p_\psi(x_u^t\mid z^t,u)
=
\int
q_u(x_u^t\mid x_0^t)
p_\psi(x_0^t\mid z^t)
\,dx_0^t.
$$

Because both terms are Gaussian,

$$
p_\psi(x_u^t\mid z^t,u)
=
\mathcal{N}
\left(
x_u^t;
\sqrt{\alpha_u}\mu_\psi(z^t),
\left[
1-\alpha_u+\alpha_u\sigma_0^2
\right]I
\right).
$$

Thus, for any frame-specific noise schedule $u^{1:T}$,

$$
p_{\eta,\psi}(x_{u^{1:T}}^{1:T})
=
\int
p_\eta(z^{1:T})
\prod_{t=1}^T
p_\psi(x_{u^t}^t\mid z^t,u^t)
\,dz^{1:T}.
$$

This is the **noise-indexed latent video model**.

---

# 5. Posterior-predictive denoising

Given a noisy sequence $x_{\tau^{1:T}}^{1:T}$, the true posterior over the latent trajectory is

$$
p_{\eta,\psi}(z^{1:T}\mid x_{\tau^{1:T}}^{1:T})
=
\frac{
p_\eta(z^{1:T})
\prod_{t=1}^T
p_\psi(x_{\tau^t}^t\mid z^t,\tau^t)
}{
p_{\eta,\psi}(x_{\tau^{1:T}}^{1:T})
}.
$$

The posterior-predictive distribution for a less-noisy sequence is

$$
p_{\eta,\psi}
\left(
x_{s^{1:T}}^{1:T}
\mid
x_{\tau^{1:T}}^{1:T}
\right)
=
\int
p_{\eta,\psi}(z^{1:T}\mid x_{\tau^{1:T}}^{1:T})
\prod_{t=1}^T
p_\psi(x_{s^t}^t\mid z^t,s^t)
\,dz^{1:T}.
$$

In practice, the posterior is intractable. Introduce an amortized inference network

$$
q_\phi(z^{1:T}\mid x_{\tau^{1:T}}^{1:T},\tau^{1:T}).
$$

The posterior-predictive denoising mean is approximated by

$$
x_\theta
\left(
x_{\tau^{1:T}}^{1:T},\tau^{1:T},s^{1:T}
\right)
=
\mathbb{E}_{q_\phi(z^{1:T}\mid x_{\tau^{1:T}}^{1:T},\tau^{1:T})}
\left[
\mu_\psi(z^{1:T},s^{1:T})
\right],
$$

where

$$
\mu_\psi(z^{1:T},s^{1:T})
=
\mathbb{E}_{p_\psi(x_{s^{1:T}}^{1:T}\mid z^{1:T},s^{1:T})}
[
x_{s^{1:T}}^{1:T}
].
$$

A Monte Carlo approximation is

$$
\widehat{x}_{s^{1:T}}^{1:T}
=
\frac{1}{K}
\sum_{k=1}^K
\mu_\psi
\left(
z^{1:T,(k)},s^{1:T}
\right),
$$

with

$$
z^{1:T,(k)}
\sim
q_\phi(z^{1:T}\mid x_{\tau^{1:T}}^{1:T},\tau^{1:T}).
$$

This gives the inference chain

$$
x_{\tau^{1:T}}^{1:T}
\longrightarrow
q_\phi(z^{1:T}\mid x_{\tau^{1:T}}^{1:T},\tau^{1:T})
\longrightarrow
p_\psi(x_{s^{1:T}}^{1:T}\mid z^{1:T},s^{1:T})
\longrightarrow
\widehat{x}_{s^{1:T}}^{1:T}.
$$

---

# 6. Full posterior predictive versus latent-only posterior predictive

The full model contains both $x_0^{1:T}$ and $z^{1:T}$. Therefore, the fully correct posterior predictive distribution is

$$
p(x_{s^{1:T}}^{1:T}\mid x_{\tau^{1:T}}^{1:T})
=
\int
p(x_{s^{1:T}}^{1:T}\mid x_0^{1:T})
p(x_0^{1:T},z^{1:T}\mid x_{\tau^{1:T}}^{1:T})
\,dx_0^{1:T}\,dz^{1:T}.
$$

Equivalently,

$$
p(x_s\mid x_\tau)
=
\int
p(x_s\mid x_0)
p(x_0,z\mid x_\tau)
\,dx_0\,dz,
$$

where $1:T$ has been suppressed.

The latent-only posterior predictive is

$$
p(x_s\mid x_\tau)
\approx
\int
p(z\mid x_\tau)
p_\psi(x_s\mid z,s)
\,dz.
$$

This approximation is not automatically exact. It requires that $z$ be sufficiently informative about the clean video. More precisely, it requires a conditional sufficiency approximation:

$$
p(x_0\mid z,x_\tau)
\approx
p(x_0\mid z).
$$

If this holds, then

$$
p(x_s\mid z,x_\tau)
=
\int
p(x_s\mid x_0)
p(x_0\mid z,x_\tau)
\,dx_0
\approx
\int
p(x_s\mid x_0)
p(x_0\mid z)
\,dx_0
=
p_\psi(x_s\mid z,s).
$$

Thus,

$$
p(x_s\mid x_\tau)
=
\int
p(z\mid x_\tau)
p(x_s\mid z,x_\tau)
\,dz
\approx
\int
p(z\mid x_\tau)
p_\psi(x_s\mid z,s)
\,dz.
$$

This is a modelling approximation. Its purpose is to intentionally force $z$ to become the sufficient dynamical state through which denoising must pass.

A special exact case arises if the clean decoder is deterministic:

$$
x_0=D_\psi(z).
$$

Then

$$
p(x_s\mid z,s)
=
q_s(x_s\mid D_\psi(z)),
$$

and the latent-only posterior predictive is exact under the model.

The conceptual implication is important:

$$
\boxed{
\text{The full posterior predictive is the exact reference distribution.}
}
$$

$$
\boxed{
\text{The latent-only posterior predictive is a structured approximation that enforces a dynamical bottleneck.}
}
$$

---

# 7. Conditional mean derivation

The exact full posterior-predictive mean is

$$
\mathbb{E}[x_s\mid x_\tau]
=
\mathbb{E}_{p(x_0,z\mid x_\tau)}
\left[
\mathbb{E}[x_s\mid x_0]
\right].
$$

We now show why, for variance-preserving diffusion,

$$
\mathbb{E}[x_s\mid x_\tau]
=
\sqrt{\alpha_s}
\mathbb{E}[x_0\mid x_\tau].
$$

Start with

$$
\mathbb{E}[x_s\mid x_\tau]
=
\int x_s p(x_s\mid x_\tau)\,dx_s.
$$

Expand the conditional distribution through $x_0,z$:

$$
p(x_s\mid x_\tau)
=
\int
p(x_s,x_0,z\mid x_\tau)
\,dx_0\,dz.
$$

Therefore,

$$
\mathbb{E}[x_s\mid x_\tau]
=
\int
x_s
p(x_s,x_0,z\mid x_\tau)
\,dx_s\,dx_0\,dz.
$$

Factorize

$$
p(x_s,x_0,z\mid x_\tau)
=
p(x_s\mid x_0,z,x_\tau)
p(x_0,z\mid x_\tau).
$$

By the graphical model,

$$
x_s \perp (z,x_\tau)\mid x_0.
$$

Therefore,

$$
p(x_s\mid x_0,z,x_\tau)
=
p(x_s\mid x_0)
=
q_s(x_s\mid x_0).
$$

Substitute:

$$
\mathbb{E}[x_s\mid x_\tau]
=
\int
x_s
q_s(x_s\mid x_0)
p(x_0,z\mid x_\tau)
\,dx_s\,dx_0\,dz.
$$

Rearrange the integrals:

$$
\mathbb{E}[x_s\mid x_\tau]
=
\int
\left[
\int
x_s q_s(x_s\mid x_0)\,dx_s
\right]
p(x_0,z\mid x_\tau)
\,dx_0\,dz.
$$

The inner term is

$$
\mathbb{E}_{q_s(x_s\mid x_0)}[x_s].
$$

Under VP noising,

$$
x_s
=
\sqrt{\alpha_s}x_0
+
\sqrt{1-\alpha_s}\epsilon_s,
\qquad
\epsilon_s\sim\mathcal{N}(0,I).
$$

Thus,

$$
\mathbb{E}[x_s\mid x_0]
=
\sqrt{\alpha_s}x_0
+
\sqrt{1-\alpha_s}\mathbb{E}[\epsilon_s]
=
\sqrt{\alpha_s}x_0.
$$

Substitute:

$$
\mathbb{E}[x_s\mid x_\tau]
=
\int
\sqrt{\alpha_s}x_0
p(x_0,z\mid x_\tau)
\,dx_0\,dz.
$$

Pull out $\sqrt{\alpha_s}$:

$$
\mathbb{E}[x_s\mid x_\tau]
=
\sqrt{\alpha_s}
\int
x_0
p(x_0,z\mid x_\tau)
\,dx_0\,dz.
$$

Marginalize $z$:

$$
\int p(x_0,z\mid x_\tau)\,dz
=
p(x_0\mid x_\tau).
$$

Therefore,

$$
\mathbb{E}[x_s\mid x_\tau]
=
\sqrt{\alpha_s}
\int x_0 p(x_0\mid x_\tau)\,dx_0.
$$

Hence,

$$
\boxed{
\mathbb{E}[x_s\mid x_\tau]
=
\sqrt{\alpha_s}
\mathbb{E}[x_0\mid x_\tau].
}
$$

For frame-specific noising, define

$$
A_s
=
\operatorname{diag}
\left(
\sqrt{\alpha_{s^1}}I_d,\dots,\sqrt{\alpha_{s^T}}I_d
\right).
$$

Then

$$
x_{s^{1:T}}^{1:T}
=
A_s x_0^{1:T}
+
\Sigma_s^{1/2}\epsilon,
$$

and

$$
\boxed{
\mathbb{E}
[
x_{s^{1:T}}^{1:T}
\mid
x_{\tau^{1:T}}^{1:T}
]
=
A_s
\mathbb{E}
[
x_0^{1:T}
\mid
x_{\tau^{1:T}}^{1:T}
].
}
$$

The latent approximation replaces

$$
\mathbb{E}[x_0\mid x_\tau]
$$

by

$$
\mathbb{E}_{q_\phi(z\mid x_\tau,\tau)}[\mu_\psi(z)].
$$

Thus,

$$
\mathbb{E}[x_s\mid x_\tau]
\approx
\sqrt{\alpha_s}
\mathbb{E}_{q_\phi(z\mid x_\tau,\tau)}[\mu_\psi(z)].
$$

---

# 8. Training objectives: ELBO versus posterior-mean denoising

The posterior-predictive formulation can lead to analytically derived objectives. However, the exact form depends on whether one wants to learn:

1. a full latent-variable generative model;
2. a diffusion-style conditional mean denoiser;
3. a hybrid model.

## 8.1 Conditional likelihood objective

In the collapsed noisy-LVM, write

$$
p_\theta(x_\tau,x_s,z)
=
p_\eta(z)
p_\psi(x_\tau\mid z,\tau)
p_\psi(x_s\mid z,s).
$$

The conditional likelihood is

$$
p_\theta(x_s\mid x_\tau)
=
\int
p_\theta(z\mid x_\tau)
p_\psi(x_s\mid z,s)
\,dz.
$$

The exact conditional log-likelihood is

$$
\log p_\theta(x_s\mid x_\tau)
=
\log
\int
p_\theta(z\mid x_\tau)
p_\psi(x_s\mid z,s)
\,dz.
$$

This is principled but generally intractable.

## 8.2 Conditional ELBO

Introduce

$$
q_\phi(z\mid x_\tau,\tau).
$$

Then

$$
\log p_\theta(x_s\mid x_\tau)
=
\log
\int
q_\phi(z\mid x_\tau,\tau)
\frac{
p_\theta(z\mid x_\tau)
p_\psi(x_s\mid z,s)
}{
q_\phi(z\mid x_\tau,\tau)
}
\,dz.
$$

By Jensen's inequality,

$$
\log p_\theta(x_s\mid x_\tau)
\geq
\mathbb{E}_{q_\phi}
[
\log p_\psi(x_s\mid z,s)
]
-
\mathrm{KL}
\left(
q_\phi(z\mid x_\tau,\tau)
\|
p_\theta(z\mid x_\tau)
\right).
$$

The conditional ELBO is therefore

$$
\boxed{
\mathcal{J}_{\mathrm{cond}}
=
\mathbb{E}_{q_\phi}
[
\log p_\psi(x_s\mid z,s)
]
-
\mathrm{KL}
\left(
q_\phi(z\mid x_\tau,\tau)
\|
p_\theta(z\mid x_\tau)
\right).
}
$$

But

$$
p_\theta(z\mid x_\tau)
=
\frac{
p_\eta(z)p_\psi(x_\tau\mid z,\tau)
}{
p_\theta(x_\tau)
}.
$$

Expanding the KL term yields

$$
\mathcal{J}_{\mathrm{cond}}
=
\mathbb{E}_{q_\phi}
[
\log p_\psi(x_s\mid z,s)
]
+
\mathbb{E}_{q_\phi}
[
\log p_\psi(x_\tau\mid z,\tau)
]
-
\mathrm{KL}
(q_\phi(z\mid x_\tau,\tau)\|p_\eta(z))
-
\log p_\theta(x_\tau).
$$

Ignoring the normalization term $\log p_\theta(x_\tau)$, this motivates the loss

$$
\boxed{
\mathcal{L}_{\mathrm{ELBO}}
=
\mathbb{E}_{q_\phi}
[
-\log p_\psi(x_s\mid z,s)
]
+
\gamma
\mathbb{E}_{q_\phi}
[
-\log p_\psi(x_\tau\mid z,\tau)
]
+
\lambda
\mathrm{KL}
(q_\phi(z\mid x_\tau,\tau)\|p_\eta(z)).
}
$$

The term involving $x_\tau$ is not arbitrary: it arises because the correct KL target is the noisy posterior $p_\theta(z\mid x_\tau)$, not merely the prior $p_\eta(z)$.

## 8.3 Gaussian emission case

If

$$
p_\psi(x_s\mid z,s)
=
\mathcal{N}(x_s;\mu_\psi(z,s),\sigma_s^2I),
$$

then

$$
-\log p_\psi(x_s\mid z,s)
=
\frac{1}{2\sigma_s^2}
\|x_s-\mu_\psi(z,s)\|_2^2
+\text{const}.
$$

Thus the ELBO reconstruction term becomes

$$
\mathbb{E}_{q_\phi}
[
-\log p_\psi(x_s\mid z,s)
]
=
\frac{1}{2\sigma_s^2}
\mathbb{E}_{q_\phi}
[
\|x_s-\mu_\psi(z,s)\|_2^2
]
+\text{const}.
$$

## 8.4 Difference from posterior-mean denoising

A diffusion-style $L_2$ denoising objective targets the conditional mean

$$
\mathbb{E}[x_s\mid x_\tau].
$$

Using the latent approximation,

$$
\mathbb{E}[x_s\mid x_\tau]
\approx
\mathbb{E}_{q_\phi}
[
\mu_\psi(z,s)
].
$$

The posterior-mean loss is

$$
\mathcal{L}_{\mathrm{mean}}
=
\mathbb{E}
\left[
\left\|
x_s
-
\mathbb{E}_{q_\phi}[\mu_\psi(z,s)]
\right\|_2^2
\right]
+
\lambda\mathrm{KL}(q_\phi\|p_\eta).
$$

This differs from the ELBO reconstruction term

$$
\mathbb{E}_{q_\phi}
[
\|x_s-\mu_\psi(z,s)\|_2^2
].
$$

They are related by

$$
\mathbb{E}_{q_\phi}
[
\|x_s-\mu_\psi(z,s)\|_2^2
]
=
\left\|
x_s-\mathbb{E}_{q_\phi}[\mu_\psi(z,s)]
\right\|_2^2
+
\operatorname{Tr}
\operatorname{Var}_{q_\phi}
[
\mu_\psi(z,s)
].
$$

Therefore:

$$
\boxed{
\text{ELBO reconstruction penalizes both mean error and posterior-predictive variance.}
}
$$

$$
\boxed{
\text{Posterior-mean denoising penalizes only the error of the posterior-predictive mean.}
}
$$

They coincide if $q_\phi$ collapses to a point mass or if $\mu_\psi(z,s)$ is nearly constant under $q_\phi$.

This is why the earlier objective

$$
\mathcal{L}
=
\mathbb{E}
\left[
\left\|
x_s-
\mathbb{E}_{q_\phi}[\mu_\psi(z,s)]
\right\|_2^2
\right]
+
\lambda\mathrm{KL}(q_\phi\|p_\eta)
$$

should be interpreted as a **posterior-predictive mean regression objective**, not exactly as an ELBO.

---

# 9. Why the “same prior for all noisy sequences” leads to a noisy-LVM

The modelling requirement is:

$$
\boxed{
\text{For every noise schedule }u^{1:T},
\text{ the noisy sequence }x_{u^{1:T}}^{1:T}
\text{ should be explained by the same latent dynamics prior.}
}
$$

Mathematically, this means that for every $u^{1:T}$,

$$
p(x_{u^{1:T}}^{1:T})
=
\int
p_\eta(z^{1:T})
\ell_u(x_{u^{1:T}}^{1:T}\mid z^{1:T})
\,dz^{1:T},
$$

where

$$
p_\eta(z^{1:T})
$$

does not depend on $u^{1:T}$, while

$$
\ell_u(x_{u^{1:T}}^{1:T}\mid z^{1:T})
$$

is a noise-level-dependent observation model.

Assuming framewise conditional independence,

$$
\ell_u(x_{u^{1:T}}^{1:T}\mid z^{1:T})
=
\prod_{t=1}^T
p_\psi(x_{u^t}^t\mid z^t,u^t).
$$

Thus,

$$
p(x_{u^{1:T}}^{1:T})
=
\int
p_\eta(z^{1:T})
\prod_{t=1}^T
p_\psi(x_{u^t}^t\mid z^t,u^t)
\,dz^{1:T}.
$$

This is exactly the noisy latent-variable model.

Now suppose we observe one noisy sequence $x_{\tau^{1:T}}^{1:T}$ and want to predict another noise-level view $x_{s^{1:T}}^{1:T}$. Bayesian prediction gives

$$
p(x_{s^{1:T}}^{1:T}\mid x_{\tau^{1:T}}^{1:T})
=
\int
p(z^{1:T}\mid x_{\tau^{1:T}}^{1:T})
p(x_{s^{1:T}}^{1:T}\mid z^{1:T},s^{1:T})
\,dz^{1:T}.
$$

Therefore, the posterior-predictive distribution is not an arbitrary modelling choice. It follows from the common-prior requirement:

$$
\boxed{
\text{same latent prior for all noise levels}
}
$$

implies

$$
\boxed{
p(x_u)=\int p(z)p(x_u\mid z,u)\,dz
}
$$

which implies

$$
\boxed{
p(x_s\mid x_\tau)
=
\int p(z\mid x_\tau)p(x_s\mid z,s)\,dz.
}
$$

Alternative formulations may encourage similar behavior without using the full noisy-LVM. For example, one could enforce latent consistency across noise levels:

$$
q_\phi(z\mid x_\tau,\tau)
\approx
q_\phi(z\mid x_s,s)
\approx
q_\phi(z\mid x_0,0),
$$

using losses such as

$$
\mathrm{KL}
\left(
q_\phi(z\mid x_\tau,\tau)
\|
q_\phi(z\mid x_s,s)
\right),
$$

contrastive losses, or cycle-consistency losses. However, the noisy-LVM is the most direct probabilistic formulation of the common-prior requirement.

---

# 10. High-noise inference and posterior underdetermination

A key challenge is that posterior inference over $z$ becomes underdetermined when noise levels are high.

The posterior is

$$
p(z\mid x_u)
=
\frac{
p_\eta(z)p_\psi(x_u\mid z,u)
}{
p(x_u)
}.
$$

The only way $x_u$ influences the posterior is through the likelihood

$$
p_\psi(x_u\mid z,u).
$$

Assume the clean Gaussian decoder

$$
p_\psi(x_0\mid z)
=
\mathcal{N}(x_0;\mu_\psi(z),\sigma_0^2I).
$$

The VP noising kernel is

$$
q_u(x_u\mid x_0)
=
\mathcal{N}(x_u;\sqrt{\alpha_u}x_0,(1-\alpha_u)I).
$$

Marginalizing $x_0$,

$$
p_\psi(x_u\mid z,u)
=
\int
q_u(x_u\mid x_0)
p_\psi(x_0\mid z)
\,dx_0.
$$

Because both terms are Gaussian,

$$
p_\psi(x_u\mid z,u)
=
\mathcal{N}
\left(
x_u;
\sqrt{\alpha_u}\mu_\psi(z),
[
1-\alpha_u+\alpha_u\sigma_0^2
]I
\right).
$$

In the high-noise limit,

$$
u\to 1
\quad\Longrightarrow\quad
\alpha_u\to 0.
$$

Then

$$
\sqrt{\alpha_u}\mu_\psi(z)\to 0
$$

and

$$
1-\alpha_u+\alpha_u\sigma_0^2\to 1.
$$

Hence,

$$
p_\psi(x_u\mid z,u)
\to
\mathcal{N}(x_u;0,I),
$$

which no longer depends on $z$.

Therefore,

$$
p(z\mid x_u)
\propto
p_\eta(z)\mathcal{N}(x_u;0,I).
$$

Since $\mathcal{N}(x_u;0,I)$ is constant with respect to $z$,

$$
p(z\mid x_u)
=
p_\eta(z).
$$

Thus,

$$
\boxed{
u\to 1
\quad\Longrightarrow\quad
p(z\mid x_u)\to p_\eta(z).
}
$$

For frame-specific schedules,

$$
p(z^{1:T}\mid x_{u^{1:T}}^{1:T})
\propto
p_\eta(z^{1:T})
\prod_{t=1}^T
p_\psi(x_{u^t}^t\mid z^t,u^t).
$$

Frames with high $u^t$ contribute weak likelihood terms. Frames with low $u^t$ contribute informative likelihood terms. If all $u^t$ are high, the posterior is prior-dominated.

This is not ill-posed in the formal Bayesian sense if the prior and likelihood define a proper posterior. However, it is weakly identified. The posterior may be broad, multimodal, or close to the prior. Therefore, a deterministic encoder

$$
z=f_\phi(x_u,u)
$$

is generally inappropriate at high noise. The encoder should ideally output a distribution

$$
q_\phi(z\mid x_u,u)
$$

whose uncertainty increases with the noise level.

This also exposes an important practical risk: meaningful latent inference is hard even for clean frames due to non-identifiability of encoders. It is substantially harder for noisy frames.

---

# 11. Formulation II: conditional diffusion decoder

The noise-indexed latent video model is mathematically clean. However, if the clean decoder

$$
p_\psi(x_0^t\mid z^t)
$$

is already a strong frame generator, then diffusion is no longer essential at sampling time. One can sample

$$
z^{1:T}\sim p_\eta(z^{1:T}),
\qquad
x_0^t\sim p_\psi(x_0^t\mid z^t).
$$

For context-based forecasting,

$$
q_\phi(\xi\mid x_0^{1:C}),
\qquad
z^{C+1:T}=\Phi_\eta(C+1:T;\xi),
$$

then

$$
x_0^{C+1:T}\sim
\prod_{t=C+1}^T
p_\psi(x_0^t\mid z^t).
$$

In this case, noisy-to-less-noisy prediction is useful mostly as an auxiliary training signal for robust inference. It is not the core generative mechanism.

To force diffusion to remain the sampler, one should formulate the model as a **conditional diffusion decoder**:

$$
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C}).
$$

Here $z^{C+1:T}$ provides the structured physical rollout, while diffusion generates the high-dimensional future frames.

The role division becomes

$$
z^{C+1:T}
\quad\Rightarrow\quad
\text{physical structure and long-horizon extrapolation},
$$

$$
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C})
\quad\Rightarrow\quad
\text{pixel-level sampling and visual realism}.
$$

## 11.1 Graphical model

For context-based forecasting, the clean context is observed:

$$
x_0^{1:C}.
$$

A latent initial condition or latent state is inferred from the context:

$$
\xi \sim p(\xi\mid x_0^{1:C}),
$$

or approximated by

$$
q_\phi(\xi\mid x_0^{1:C}).
$$

The latent dynamics generate a future latent trajectory:

$$
z^{C+1:T}
=
\Phi_\eta(C+1:T;\xi).
$$

The future clean video is sampled by a diffusion decoder conditioned on the context and latent rollout:

$$
x_0^{C+1:T}
\sim
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C}).
$$

The graphical structure is

$$
x_0^{1:C}
\longrightarrow
q_\phi(\xi\mid x_0^{1:C})
\longrightarrow
z^{C+1:T}
\longrightarrow
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C}).
$$

The diffusion decoder itself is represented by a reverse denoising chain.

## 11.2 Generative model

A high-level conditional generative model is

$$
p_{\eta,\theta}(x_0^{C+1:T},z^{C+1:T},\xi\mid x_0^{1:C})
=
p_\phi(\xi\mid x_0^{1:C})
\delta(z^{C+1:T}-\Phi_\eta(C+1:T;\xi))
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C}).
$$

If using a probabilistic latent transition model,

$$
p_\eta(z^{C+1:T}\mid x_0^{1:C})
=
\int
p_\eta(z^{C+1:T}\mid \xi)
q_\phi(\xi\mid x_0^{1:C})
\,d\xi.
$$

The conditional diffusion decoder is written as

$$
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C})
=
\int
\prod_{k=0}^{K-1}
p_\theta
\left(
x_{u_{k+1}}^{C+1:T}
\mid
x_{u_k}^{C+1:T},
z^{C+1:T},
x_0^{1:C},
u_k,u_{k+1}
\right)
dx_{u_1:u_{K-1}}^{C+1:T},
$$

where

$$
u_0\approx 1,
\qquad
u_K=0.
$$

Sampling proceeds from noise to data:

$$
x_{u_0}^{C+1:T}
\to
x_{u_1}^{C+1:T}
\to
\cdots
\to
x_{u_K}^{C+1:T}=x_0^{C+1:T}.
$$

Thus, unlike the pure noisy-LVM, diffusion remains the actual sampler.

---

# 12. Variant A: infer latent dynamics from clean context only

Variant A is the most stable and conceptually clean forecasting formulation.

## 12.1 Inference

Given clean context frames $x_0^{1:C}$, infer a posterior over latent initial conditions:

$$
q_\phi(\xi\mid x_0^{1:C}).
$$

Sample

$$
\xi^{(k)}\sim q_\phi(\xi\mid x_0^{1:C}).
$$

Roll out the latent dynamics:

$$
z^{C+1:T,(k)}
=
\Phi_\eta(C+1:T;\xi^{(k)}).
$$

Then condition the diffusion decoder on this rollout:

$$
p_\theta
\left(
x_0^{C+1:T}
\mid
z^{C+1:T,(k)},x_0^{1:C}
\right).
$$

## 12.2 Posterior predictive distribution

The future predictive distribution is

$$
p(x_0^{C+1:T}\mid x_0^{1:C})
=
\int
q_\phi(\xi\mid x_0^{1:C})
p_\theta(x_0^{C+1:T}\mid \Phi_\eta(C+1:T;\xi),x_0^{1:C})
\,d\xi.
$$

The diffusion decoder expands this as

$$
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C})
=
\int
\prod_{k=0}^{K-1}
p_\theta
\left(
x_{u_{k+1}}^{C+1:T}
\mid
x_{u_k}^{C+1:T},
z^{C+1:T},
x_0^{1:C},
u_k,u_{k+1}
\right)
dx_{u_1:u_{K-1}}.
$$

This variant avoids having to infer meaningful latent states from highly noisy generated future frames.

Its inference chain is

$$
x_0^{1:C}
\longrightarrow
q_\phi(\xi\mid x_0^{1:C})
\longrightarrow
z^{C+1:T}=\Phi_\eta(C+1:T;\xi)
\longrightarrow
\text{conditional diffusion sampler}
\longrightarrow
x_0^{C+1:T}.
$$

---

# 13. Variant B: update the latent posterior at every denoising step

Variant B is closer to the original noisy-LVM posterior-predictive idea. At each reverse denoising step, the model re-infers a latent posterior from the mixed sequence consisting of clean context and current noisy future.

## 13.1 Mixed-noise input

At reverse step $k$, the model sees

$$
\left(
x_0^{1:C},
x_{u_k}^{C+1:T}
\right).
$$

Equivalently, the frame-specific noise schedule is

$$
u^t=0
\quad\text{for }t\leq C,
$$

and

$$
u^t=u_k
\quad\text{for }t>C.
$$

## 13.2 Stepwise latent inference

The model infers

$$
q_\phi
\left(
z^{1:T}
\mid
x_0^{1:C},
x_{u_k}^{C+1:T},
u_k
\right).
$$

Then it denoises the future frames using

$$
p_\theta
\left(
x_{u_{k+1}}^{C+1:T}
\mid
x_{u_k}^{C+1:T},
x_0^{1:C},
z^{1:T},
u_k,u_{k+1}
\right).
$$

The context is clamped throughout:

$$
x^{1:C}=x_0^{1:C}.
$$

## 13.3 Posterior-predictive reverse transition

The stepwise posterior predictive is

$$
p_\theta
\left(
x_{u_{k+1}}^{C+1:T}
\mid
x_0^{1:C},x_{u_k}^{C+1:T}
\right)
=
\int
q_\phi
\left(
z^{1:T}
\mid
x_0^{1:C},x_{u_k}^{C+1:T},u_k
\right)
p_\theta
\left(
x_{u_{k+1}}^{C+1:T}
\mid
x_{u_k}^{C+1:T},x_0^{1:C},z^{1:T},u_k,u_{k+1}
\right)
\,dz^{1:T}.
$$

This is more Bayesian because the latent state can be updated as the future frames become less noisy. However, it is also more difficult because it requires meaningful posterior inference from partially generated and noisy future frames.

---

# 14. Conditional diffusion training objective

The conditional diffusion decoder does not need to be unrolled during training. As in standard diffusion training, one can sample random noise levels and train a local denoising map.

Given a clean training video $x_0^{1:T}$, choose a context length $C$. The model observes $x_0^{1:C}$ and must learn to generate $x_0^{C+1:T}$.

Sample noise levels $\tau$ and $s$, with $s\leq \tau$, and construct

$$
x_\tau^{C+1:T}
=
\sqrt{\alpha_\tau}x_0^{C+1:T}
+
\sqrt{1-\alpha_\tau}\epsilon_\tau,
$$

$$
x_s^{C+1:T}
=
\sqrt{\alpha_s}x_0^{C+1:T}
+
\sqrt{1-\alpha_s}\epsilon_s.
$$

For Variant A, infer or compute a latent rollout from the clean context:

$$
\xi\sim q_\phi(\xi\mid x_0^{1:C}),
$$

$$
z^{C+1:T}=\Phi_\eta(C+1:T;\xi).
$$

Train the conditional denoiser

$$
f_\theta
\left(
x_\tau^{C+1:T},
z^{C+1:T},
x_0^{1:C},
\tau,s
\right)
\approx
x_s^{C+1:T}.
$$

The training objective is

$$
\boxed{
\mathcal{L}_{\mathrm{cond-diff}}
=
\mathbb{E}
\left[
\left\|
x_s^{C+1:T}
-
f_\theta
\left(
x_\tau^{C+1:T},
z^{C+1:T},
x_0^{1:C},
\tau,s
\right)
\right\|_2^2
\right].
}
$$

For a probabilistic latent posterior, use the posterior-predictive mean

$$
\widehat{x}_s^{C+1:T}
=
\mathbb{E}_{q_\phi(\xi\mid x_0^{1:C})}
\left[
f_\theta
\left(
x_\tau^{C+1:T},
\Phi_\eta(C+1:T;\xi),
x_0^{1:C},
\tau,s
\right)
\right].
$$

Then

$$
\mathcal{L}_{\mathrm{cond-diff}}
=
\mathbb{E}
\left[
\left\|
x_s^{C+1:T}
-
\widehat{x}_s^{C+1:T}
\right\|_2^2
\right].
$$

For Variant B, the denoiser uses a stepwise latent posterior:

$$
q_\phi
\left(
z^{1:T}
\mid
x_0^{1:C},
x_\tau^{C+1:T},
\tau
\right).
$$

The training target becomes

$$
f_\theta
\left(
x_\tau^{C+1:T},
x_0^{1:C},
z^{1:T},
\tau,s
\right)
\approx
x_s^{C+1:T},
$$

with

$$
z^{1:T}\sim q_\phi
\left(
z^{1:T}
\mid
x_0^{1:C},
x_\tau^{C+1:T},
\tau
\right).
$$

Thus,

$$
\mathcal{L}_{\mathrm{cond-diff-B}}
=
\mathbb{E}
\left[
\left\|
x_s^{C+1:T}
-
\mathbb{E}_{q_\phi}
\left[
f_\theta
\left(
x_\tau^{C+1:T},
x_0^{1:C},
z^{1:T},
\tau,s
\right)
\right]
\right\|_2^2
\right].
$$

The key point is:

$$
\boxed{
\text{The reverse diffusion chain is unrolled at inference time, not necessarily during training.}
}
$$

Unrolling during training can be introduced for self-forcing, consistency training, or exposure-bias reduction, but it is not required by the conditional diffusion formulation.

---

# 15. Conditional diffusion sampling algorithm

## 15.1 Variant A sampling algorithm

Given context frames $x_0^{1:C}$:

1. Infer latent initial condition:

   $$
   \xi\sim q_\phi(\xi\mid x_0^{1:C}).
   $$

2. Roll out latent dynamics:

   $$
   z^{C+1:T}=\Phi_\eta(C+1:T;\xi).
   $$

3. Initialize future frames at high noise:

   $$
   x_{u_0}^{C+1:T}\sim\mathcal{N}(0,I),
   \qquad
   u_0\approx 1.
   $$

4. For $k=0,\dots,K-1$, denoise:

   $$
   x_{u_{k+1}}^{C+1:T}
   \sim
   p_\theta
   \left(
   x_{u_{k+1}}^{C+1:T}
   \mid
   x_{u_k}^{C+1:T},
   z^{C+1:T},
   x_0^{1:C},
   u_k,u_{k+1}
   \right).
   $$

5. Return

   $$
   x_0^{C+1:T}=x_{u_K}^{C+1:T}.
   $$

In compact form:

$$
\boxed{
x_0^{1:C}
\to
q_\phi(\xi\mid x_0^{1:C})
\to
z^{C+1:T}
\to
x_1^{C+1:T}
\to
\cdots
\to
x_0^{C+1:T}.
}
$$

## 15.2 Variant B sampling algorithm

Given context frames $x_0^{1:C}$:

1. Initialize future frames:

   $$
   x_{u_0}^{C+1:T}\sim\mathcal{N}(0,I).
   $$

2. For each reverse step $k=0,\dots,K-1$:

   a. Form the mixed sequence

   $$
   \left(
   x_0^{1:C},
   x_{u_k}^{C+1:T}
   \right).
   $$

   b. Infer latent posterior

   $$
   q_\phi
   \left(
   z^{1:T}
   \mid
   x_0^{1:C},
   x_{u_k}^{C+1:T},
   u_k
   \right).
   $$

   c. Sample or average over $z^{1:T}$.

   d. Denoise future frames:

   $$
   x_{u_{k+1}}^{C+1:T}
   \sim
   p_\theta
   \left(
   x_{u_{k+1}}^{C+1:T}
   \mid
   x_{u_k}^{C+1:T},
   x_0^{1:C},
   z^{1:T},
   u_k,u_{k+1}
   \right).
   $$

   e. Clamp context frames:

   $$
   x^{1:C}=x_0^{1:C}.
   $$

3. Return $x_0^{C+1:T}$.

In compact form:

$$
\boxed{
(x_0^{1:C},x_{u_k}^{C+1:T})
\to
q_\phi(z^{1:T}\mid x_0^{1:C},x_{u_k}^{C+1:T})
\to
p_\theta(x_{u_{k+1}}^{C+1:T}\mid x_{u_k}^{C+1:T},z^{1:T},x_0^{1:C}).
}
$$

Variant B is closer to the noisy-LVM posterior-predictive ideal. Variant A is often more stable in practice.

---

# 16. Comparison with DF and DFoT

## 16.1 DF and DFoT as direct denoising models

DF/DFoT train a denoising network

$$
x_\theta
\left(
x_{\tau^{1:T}}^{1:T},
\tau^{1:T}
\right)
\approx
x_0^{1:T}.
$$

A more general noisy-to-less-noisy version is

$$
x_\theta
\left(
x_{\tau^{1:T}}^{1:T},
\tau^{1:T},
s^{1:T}
\right)
\approx
x_{s^{1:T}}^{1:T}.
$$

The objective is

$$
\mathcal{L}_{\mathrm{DF}}
=
\mathbb{E}
\left[
\left\|
x_{s^{1:T}}^{1:T}
-
x_\theta
\left(
x_{\tau^{1:T}}^{1:T},
\tau^{1:T},
s^{1:T}
\right)
\right\|_2^2
\right].
$$

In this setup, the denoising model directly maps noisy sequences to less-noisy or clean sequences. The temporal structure is represented implicitly by the network architecture:

- DF uses recurrent or causal mechanisms;
- DFoT uses Transformer or DiT-style attention over noisy sequence tokens.

## 16.2 Noise-indexed latent video model versus DF/DFoT

The noisy-LVM replaces direct denoising with posterior-predictive denoising:

$$
x_\theta
\left(
x_{\tau^{1:T}}^{1:T},
\tau^{1:T},
s^{1:T}
\right)
=
\mathbb{E}_{q_\phi(z^{1:T}\mid x_{\tau^{1:T}}^{1:T},\tau^{1:T})}
[
\mu_\psi(z^{1:T},s^{1:T})
].
$$

Thus, the denoising map factorizes as

$$
x_{\tau^{1:T}}^{1:T}
\longrightarrow
q_\phi(z^{1:T}\mid x_{\tau^{1:T}}^{1:T},\tau^{1:T})
\longrightarrow
\mu_\psi(z^{1:T},s^{1:T}).
$$

This imposes a structured bottleneck:

$$
\boxed{
\text{Denoising must pass through a latent dynamical state.}
}
$$

By contrast, DF/DFoT do not require such a bottleneck.

| Aspect | DF / DFoT | Noise-indexed LVM |
|---|---|---|
| Denoising | Direct $x_\tau\mapsto x_s$ | Posterior predictive via $z$ |
| Dynamics | Implicit in hidden states or attention | Explicit $p_\eta(z^{1:T})$ |
| Latents | Not necessarily probabilistic or physical | Probabilistic dynamical latent |
| Same prior across noise levels | Not explicit | Explicit by construction |
| High-noise behavior | Learned denoising map | Posterior approaches prior |
| Main risk | Learns interpolation, not dynamics | Hard posterior inference over meaningful $z$ |
| Generation if decoder is strong | Diffusion sampler | Direct latent decoding may make diffusion redundant |

## 16.3 Conditional diffusion decoder versus DF/DFoT

The conditional diffusion decoder is closer to DF/DFoT because diffusion remains the sampler.

The denoising transition is

$$
p_\theta
\left(
x_s^{C+1:T}
\mid
x_\tau^{C+1:T},
x_0^{1:C},
z^{C+1:T},
\tau,s
\right).
$$

The corresponding denoiser is

$$
f_\theta
\left(
x_\tau^{C+1:T},
x_0^{1:C},
z^{C+1:T},
\tau,s
\right)
\approx
x_s^{C+1:T}.
$$

Compared with DF/DFoT, the difference is the extra structured conditioning variable

$$
z^{C+1:T}.
$$

Thus, the conditional diffusion decoder can be seen as

$$
\boxed{
\text{DF/DFoT with a structured latent dynamical conditioner.}
}
$$

| Aspect | DF / DFoT | Conditional diffusion decoder |
|---|---|---|
| Sampler | Reverse diffusion | Reverse diffusion |
| Context handling | Mixed-noise / clamped context | Mixed-noise / clamped context |
| Future initialization | Gaussian noise | Gaussian noise |
| Reverse chain | Yes | Yes |
| Latent dynamics | Implicit | Explicit conditioning rollout |
| Role of $z$ | None or internal features | Physical trajectory conditioner/guidance |
| Training | Random noise-level denoising | Random noise-level denoising conditioned on $z$ |
| Sampling | Unrolled reverse chain | Unrolled reverse chain conditioned on $z$ |
| Advantage | Strong visual generation | Adds physical extrapolation bias |
| Risk | Long-horizon drift | Quality depends on quality/identifiability of $z$ |

## 16.4 DF versus noisy-LVM versus conditional diffusion decoder

The three formulations can be summarized as follows.

### DF/DFoT

$$
x_\theta:
(x_\tau,\tau,s)
\mapsto
x_s.
$$

The model directly learns denoising.

### Noise-indexed LVM

$$
x_\tau
\mapsto
q_\phi(z\mid x_\tau,\tau)
\mapsto
p_\psi(x_s\mid z,s).
$$

The model learns denoising as posterior prediction through a shared latent dynamical prior.

### Conditional diffusion decoder

$$
x_0^{1:C}
\mapsto
q_\phi(\xi\mid x_0^{1:C})
\mapsto
z^{C+1:T}
$$

and then

$$
x_\tau^{C+1:T}
\mapsto
p_\theta(x_s^{C+1:T}\mid x_\tau^{C+1:T},z^{C+1:T},x_0^{1:C}).
$$

The latent dynamics provide extrapolative structure, while diffusion remains the sampler.

---

# 17. Conceptual summary and recommended positioning

The posterior-predictive noisy-LVM formulation follows naturally from the principle:

$$
\boxed{
\text{All noisy versions of a physical video should be explainable by the same latent dynamical prior.}
}
$$

This leads to

$$
p(x_u)
=
\int
p_\eta(z)p_\psi(x_u\mid z,u)\,dz,
$$

and therefore

$$
p(x_s\mid x_\tau)
=
\int
p(z\mid x_\tau)p_\psi(x_s\mid z,s)\,dz.
$$

This formulation is mathematically principled and clarifies how a shared physical prior can be connected to frame-specific noising. It also makes explicit that high-noise observations induce broad, prior-dominated latent posteriors.

However, if the clean decoder $p_\psi(x_0\mid z)$ is a complete high-fidelity generator, then diffusion is not necessary at sampling time. The model becomes closer to a structured video VAE or state-space model.

Therefore, if the goal is to preserve the strengths of DF/DFoT, the stronger practical formulation is the conditional diffusion decoder:

$$
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C}).
$$

In this formulation:

$$
z^{C+1:T}
$$

provides physical extrapolation, while the diffusion reverse process generates the future frames.

The most coherent practical recommendation is therefore:

$$
\boxed{
\text{Infer a latent physical rollout from the clean context, then use it to condition or guide a DF/DFoT-style reverse diffusion sampler for the future frames.}
}
$$

This separates responsibilities:

$$
\boxed{
\text{latent dynamics}
\quad\Rightarrow\quad
\text{long-horizon physical structure},
}
$$

$$
\boxed{
\text{diffusion denoising}
\quad\Rightarrow\quad
\text{pixel-level generation and visual realism}.
}
$$

The noise-indexed LVM remains valuable as a theoretical foundation. It explains why the same latent prior across all noise levels leads to a posterior-predictive denoising distribution. The conditional diffusion decoder is the more operationally useful formulation when one wants diffusion to remain the actual sampler rather than merely a training-time corruption or data-augmentation device.

---

## Appendix A. Compact notation summary

### Clean video

$$
x_0^{1:T}=(x_0^1,\dots,x_0^T).
$$

### Framewise noising

$$
x_{\tau^t}^t
=
\sqrt{\alpha_{\tau^t}}x_0^t
+
\sqrt{1-\alpha_{\tau^t}}\epsilon_{\tau^t}^t.
$$

### Latent dynamics prior

$$
p_\eta(z^{1:T})
=
p_\eta(z^1)
\prod_{t=1}^{T-1}
p_\eta(z^{t+1}\mid z^t).
$$

### Deterministic latent rollout

$$
z^t=\Phi_\eta(t;\xi),
\qquad
\xi\sim p_\eta(\xi).
$$

### Noise-indexed emission

$$
p_\psi(x_u^t\mid z^t,u)
=
\int
q_u(x_u^t\mid x_0^t)
p_\psi(x_0^t\mid z^t)
\,dx_0^t.
$$

### Noisy-LVM marginal

$$
p(x_{u^{1:T}}^{1:T})
=
\int
p_\eta(z^{1:T})
\prod_{t=1}^T
p_\psi(x_{u^t}^t\mid z^t,u^t)
\,dz^{1:T}.
$$

### Posterior predictive

$$
p(x_s\mid x_\tau)
=
\int
p(z\mid x_\tau)p(x_s\mid z,s)
\,dz.
$$

### Conditional diffusion decoder

$$
p_\theta(x_0^{C+1:T}\mid z^{C+1:T},x_0^{1:C})
=
\int
\prod_{k=0}^{K-1}
p_\theta(x_{u_{k+1}}^{C+1:T}\mid x_{u_k}^{C+1:T},z^{C+1:T},x_0^{1:C})
\,dx_{u_1:u_{K-1}}.
$$

---

## Appendix B. Minimal recommended experimental decomposition

A practical research program should compare at least three variants.

### Baseline 1: DF/DFoT

$$
x_\theta(x_\tau,\tau,s)\approx x_s.
$$

No explicit physical latent.

### Baseline 2: pure latent dynamics

$$
x_0^{1:C}
\to
q_\phi(\xi\mid x_0^{1:C})
\to
z^{C+1:T}
\to
p_\psi(x_0^{C+1:T}\mid z^{C+1:T}).
$$

No diffusion sampler at inference time.

### Proposed hybrid: latent-conditioned DF/DFoT

$$
x_0^{1:C}
\to
q_\phi(\xi\mid x_0^{1:C})
\to
z^{C+1:T},
$$

then

$$
x_1^{C+1:T}
\to
x_{u_1}^{C+1:T}
\to
\cdots
\to
x_0^{C+1:T}
$$

using

$$
p_\theta(x_{u_{k+1}}^{C+1:T}\mid x_{u_k}^{C+1:T},z^{C+1:T},x_0^{1:C}).
$$

This final formulation best matches the goal of combining:

$$
\text{DF/DFoT mixed-noise training}
$$

with

$$
\text{a shared structured physical prior for extrapolation}.
$$
