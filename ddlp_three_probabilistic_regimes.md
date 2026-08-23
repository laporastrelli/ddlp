# Three Probabilistic Regimes for DDLP-Based Long-Horizon Dynamics

## 1. Motivation and scope

DDLP is an object-centric variational video model in which the latent state of each frame is represented by a set of structured particles. In its native formulation, future prediction is performed through a sequential latent prior—PINT—which predicts the latent distribution at the next frame from a finite history of previous latent particles. The corresponding posterior remains frame-wise and tracking-based: each observed frame is encoded into a posterior latent state while using preceding particle states to preserve object identity.

This creates a characteristic training regime:

- every observed frame receives a posterior latent representation;
- every prior transition is trained locally against the posterior at the next frame;
- reconstruction is performed from posterior samples during training;
- open-loop prior rollout is mainly exercised at forecasting time.

The central question considered here is whether this probabilistic structure should be modified so that the prior is explicitly trained under multi-step rollout while retaining the probabilistic and object-centric benefits of DDLP.

Three regimes provide a useful continuum:

1. **Native DDLP-like regime** — posterior inference is performed at every frame and the prior is locally matched to the posterior.
2. **Single-shooting / latent-ODE-like regime** — one posterior-inferred latent state initializes the future, after which the complete future is generated only through the dynamical model.
3. **Interleaved regime** — posterior-inferred latent anchors are inserted sparsely, while the prior generates multi-step latent segments between anchors.

The three regimes differ primarily in **how frequently posterior information is reintroduced into the future latent trajectory**, and therefore in how strongly the dynamics model is exposed to open-loop rollout during training.

---

## 2. Shared notation

Let a video be

\[
X_{0:T} = (X_0,\ldots,X_T),
\]

and let

\[
Z_t
\]

denote the complete object-centric latent state associated with frame \(X_t\). For DDLP, \(Z_t\) may contain particle-wise attributes such as

\[
Z_t =
\left(
Q_t,
S_t,
D_t,
O_t,
C_t,
B_t,
\ldots
\right),
\]

where, schematically:

- \(Q_t\): object positions;
- \(S_t\): apparent scale;
- \(D_t\): depth;
- \(O_t\): object presence/transparency-related variables;
- \(C_t\): object content/appearance features;
- \(B_t\): background or scene-level information.

Let the first \(B+1\) frames be the burn-in or context:

\[
X_{0:B},
\]

and let the remaining frames be the future dynamical segment:

\[
X_{B+1:T}.
\]

We denote the tracking posterior by

\[
q_\phi(Z_t \mid H_t, X_t),
\]

where \(H_t\) represents the relevant latent history. In native DDLP, the encoder is tracking-based and uses previous particle states while encoding the current frame.

The prior is denoted by

\[
p_\theta(Z_t \mid H_t).
\]

For a PINT-like non-Markovian prior,

\[
H_t = Z_{t-k:t-1}.
\]

For a redesigned Markovian dynamical state, one may instead write

\[
H_t = S_{t-1},
\]

where \(S_{t-1}\) is an augmented sufficient state containing whatever kinematic information is needed for prediction.

The frame likelihood is shared across regimes:

\[
p_\psi(X_t \mid Z_t).
\]

The main distinction between the three regimes is therefore **not the observation model**, but the origin of the latent state supplied to that likelihood during training.

---

## 3. Regime I — Native DDLP-like sequential ELBO

### 3.1 Generative structure

The native DDLP-like regime uses a sequential latent-variable model:

\[
p_\theta(Z_{0:T},X_{0:T})
=
p(Z_0)
p_\psi(X_0\mid Z_0)
\prod_{t=1}^{T}
p_\theta(Z_t\mid H_t)
p_\psi(X_t\mid Z_t).
\]

The recognition model produces a posterior latent state at every observed frame:

\[
q_\phi(Z_{0:T}\mid X_{0:T})
=
q_\phi(Z_0\mid X_0)
\prod_{t=1}^{T}
q_\phi(Z_t\mid H_t,X_t).
\]

Thus every future frame has both:

- a predictive prior distribution;
- an encoder-derived posterior distribution.

### 3.2 ELBO structure

The sequential ELBO has the schematic form

\[
\mathcal L_{\text{DDLP}}
=
\sum_{t=0}^{T}
\mathbb E_q
\left[
\log p_\psi(X_t\mid Z_t)
\right]
-
\sum_{t=1}^{T}
\mathbb E_q
\left[
D_{\mathrm{KL}}
\left(
q_\phi(Z_t\mid H_t,X_t)
\;\|\;
p_\theta(Z_t\mid H_t)
\right)
\right].
\]

At every frame \(t\), the prior is encouraged to match the posterior at exactly that frame:

\[
p_\theta(Z_t\mid H_t)
\approx
q_\phi(Z_t\mid H_t,X_t).
\]

### 3.3 Relationship to DDLP training

This is the closest regime to native DDLP.

During training:

1. the current frame is encoded;
2. tracking information from preceding particles helps identify the same objects;
3. the posterior provides the latent state used for reconstruction;
4. the prior is trained by KL against that posterior;
5. the procedure repeats at the next frame.

The prior therefore receives strong next-step distributional supervision but comparatively little pressure to survive long uninterrupted rollout.

At forecasting time, however, the model must perform

\[
Z_{B+1}
\sim
p_\theta(Z_{B+1}\mid H_{B+1}),
\]

followed by

\[
Z_{B+2}
\sim
p_\theta(Z_{B+2}\mid H_{B+2}),
\]

and so on, without access to future posteriors.

Hence a train-test asymmetry appears:

\[
\boxed{
\text{training: repeated posterior correction}
\quad\neq\quad
\text{forecasting: uninterrupted prior rollout}.
}
\]

### 3.4 Advantages

**Strong tracking supervision.** Every frame is explicitly encoded, which is useful when objects become occluded, particles need re-identification, presence variables need updating, duplicate slots must be suppressed, or appearance changes strongly across time.

**Stable reconstruction learning.** The decoder is trained primarily on posterior samples that remain close to actual observed frames.

**Attribute disentanglement is easy to preserve.** Because every frame has an explicit posterior particle state, DDLP can maintain separate distributions for position, scale, depth, transparency and appearance-like variables.

**Local uncertainty is directly supervised.** The KL term calibrates the next-step prior distribution against the frame-wise posterior.

### 3.5 Limitations for long-horizon forecasting

The major weakness is that the prior is predominantly trained through **local one-step consistency**.

A model can perform well under

\[
p_\theta(Z_{t+1}\mid H_t)
\approx
q_\phi(Z_{t+1}\mid H_t,X_{t+1})
\]

while still developing severe error accumulation under

\[
p_\theta(Z_{B+1:T}\mid Z_{0:B}).
\]

Errors in position, velocity implicit in position history, collision timing, object identity, scale/depth, visibility, or content may compound when posterior resets disappear at forecasting time.

---

## 4. Regime II — Single-shooting / latent-ODE-like regime

### 4.1 Central idea

The single-shooting regime makes one future latent state act as the initial condition of the complete future dynamical rollout.

The first future latent is inferred through a posterior:

\[
q_\omega
\left(
Z_{B+1}
\mid
Z_{0:B},
X_{\mathcal O}
\right),
\]

where \(X_{\mathcal O}\) may be \(X_{B+1}\) only, for a filtering posterior, or \(X_{B+1:T}\), for a smoothing posterior.

The corresponding prior is

\[
p_\rho
\left(
Z_{B+1}
\mid
Z_{0:B}
\right).
\]

Once \(Z_{B+1}\) is sampled, all subsequent future latents are generated by the dynamical model:

\[
Z_{B+2:T}
=
\Phi_\theta
\left(
Z_{B+1};
Z_{0:B}
\right).
\]

There are no independent future posterior resets.

### 4.2 Generative factorization

Conditioning on the burn-in state, the future model can be written schematically as

\[
\begin{aligned}
&p_\Theta(
X_{B+1:T},
Z_{B+1}
\mid
Z_{0:B}
)
\\
={}&
p_\rho(Z_{B+1}\mid Z_{0:B})
\\
&\times
\prod_{t=B+1}^{T}
p_\psi
\left(
X_t
\mid
\widehat Z_t
\right),
\end{aligned}
\]

where

\[
\widehat Z_{B+1}=Z_{B+1},
\]

and for \(t>B+1\),

\[
\widehat Z_t
=
\Phi_\theta^{\,t-B-1}(Z_{B+1}).
\]

### 4.3 Variational posterior and ELBO

The variational family is

\[
q_\omega
\left(
Z_{B+1}
\mid
Z_{0:B},
X_{\mathcal O}
\right).
\]

The future ELBO becomes

\[
\begin{aligned}
\mathcal L_{\text{single}}
={}&
\mathbb E_q
\left[
\sum_{t=B+1}^{T}
\log
p_\psi
\left(
X_t
\mid
\widehat Z_t
\right)
\right]
\\
&-
D_{\mathrm{KL}}
\left[
q_\omega
\left(
Z_{B+1}
\mid
Z_{0:B},X_{\mathcal O}
\right)
\;\|\;
p_\rho
\left(
Z_{B+1}
\mid
Z_{0:B}
\right)
\right].
\end{aligned}
\]

This is analogous in spirit to latent-ODE formulations in which a posterior over an initial latent state initializes a continuous-time latent trajectory.

### 4.4 Why this changes the training pressure

The decisive difference from native DDLP is that

\[
Z_{B+2:T}
\]

cannot be independently corrected by the posterior.

If the latent dynamics make an early mistake, then later frames are decoded from the resulting incorrect rollout. The future likelihood therefore sends gradients through the entire trajectory:

\[
Z_{B+1}
\rightarrow
Z_{B+2}
\rightarrow
\cdots
\rightarrow
Z_T.
\]

The dynamical model is directly optimized for long-range reconstruction.

### 4.5 Relationship to DDLP

The burn-in can remain DDLP-like:

\[
q_\phi(Z_{0:B}\mid X_{0:B}),
\]

preserving object tracking, particle initialization, disentangled static attributes, and scene/background inference.

Only the future inference/generation mechanism changes.

Thus the model can be viewed as

\[
\boxed{
\text{DDLP tracking on burn-in}
+
\text{single variational shooting state}
+
\text{full future latent rollout}.
}
\]

### 4.6 Advantages

- **Direct training of long-horizon dynamics:** future reconstruction depends on the rolled-out latent trajectory itself.
- **Reduced train-test mismatch:** training and forecasting both use uninterrupted prior dynamics after initialization.
- **Strong dynamical bottleneck:** accurate future reconstruction requires the rolled-out latent state to remain informative.
- **Natural probabilistic initial-state uncertainty:** uncertainty can be concentrated in \(p_\rho(Z_{B+1}\mid Z_{0:B})\).

### 4.7 Limitations

- Tracking corrections disappear after the initial future state.
- Long-rollout optimization can be difficult.
- A smoothing posterior departs substantially from DDLP's causal tracking encoder.
- Native DDLP attribute semantics may be difficult to preserve if the dynamical state becomes too unconstrained.

---

## 5. Regime III — Interleaved posterior-anchor / prior-rollout regime

### 5.1 Central idea

The interleaved regime inserts posterior-inferred latent states only at selected future frames.

Let

\[
\mathcal A
=
\{
\tau_1,\tau_2,\ldots,\tau_M
\}
\subseteq
\{B+1,\ldots,T\}
\]

be the posterior-anchor times.

At each anchor:

\[
Z_{\tau_j}
\sim
q_\omega
\left(
Z_{\tau_j}
\mid
H_{\tau_j},
X_{\mathcal O_{\tau_j}}
\right).
\]

Between anchors, the latent state is generated only through the prior:

\[
Z_t
\sim
p_\theta(Z_t\mid H_t),
\qquad
t\notin\mathcal A.
\]

This yields

\[
q
\rightarrow
p
\rightarrow
p
\rightarrow
\cdots
\rightarrow
p
\rightarrow
q
\rightarrow
p
\rightarrow\cdots
\]

rather than posterior inference at every frame or one single posterior initialization.

### 5.2 Variational factorization

Define

\[
r_t(Z_t)
=
\begin{cases}
q_\omega
\left(
Z_t
\mid
H_t,
X_{\mathcal O_t}
\right),
&
t\in\mathcal A,
\\[2mm]
p_\theta
\left(
Z_t\mid H_t
\right),
&
t\notin\mathcal A.
\end{cases}
\]

Then

\[
q_{\mathcal A}
(Z_{B+1:T}\mid X,Z_{0:B})
=
\prod_{t=B+1}^{T}
r_t(Z_t)
\]

is a valid normalized approximate posterior.

### 5.3 ELBO

The dynamic ELBO becomes

\[
\begin{aligned}
\mathcal L_{\mathrm{inter}}
={}&
\mathbb E_{q_{\mathcal A}}
\left[
\sum_{t=B+1}^{T}
\log
p_\psi(X_t\mid Z_t)
\right]
\\
&-
\sum_{t\in\mathcal A}
\mathbb E_{q(Z_{<t})}
D_{\mathrm{KL}}
\left[
q_\omega
\left(
Z_t\mid H_t,X_{\mathcal O_t}
\right)
\;\|\;
p_\theta(Z_t\mid H_t)
\right].
\end{aligned}
\]

At non-anchor frames,

\[
q_{\mathcal A}(Z_t\mid\cdots)
=
p_\theta(Z_t\mid H_t),
\]

so the KL contribution is zero, but these frames still contribute

\[
\log p_\psi(X_t\mid Z_t)
\]

to the likelihood. Consequently, the prior-generated latent trajectory between anchors is directly trained through reconstruction.

---

## 6. Blockwise interpretation and connection to multiple shooting

Let

\[
\tau_1<\tau_2<\cdots<\tau_M
\]

be posterior-anchor times.

For each block \(j\),

\[
Z_{\tau_j}
\sim
q_\omega(Z_{\tau_j}\mid\cdots),
\]

and then

\[
\widehat Z_{\tau_j+1:\tau_{j+1}-1}
=
\Phi_\theta
\left(
Z_{\tau_j}
\right).
\]

The next posterior anchor is encouraged to agree with where the previous rollout predicts it should be through

\[
p_\theta
\left(
Z_{\tau_{j+1}}
\mid
Z_{\tau_j}
\right),
\]

yielding a KL term

\[
D_{\mathrm{KL}}
\left[
q_\omega(Z_{\tau_{j+1}}\mid\cdots)
\;\|\;
p_\theta(Z_{\tau_{j+1}}\mid Z_{\tau_j})
\right].
\]

This is closely related to the logic of **variational multiple shooting**: sparse variational anchor states initialize short dynamical rollouts, and consecutive anchors are coupled through a predictive continuity prior.

For DDLP, the shooting states remain structured object-centric particle states rather than undifferentiated latent ODE states.

---

## 7. Anchor spacing as a continuum between regimes

Let \(L\) be the number of prior-generated steps between posterior anchors.

### \(L=1\): native DDLP-like regime

\[
q\rightarrow q\rightarrow q\rightarrow q.
\]

Posterior inference occurs at every frame and prior supervision is almost entirely local.

### \(1<L<T-B\): interleaved regime

\[
q
\rightarrow
\underbrace{p\rightarrow\cdots\rightarrow p}_{L-1}
\rightarrow
q.
\]

The model alternates between tracking-based posterior resets and genuine open-loop prior rollout.

### \(L=T-B\): single-shooting regime

\[
q
\rightarrow
p
\rightarrow
p
\rightarrow
\cdots
\rightarrow
p.
\]

Only one posterior future state is inferred and the complete future is generated by the dynamics model.

Therefore,

\[
\boxed{
\text{Native sequential ELBO}
\;\longleftrightarrow\;
\text{Interleaved multiple shooting}
\;\longleftrightarrow\;
\text{Single shooting}.
}
\]

---

## 8. Filtering versus smoothing is an orthogonal axis

Anchor spacing should be distinguished from the amount of future information available to each posterior anchor.

### Filtering posterior

\[
q_\omega
\left(
Z_{\tau_j}
\mid
H_{\tau_j},
X_{\tau_j}
\right).
\]

This most closely preserves DDLP's original tracking architecture.

### Local smoothing posterior

\[
q_\omega
\left(
Z_{\tau_j}
\mid
H_{\tau_j},
X_{\tau_j:\tau_j+w}
\right).
\]

A short future window may help resolve transient ambiguity, occlusion, scale/depth changes, or identity uncertainty.

### Full smoothing posterior

\[
q_\omega
\left(
Z_{\tau_j}
\mid
H_{\tau_j},
X_{\tau_j:T}
\right).
\]

This gives the recognition model maximum information but departs most strongly from DDLP's forward tracking encoder.

Thus two independent variables arise:

\[
\boxed{
L=\text{posterior-anchor spacing}
}
\]

and

\[
\boxed{
w=\text{posterior observation horizon}.
}
\]

---

## 9. Why the interleaved regime is particularly attractive for DDLP

The interleaved formulation preserves two of DDLP's strongest properties:

1. **tracking-based posterior correction**, which can restore object identity, slot occupancy, appearance, depth, visibility and presence;
2. **structured latent supervision**, because anchor frames still receive direct posterior supervision over native DDLP attributes.

At the same time, it introduces **explicit multi-step prior rollout during training**. Between anchors, future reconstruction depends entirely on prior-generated latents.

The dynamics model therefore receives gradients from multiple future frames through the same rollout segment.

This directly challenges the mismatch between one-step prior fitting and long-horizon forecasting without abandoning DDLP's tracking architecture.

---

## 10. Stage 2 and Stage 2.5 implications

### Stage 2

Stage 2 has relatively simple observation dynamics:

- top-down camera;
- limited or no occlusion;
- persistent object appearance;
- planar motion.

Larger anchor spacing may therefore be feasible. A useful study could examine

\[
L\in\{1,4,8,16,32\}
\]

and measure how rollout quality changes as the prior is asked to generate increasingly long segments.

### Stage 2.5

Stage 2.5 introduces:

- perspective;
- apparent-scale variation;
- depth variation;
- partial/full occlusion;
- visibility changes;
- stronger view-dependent appearance changes.

Posterior anchors become more valuable because they can update depth, scale, transparency/presence, content and particle identity.

The interleaved regime therefore offers a compromise:

\[
\boxed{
\text{multi-step physical rollout}
+
\text{periodic object-centric posterior reset}.
}
\]

This may be more suitable than full single shooting for Stage 2.5.

---

## 11. Orthogonality to prior factorization

The three probabilistic regimes are orthogonal to how the latent transition is factorized.

For example,

\[
p(Z_{t+1}\mid H_t)
=
p_{\mathrm{mot}}
\left(
Q_{t+1}\mid H_t^{\mathrm{mot}}
\right)
p_{\mathrm{app}}
\left(
A_{t+1}
\mid
A_t,Q_{t+1},H_t
\right).
\]

The same factorized prior can be trained under:

- native sequential ELBO;
- interleaved multiple-shooting ELBO;
- single-shooting rollout ELBO.

This separation is important experimentally because it avoids confounding gains from a better prior architecture with gains from a better training paradigm.

---

## 12. Comparison table

| Property | Native DDLP-like | Interleaved | Single shooting |
|---|---|---|---|
| Posterior future anchors | Every frame | Sparse | Initial future state only |
| Prior rollout length during training | 1 step | \(L\) steps | Entire future |
| Frame likelihood | Shared DDLP likelihood | Shared DDLP likelihood | Shared DDLP likelihood |
| Prior/posterior KL | Every frame | Anchor frames only | Initial future state only |
| Tracking correction | Maximum | Periodic | Minimal |
| Long-rollout training pressure | Weakest | Intermediate | Strongest |
| Train/forecast mismatch | Largest | Reduced | Smallest |
| Optimization difficulty | Lowest | Intermediate | Highest |
| Suitability for occlusion-heavy data | High | Potentially high | More difficult |
| DDLP compatibility | Native | Strong | Requires larger modification |
| Relationship to latent ODEs | Weak | Multiple shooting-like | Strong |
| Stage 2 suitability | Baseline | Strong ablation | Plausible |
| Stage 2.5 suitability | Strong tracking baseline | Particularly attractive | Riskier |

---

## 13. Recommended experimental interpretation

The three regimes should be viewed as points on a continuum controlling how much future latent inference relies on posterior corrections during training.

A clean study should initially hold fixed:

- encoder;
- decoder;
- particle representation;
- prior architecture;

and vary only posterior-anchor spacing:

\[
L\in
\{1,2,4,8,16,32,T-B\}.
\]

This isolates the effect of **training the same prior under increasingly long open-loop segments**.

A second axis can vary posterior type through observation horizon \(w\):

\[
w\in
\{0,\text{local},\text{full future}\}.
\]

Only after understanding these effects should one simultaneously alter the prior structure itself—for example by replacing PINT with a relative motion prior, a kinematic state model, a sparse impulse/contact model, or a factorized motion/appearance prior.

---

## 14. Summary

### Native DDLP-like regime

\[
\boxed{
q\rightarrow q\rightarrow q\rightarrow\cdots
}
\]

Every frame is posterior-inferred and every prior step is locally matched through KL. This preserves tracking and attribute supervision but exposes the prior weakly to long open-loop rollout during training.

### Single-shooting / latent-ODE-like regime

\[
\boxed{
q\rightarrow p\rightarrow p\rightarrow\cdots\rightarrow p
}
\]

One future latent state is inferred and the entire future is generated through the dynamics model. This gives the strongest long-horizon training pressure but sacrifices future posterior corrections.

### Interleaved regime

\[
\boxed{
q
\rightarrow
p\rightarrow\cdots\rightarrow p
\rightarrow
q
\rightarrow
p\rightarrow\cdots
}
\]

Sparse posterior anchors periodically reset the latent trajectory, while intervening frames are generated directly by the prior and trained through reconstruction likelihood.

The three regimes therefore define a probabilistically clean continuum:

\[
\boxed{
\text{sequential ELBO}
\;\longleftrightarrow\;
\text{sparse variational multiple shooting}
\;\longleftrightarrow\;
\text{single shooting}.
}
\]

For DDLP, the interleaved regime is especially compelling because it preserves the object-tracking machinery needed for rich 3D observations while making multi-step prior rollout an explicit part of training rather than something exercised only at forecasting time.
