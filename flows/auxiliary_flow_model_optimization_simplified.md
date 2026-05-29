# Auxiliary Flow-Based Model for Conservative Guidance in the Simplified Rigid-Body Regime

Below is the version I would use for the **simplified regime**:

- **uniform static background**
- **$K$ rigid bodies**
- **no overlap / no occlusion**
- **short clip window**
- auxiliary model used only as a **motion analyzer / guidance score**, not as a video generator

This matches the theorem-friendly assumptions in the note: sequence-static background, explicit transported objects, and pairwise disjoint supports. It also stays close to the project’s preferred idea of **position-only conservative guidance** rather than a momentum-based latent Hamiltonian pipeline.

## 1) Objective definition

Let the training clip be

$$
X_{1:T}=(X_1,\dots,X_T), \qquad X_t:\Omega\to\mathbb R^C,
$$

with image domain $\Omega\subset\mathbb Z^2$.

For each frame $t$, define $K+1$ masks

$$
M_t=\{m_{k,t}\}_{k=0}^{K}, \qquad m_{k,t}:\Omega\to[0,1],
$$

where $k=0$ is background.

For rigid bodies with no deformation, use **translation-only per-object motion**:

$$
u_{0,t}(p)\equiv 0,
\qquad
u_{k,t}(p)\equiv a_{k,t}\in\mathbb R^2, \quad k=1,\dots,K.
$$

So the unknown motion variables are just

$$
U=\{a_{k,t}\}_{k=1,\dots,K}^{t=1,\dots,T-1}.
$$

Then the composite scene motion is

$$
v_t(p)=\sum_{k=1}^{K} m_{k,t}(p)\,a_{k,t}.
$$

Because the background is uniform and static, impose the following **structural constraints** instead of soft regularization:

$$
m_{k,t}(p)\ge 0,\qquad \sum_{k=0}^{K}m_{k,t}(p)=1,
$$

$$
u_{0,t}(p)=0,
$$

and no explicit occlusion ordering is needed.

The negative log-posterior becomes

$$
\mathcal E(M,U;X,\Theta)
=
\mathcal L_{\mathrm{obs}}(X;M,U,\Theta_{\mathrm{obs}})
+
\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}(M,U;\theta),
$$

with $\Theta=(\Theta_{\mathrm{obs}},\theta)$.

### Observation term

For this simplified regime, the cleanest choice is a transport-only photometric term:

$$
\mathcal L_{\mathrm{obs}}
=
\sum_{t=1}^{T-1}\sum_{p\in\Omega}
\rho\!\Bigl(
X_{t+1}(p)-X_t\bigl(p-v_t(p)\bigr)
\Bigr),
$$

where $\rho$ is a robust penalty such as Charbonnier.

Since the bodies are rigid and the background is uniform, this term is much less ambiguous than in natural video.

### Physics term

Extract one 2D object coordinate per body from the masks:

$$
q_{k,t}
=
\frac{\sum_{p\in\Omega} p\,m_{k,t}(p)}
{\sum_{p\in\Omega} m_{k,t}(p)+\varepsilon},
\qquad k=1,\dots,K.
$$

Stack the object coordinates:

$$
Q_t=[q_{1,t};\dots;q_{K,t}] \in \mathbb R^{2K}.
$$

Then define a learned discrete Lagrangian

$$
L_{d,\theta}(Q_t,Q_{t+1}),
$$

and use the DEL residual

$$
r_t(\theta)
=
D_2L_{d,\theta}(Q_{t-1},Q_t)
+
D_1L_{d,\theta}(Q_t,Q_{t+1}),
\qquad t=2,\dots,T-1.
$$

The conservative penalty is

$$
\mathcal L_{\mathrm{phys}}
=
\sum_{t=2}^{T-1}\omega_t\,\|r_t(\theta)\|^2.
$$

So the full inner optimization is

$$
(M^\star,U^\star)
=
\arg\min_{M,U}
\Bigl[
\mathcal L_{\mathrm{obs}}(X;M,U,\Theta_{\mathrm{obs}})
+
\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}(M,U;\theta)
\Bigr].
$$

This is the “regularized” version where conservative mechanics acts as a selector over motion/mask hypotheses rather than generating the flow by construction.

## 2) Forward pass

Use the following concrete forward pass.

### Inputs

- clip $X_{1:T}$
- known object count $K$
- model parameters $\Theta=(\Theta_{\mathrm{obs}},\theta)$

### Step 1: initialize latent variables

An inference network produces initial mask logits and translations:

$$
(\ell^{(0)},a^{(0)}) = g_{\phi}(X_{1:T}),
$$

where $\phi\subset\Theta_{\mathrm{obs}}$.

Shapes:

- $\ell^{(0)}\in\mathbb R^{T\times (K+1)\times H\times W}$
- $a^{(0)}\in\mathbb R^{(T-1)\times K\times 2}$

### Step 2: convert logits to masks

For each frame $t$ and pixel $p$,

$$
m_{k,t}^{(r)}(p)
=
\frac{\exp(\ell_{k,t}^{(r)}(p))}
{\sum_{j=0}^{K}\exp(\ell_{j,t}^{(r)}(p))}.
$$

This gives a soft partition of the frame into $K$ bodies plus background.

### Step 3: build per-object motion fields

For rigid translation-only motion,

$$
\nu_{0,t}^{(r)}(p)\equiv 0,
\qquad
\nu_{k,t}^{(r)}(p)\equiv a_{k,t}^{(r)}, \quad k=1,\dots,K.
$$

So $f_{\text{flow}}$ is trivial here:

$$
f_{\text{flow}}(\eta_{k,t}) = a_{k,t}.
$$

### Step 4: compose scene motion

$$
v_t^{(r)}(p)=\sum_{k=1}^{K} m_{k,t}^{(r)}(p)\,a_{k,t}^{(r)}.
$$

### Step 5: compute observation loss

$$
\mathcal L_{\mathrm{obs}}^{(r)}
=
\sum_{t=1}^{T-1}\sum_{p\in\Omega}
\rho\!\Bigl(
X_{t+1}(p)-X_t\bigl(p-v_t^{(r)}(p)\bigr)
\Bigr).
$$

### Step 6: extract object coordinates

$$
q_{k,t}^{(r)}
=
\frac{\sum_{p\in\Omega} p\,m_{k,t}^{(r)}(p)}
{\sum_{p\in\Omega} m_{k,t}^{(r)}(p)+\varepsilon},
\qquad k=1,\dots,K.
$$

Then stack

$$
Q_t^{(r)}=[q_{1,t}^{(r)};\dots;q_{K,t}^{(r)}].
$$

### Step 7: compute physics loss

$$
r_t^{(r)}
=
D_2L_{d,\theta}(Q_{t-1}^{(r)},Q_t^{(r)})
+
D_1L_{d,\theta}(Q_t^{(r)},Q_{t+1}^{(r)}),
$$

$$
\mathcal L_{\mathrm{phys}}^{(r)}
=
\sum_{t=2}^{T-1}\omega_t^{(r)}\|r_t^{(r)}\|^2.
$$

### Step 8: form total energy

$$
\mathcal E^{(r)}
=
\mathcal L_{\mathrm{obs}}^{(r)}
+
\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}^{(r)}.
$$

That is the full forward pass for one refinement stage.

## 3) Inference mechanism choices

This inner problem is nonconvex, so the main design choice is how to infer $M,U$ for a clip.

### Choice A: pure per-clip optimization

Optimize $(\ell,a)$ directly for each clip:

$$
(\ell^\star,a^\star)=\arg\min_{\ell,a}\mathcal E(\ell,a;X,\Theta).
$$

This is the cleanest MAP formulation, but it is slow and initialization-sensitive.

### Choice B: amortized inference only

Use a network

$$
g_\phi(X_{1:T})=(\ell,a)
$$

and train $\phi$ end-to-end to minimize the final energy.

This is fast, but it may learn a biased inference map.

### Choice C: amortized initialization + refinement

This is the recommended option.

1. initialize
   $$
   (\ell^{(0)},a^{(0)})=g_\phi(X_{1:T}),
   $$
2. run $R$ gradient-refinement steps:
   $$
   \ell^{(r+1)}=\ell^{(r)}-\alpha_\ell \nabla_\ell \mathcal E^{(r)},
   \qquad
   a^{(r+1)}=a^{(r)}-\alpha_a \nabla_a \mathcal E^{(r)}.
   $$

This is the closest analogue of amortized MAP with refinement.

For the simplified dataset, Choice C is the best compromise:
- fast enough,
- still close to the true MAP problem,
- less brittle than pure optimization.

## 4) Application at forecasting time

Once the auxiliary model is trained, it is not used to predict RGB futures. It is used only to **score and guide** the diffusion model’s current forecast.

Suppose the diffusion model is generating a forecast and, at some denoising step $s$, there is a current window of generated frames

$$
\hat X^{(s)}_{1:T}.
$$

Run the auxiliary model on that current window:

1. infer
   $$
   (\hat M^{\star},\hat U^{\star})
   =
   \arg\min_{M,U}
   \mathcal E(M,U;\hat X^{(s)}_{1:T},\Theta),
   $$
   or use amortized inference plus refinement;

2. compute the auxiliary energy
   $$
   \Psi\bigl(\hat X^{(s)}_{1:T}\bigr)
   :=
   \mathcal E(\hat M^\star,\hat U^\star;\hat X^{(s)}_{1:T},\Theta).
   $$

Then use its gradient as a guidance signal:

$$
g_s
=
\nabla_{\hat X^{(s)}_{1:T}}
\Psi\bigl(\hat X^{(s)}_{1:T}\bigr).
$$

This is chained back to the current latent/noise state of the diffusion sampler, giving a guided update of the form

$$
z_{s-1}
=
\text{BaseStep}(z_s)
-
\gamma_s \nabla_{z_s}\Psi\bigl(\hat X^{(s)}_{1:T}(z_s)\bigr).
$$

So the auxiliary model contributes **only a differentiable conservative-motion score**.

### Practical forecasting use

For long-horizon forecasting, apply it on a sliding window over the most recent generated frames:

$$
\hat X_{\tau-T+1:\tau}.
$$

At each forecast step $\tau$, the auxiliary model asks:

- can these frames be explained by $K$ rigid moving regions on a static background?
- do the induced object trajectories satisfy the learned discrete Lagrangian approximately?

If the answer is no, the gradient pushes the diffusion sample toward a more conservative continuation.

## 5) Compact algorithm draft

**Training-time inner loop for one clip**

$$
(\ell^{(0)},a^{(0)}) \leftarrow g_\phi(X_{1:T})
$$

For $r=0,\dots,R-1$:

$$
m_{k,t}^{(r)}(p)\leftarrow \mathrm{softmax}_k(\ell_{k,t}^{(r)}(p))
$$

$$
\nu_{0,t}^{(r)}(p)\leftarrow 0,\qquad
\nu_{k,t}^{(r)}(p)\leftarrow a_{k,t}^{(r)}
$$

$$
v_t^{(r)}(p)\leftarrow \sum_{k=1}^{K} m_{k,t}^{(r)}(p)a_{k,t}^{(r)}
$$

$$
\mathcal L_{\mathrm{obs}}^{(r)}
\leftarrow
\sum_{t,p}\rho\!\bigl(X_{t+1}(p)-X_t(p-v_t^{(r)}(p))\bigr)
$$

$$
q_{k,t}^{(r)}
\leftarrow
\frac{\sum_p p\,m_{k,t}^{(r)}(p)}
{\sum_p m_{k,t}^{(r)}(p)+\varepsilon}
$$

$$
\mathcal L_{\mathrm{phys}}^{(r)}
\leftarrow
\sum_{t=2}^{T-1}
\left\|
D_2L_{d,\theta}(Q_{t-1}^{(r)},Q_t^{(r)})
+
D_1L_{d,\theta}(Q_t^{(r)},Q_{t+1}^{(r)})
\right\|^2
$$

$$
\mathcal E^{(r)}\leftarrow
\mathcal L_{\mathrm{obs}}^{(r)}+\lambda_{\mathrm{phys}}\mathcal L_{\mathrm{phys}}^{(r)}
$$

$$
\ell^{(r+1)}\leftarrow \ell^{(r)}-\alpha_\ell\nabla_\ell \mathcal E^{(r)},
\qquad
a^{(r+1)}\leftarrow a^{(r)}-\alpha_a\nabla_a \mathcal E^{(r)}.
$$

Return final $(M^\star,U^\star)$ and energy $\mathcal E^\star$.

---

For this simplified regime, this is the minimal model that keeps:

- explicit object discovery,
- explicit flow estimation,
- explicit conservative scoring,
- and a clean separation between the auxiliary analyzer and the diffusion generator.
