# Hierarchical DDLP Trajectory Refinement: Formulations, Trade-offs, and Experimental Plan

## 1. Scope and notation

Consider a trained DDLP-style latent dynamics prior and a future horizon of length $H$. Let

$$
D_p = D^{(0)} \in \mathbb{R}^{H\times K\times d}
$$

denote the prior-generated future displacement trajectory and

$$
D_q = D^{(H)}
$$

denote the posterior-inferred trajectory extracted from the corresponding ground-truth future.

A posterior-prefix/prior-suffix corruption family is constructed as

$$
D^{(k)}
=
\left[
D^q_{1:k},
F_\eta\!\left(D^q_{1:k}\right)_{k+1:H}
\right],
\qquad k=0,\ldots,H,
$$

where the suffix is re-rolled by the frozen DDLP prior $F_\eta$ after replacing the first $k$ future displacements by posterior values. Hence

$$
D^{(0)}=D_p,
\qquad
D^{(H)}=D_q.
$$

The purpose of this construction is to obtain intermediate trajectories that reflect different amounts of open-loop prior error without relying on Euclidean interpolation between $D_p$ and $D_q$.

The discussion below separates three model-augmented refinement formulations built around this family:

- **A. Learned continuous path + flow-matching refiner**;
- **B. Discrete flow-map refiner**;
- **C. Global multi-corruption residual denoiser**.

These should be viewed as progressively different answers to the same question: how much structure beyond ordinary multi-step prior fine-tuning is actually required to improve long-horizon DDLP forecasting?

---

# 2. Formulation A — Learned continuous path + flow-matching refiner

## 2.1 Definition

The discrete corruption path $\{D^{(k)}\}_{k=0}^H$ is first approximated by a continuous interpolator

$$
I_\phi(D_p,D_q,s_k,C) \approx D^{(k)},
\qquad
s_k = \frac{k}{H},
$$

where $C$ contains context, object, and environment information.

The interpolator defines a differentiable path

$$
\Gamma_\phi(s)
=
I_\phi(D_p,D_q,s,C),
\qquad s\in[0,1],
$$

with endpoint constraints

$$
\Gamma_\phi(0)=D_p,
\qquad
\Gamma_\phi(1)=D_q.
$$

The path model may be trained through

$$
\mathcal L_{\mathrm{path}}
=
\mathbb E_k
\left[
 d\!\left(\Gamma_\phi(s_k),D^{(k)}\right)
\right].
$$

A flow refiner is then trained against the learned path tangent

$$
u_\phi(s)=\partial_s\Gamma_\phi(s)
$$

using

$$
\mathcal L_{\mathrm{FM}}
=
\mathbb E_s
\left[
\left\|
 v_\theta(\Gamma_\phi(s),s;D_p,C)
-
\operatorname{sg}[\partial_s\Gamma_\phi(s)]
\right\|^2
\right].
$$

At inference,

$$
D(0)=D_p,
\qquad
\frac{dD}{ds}=v_\theta(D,s;D_p,C),
\qquad s:0\to1.
$$

## 2.2 Advantages

1. **Continuous transport supervision.**  The model is trained at many refinement states rather than only against an endpoint loss. This preserves the main attraction of flow matching: learning a progressive vector field rather than a single source-to-target mapping.

2. **Avoids hand-designed linear CFM interpolation.**  The path is fitted to model/data-derived corruption states $D^{(k)}$, so the transport geometry is not assumed to be the Euclidean segment

   $$
   (1-s)D_p+sD_q.
   $$

3. **Potentially supports variable-step refinement.**  Once a stable continuous field is learned, inference can trade numerical cost against refinement accuracy by changing the ODE solver or number of steps.

## 2.3 Disadvantages

1. **Requires a smoothness assumption that may be false.**  The sequence $D^{(k)}$ can change discontinuously when replacing one more posterior point changes collision timing, contact identity, or the entire downstream interaction topology. Fitting a differentiable $\Gamma_\phi$ may smooth over precisely the hybrid transitions that matter most.

2. **Two-stage approximation error.**  The learned vector field is supervised by the derivative of another learned model. Errors in $I_\phi$ propagate into $\partial_s\Gamma_\phi$, so the FM stage can faithfully learn the wrong refinement geometry.

3. **The path index $s$ is not obviously meaningful off the oracle path.**  At inference, numerical integration generates states that need not coincide with $\Gamma_\phi(s)$. A scalar path coordinate is therefore well defined on the learned oracle path but not necessarily for arbitrary model-generated trajectories.

---

# 3. Formulation B — Discrete flow-map refiner

## 3.1 Definition

Instead of forcing a continuous interpolation, learn a discrete map

$$
G_\theta(D,k,m,C)
$$

that predicts the trajectory at refinement level $m>k$. With residual parameterization,

$$
G_\theta(D,k,m,C)
=
D+R_\theta(D,k,m,C).
$$

For oracle pairs,

$$
\mathcal L_{\mathrm{pair}}
=
\mathbb E_{k<m}
\left[
\left\|
G_\theta(D^{(k)},k,m,C)-D^{(m)}
\right\|^2
\right].
$$

An endpoint term emphasizes posterior recovery,

$$
\mathcal L_{\mathrm{end}}
=
\mathbb E_k
\left[
\left\|
G_\theta(D^{(k)},k,H,C)-D_q
\right\|^2
\right],
$$

and a semigroup-style consistency objective can enforce

$$
G_\theta(D^{(k)},k,m,C)
\approx
G_\theta\!\left(
G_\theta(D^{(k)},k,j,C),
 j,m,C
\right),
\qquad k<j<m.
$$

## 3.2 Advantages

1. **No smooth-path assumption.**  It can represent abrupt changes between refinement levels and is therefore better aligned with hybrid/contact dynamics than a continuous interpolator.

2. **Richer supervision than endpoint denoising.**  Training can exploit pairs

   $$
   D^{(k)}\to D^{(m)},
   \qquad k<m,
   $$

   rather than only $D^{(k)}\to D_q$. The extra information is structural rather than merely quantitative: it describes how different refinement levels compose.

3. **Natural multi-step composition.**  The semigroup objective explicitly tests whether one large refinement agrees with several smaller refinements, making the model naturally suitable for variable-depth iterative refinement.

## 3.3 Disadvantages

1. **Posterior-prefix indices are oracle coordinates, not intrinsic state variables.**  The pair $(k,m)$ is well defined for the constructed training path because posterior information is available. A model-generated state at inference need not correspond to any unique $D^{(k)}$.

2. **Training may overfit the artificial ordering of the prefix construction.**  Learning every $k\to m$ transition assumes that the posterior-prefix sequence is itself a meaningful refinement geometry, rather than merely a useful family of structured corruptions.

3. **Composition can amplify state-distribution mismatch.**  During training, the map receives oracle states $D^{(k)}$; during iterative inference it receives its own imperfect outputs. Once the model leaves the oracle path, the index tuple can cease to describe the actual state of refinement.

## 3.4 Challenges caused specifically by the posterior-prefix-indexed tuple

The central issue is that the tuple

$$
(D^{(k)},k,m,C)
$$

contains an **oracle-derived refinement coordinate**. During training, $k$ means exactly that the first $k$ future displacements were replaced by posterior values and the remaining suffix was re-rolled by the prior. During inference, a prediction

$$
\widetilde D^{(j)}
=
G_\theta(D^{(k)},k,j,C)
$$

need not have this structure at all.

Consequently:

- there may be no unique $j$ such that $\widetilde D^{(j)}$ corresponds to the oracle corruption family;
- a small change in one collision time can make the downstream trajectory topologically different from all oracle prefix states;
- the same nominal index may correspond to very different actual error magnitudes across examples;
- the semantics of the requested transition $j\to m$ become ambiguous once the current state was generated by the model rather than by posterior-prefix replacement;
- recursive composition therefore risks becoming a sequence of increasingly off-distribution calls to a map trained on oracle-indexed inputs.

These issues are intrinsic to the indexed formulation and should be treated as a primary empirical risk rather than a minor implementation detail.

---

# 4. Formulation C — Global multi-corruption residual denoiser

## 4.1 Definition

The same posterior-prefix family is used only to generate a diverse set of corrupted source trajectories. Every corruption level is trained directly against the final posterior trajectory.

Define

$$
R_k^\star
=
D_q-D^{(k)}.
$$

A bidirectional global denoiser is trained as

$$
R_\theta(D^{(k)},D_p,s_k,C)
\approx
R_k^\star,
\qquad
s_k=\frac{k}{H},
$$

with

$$
\mathcal L_{\mathrm{res}}
=
\mathbb E_k
\left[
\left\|
R_\theta(D^{(k)},D_p,s_k,C)
-
(D_q-D^{(k)})
\right\|^2
\right].
$$

The denoiser may process the entire future trajectory noncausally. Its simplest inference rule is one-shot:

$$
D_{\mathrm{ref}}
=
D_p+R_\theta(D_p,D_p,s_0,C).
$$

An iterative extension repeatedly applies the global correction operator to its own previous output.

## 4.2 Advantages

1. **Simpler objective than explicit transport.**  It uses the posterior-prefix family as a corruption curriculum while retaining the unambiguous target $D_q$.

2. **Directly isolates the benefit of bidirectional trajectory reasoning.**  The model can use the whole predicted future to correct early mistakes, including evidence of an earlier collision error that becomes obvious only later in the rollout.

3. **Safe one-shot deployment baseline.**  If used only once from $D_p=D^{(0)}$, the inference source is exactly represented during training; no iterative state-distribution shift is required.

## 4.3 Disadvantages

1. **Endpoint residuals do not model refinement geometry.**  Every source is mapped directly to $D_q$, so the model does not explicitly learn how partial corrections should compose.

2. **Iterative use creates a new distribution shift.**  A model-generated state

   $$
   \widetilde D
   =D+R_\theta(D,\ldots)
   $$

   generally does not belong to the oracle corruption family.

3. **The scalar corruption index can become semantically invalid.**  A self-generated trajectory may have different levels of error across objects, times, and interaction events, so assigning a single posterior-prefix-derived $s_k$ can mischaracterize its state.

## 4.4 Challenges caused specifically by posterior-prefix-indexed conditioning

For oracle examples, $s_k=k/H$ has a precise construction-level meaning: it records how much of the future was replaced by posterior information before re-rolling the suffix. It does **not** necessarily measure geometric distance, dynamical plausibility, or remaining forecast error.

For model-generated trajectories this distinction becomes critical. After one global update, the model can change a collision time and thereby change the whole downstream branch. The resulting trajectory may be simultaneously:

- more accurate in one region;
- less accurate in another;
- closer to an oracle corruption with index $k_1$ under one metric;
- closer to a different index $k_2$ under another;
- outside the oracle corruption family altogether.

Therefore an indexed tuple such as

$$
(\widetilde D,D_p,\widetilde s,C)
$$

may require assigning a scalar coordinate to a state for which no such intrinsic coordinate exists. If iterative refinement depends strongly on that coordinate, this can introduce a substantial train-test mismatch.

As with formulation B, this is a structural limitation of using the posterior-prefix index as an input variable, not simply a hyperparameter-selection issue.

---

# 5. Relationship between the three formulations

The formulations can be organized by what they assume about the refinement process.

| Formulation | Supervision | Assumption about refinement geometry | Natural inference |
|---|---|---|---|
| **A. Learned continuous path + FM** | Tangent field along a learned path | Refinement can be represented by a sufficiently smooth continuous curve | ODE integration |
| **B. Discrete flow map** | Arbitrary oracle level $k\to m$ | Refinement is discrete but levels form a meaningful compositional ordering | One or several discrete jumps |
| **C. Global multi-corruption residual denoiser** | Every corruption $k\to D_q$ | Intermediate levels are useful sources, but need not define a transport path | One-shot or iterative global denoising |

C is the least committal about the geometry of the prefix family; B treats that family as a discrete transport structure; A additionally assumes that it can be embedded into a useful continuous path.

This gives a conceptual hierarchy

$$
\boxed{
\text{corruption curriculum}
\;\longrightarrow\;
\text{discrete transport}
\;\longrightarrow\;
\text{continuous transport field}.
}
$$

---

# 6. Stage-wise experimental plan

A scientifically useful evaluation should not compare ordinary rollout MSE directly against the most elaborate transport refiner. The intervention should be decomposed into largely orthogonal axes:

1. **loss geometry**;
2. **stochastic versus point-estimate prior training**;
3. **additional refiner model versus direct prior fine-tuning**;
4. **causal versus bidirectional temporal information**;
5. **single-source versus multi-corruption supervision**;
6. **one-shot versus iterative inference**;
7. **endpoint denoising versus explicit transport supervision**.

## Stage A — Strengthen model-free causal prior fine-tuning

### A0. Standard multi-step rollout MSE

$$
\mathcal L_{A0}
=
\sum_{h=1}^{H}
 w_h\|\hat q_h-q_h^q\|^2.
$$

Purpose: establish the baseline effect of backpropagating through an autoregressive DDLP rollout.

### A1. Structured/event-aware rollout objective

Augment position error with velocity, relative-object, environment, and interaction-event terms.

Purpose: determine whether apparent long-horizon failure is partly caused by a pointwise loss that is poorly aligned with hybrid interaction dynamics.

## Stage B — Distributional prior fine-tuning without a refiner

Sample multiple futures

$$
D_p^{(m)}\sim p_\eta(D\mid C)
$$

and optimize probabilistic/distributional objectives in addition to or instead of mean rollout error.

Purpose: determine whether the posterior future already lies in a meaningful region of the stochastic prior distribution and whether uncertainty calibration improves forecasting without introducing an auxiliary model.

## Stage C — Causal one-shot residual refiner

Freeze the prior and learn

$$
R_{\theta,t}^{\mathrm{causal}}
=
R_\theta(D^p_{1:t},C),
\qquad
D_{\mathrm{ref}}=D_p+R_\theta(D_p,C).
$$

Purpose: isolate the benefit of **model augmentation** while retaining the same causal information restriction as the prior.

## Stage D — Bidirectional one-shot residual refiner

Replace the causal residual architecture by a global noncausal model

$$
R_\theta^{\mathrm{bi}}(D^p_{1:H},C)
\approx
D_q-D_p.
$$

Purpose: isolate the benefit of **bidirectionality**. The comparison C $\to$ D tests whether future portions of the rough rollout contain useful evidence for correcting earlier predictions.

## Stage E — Bidirectional multi-corruption residual denoiser

Introduce the posterior-prefix corruption family

$$
D^{(k)}
=
[D^q_{1:k},F_\eta(D^q_{1:k})_{k+1:H}]
$$

and train formulation C in one-shot mode.

Purpose: isolate the benefit of **structured corruption supervision** without introducing iterative inference or explicit transport geometry.

Comparison D $\to$ E answers whether the prefix-reroll family is useful primarily as a corruption curriculum.

## Stage F — Iterative/on-policy bidirectional refinement

Apply the global refiner repeatedly and evaluate it on model-generated intermediate trajectories.

Purpose: isolate the benefit and risk of **iterative refinement** independently of explicit flow-map or continuous-flow assumptions.

Comparison E $\to$ F tests whether several global corrections outperform a single correction and quantifies the train-test gap induced by self-generated states.

## Stage G — Discrete transport supervision

Replace endpoint-only denoising by formulation B:

$$
D^{(k)}\to D^{(m)},
\qquad k<m,
$$

with compositional/semigroup tests.

Purpose: determine whether explicitly learning the progression between corruption levels provides additional benefit beyond multi-corruption endpoint denoising.

Comparison F $\to$ G isolates the value of **transport structure**.

## Stage H — Learned continuous transport field

If the empirical sequence $\{D^{(k)}\}$ is sufficiently regular, fit formulation A and train a continuous vector field.

Purpose: test whether replacing the discrete map by a continuous learned transport field provides useful additional supervision or variable-step inference benefits.

This stage should be attempted only after verifying empirically that the discrete prefix-reroll family admits a meaningful smooth approximation.

---

# 7. Key ablation logic

The hierarchy yields interpretable pairwise comparisons:

$$
\boxed{
A0\to A1:
\text{loss geometry}
}
$$

$$
\boxed{
A1\to B:
\text{distributional/stochastic prior supervision}
}
$$

$$
\boxed{
B\to C:
\text{benefit of adding a dedicated correction model}
}
$$

$$
\boxed{
C\to D:
\text{benefit of bidirectional information}
}
$$

$$
\boxed{
D\to E:
\text{benefit of posterior-prefix corruption supervision}
}
$$

$$
\boxed{
E\to F:
\text{benefit of iterative refinement}
}
$$

$$
\boxed{
F\to G:
\text{benefit of explicit discrete transport structure}
}
$$

$$
\boxed{
G\to H:
\text{benefit of a continuous vector-field representation}
}
$$

The principal methodological objective is therefore not to assume from the outset that flow matching is the correct refinement mechanism. Instead, the experiments should determine progressively whether DDLP forecasting requires: (i) a better loss, (ii) better probabilistic calibration, (iii) a separate corrector, (iv) bidirectional trajectory reasoning, (v) a structured corruption curriculum, (vi) iterative refinement, and finally (vii) an explicit discrete or continuous transport model.
