# Origin154 closing mutations: four executable reserve operators

## Evidence boundary and historical continuity

These are proposed next-experiment operators, added after the frozen154 outcomes. They do not modify `PLAN154.json`, the gate, teachers, student fits, native search, scoring, or MathHarness credit. Their implementation evidence is execution of pure numerical helpers. No154 held-out state, reference, game or timing outcome may be reused to tune a future evaluation and then presented as independent validation. A future test needs a new frozen training/calibration/evaluation split and fully charged execution.

The novelty check read all1,011 contextual records in `RESURRECTION153.json`, all791 retained source payloads, the20 final153 candidates, and the existing154 R01–R10/C01–C06 theory documents. The registry and parent harness SHA256 are recorded in `MUTATION_CLOSE154.json`. This is a bounded text search followed by a mechanism comparison, not a claim of worldwide novelty or a proof that every older implementation is semantically different.

Two initially attractive approaches were explicitly **not** admitted as new mechanisms. Protected auxiliary-gradient projection already appears in Origin146 R05 and N151-14. Conditional-variance risk decomposition already appears in N151-03. A general projection application is also related to Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS2020, https://arxiv.org/abs/2001.06782. The present C07 introduces an active-set directional treatment specific to the tied-best154 hinge. C10 prices an additional causal observation before a binary memory-routing decision; it does not rediscover the value-of-computation objective.

The first154 analysis reports that D/G lowers the hinge while worsening the ordinary held-out CE+MSE. That establishes an empirical tradeoff in this finite panel; it does not establish an optimizer bug or identify its cause. The independent review also reports zero typed aliases on all1,104 reference roots. Thus the tested154 hinge is an action-gap intervention with zero alias floor on those roots. The collision-removal construction below is a reserve, not an explanation of observed154 improvement.

## N154-C07 — first-kink directional model for the tied-best hinge

**Reuse.** Keep the original class-worst-member scores, explicit teacher provenance, and the separation between base loss and action-gap loss. Keep older primary-loss guards as reused machinery. The new concrete operator resolves the direction of the difference of two maxima instead of treating an arbitrary selected subgradient as the directional derivative.

Let frozen class scores be v_i, v*=max_i v_i, J={i:v_i=v*}, and b_i=v*−v_i. Write

\[
h(z)=\max_i(b_i+z_i)-\max_{j\in J}z_j.
\]

For a proposed logit direction u, define A=argmax_i(b_i+z_i), B=argmax_{j∈J}z_j. The exact right directional derivative is

\[
h'(z;u)=\max_{i\in A}u_i-\max_{j\in B}u_j.
\]

To prove this, each maximum is the upper envelope of finitely many affine functions in t along z+t u. At t=0, the largest slope among the tied active branches wins immediately to the right. Subtract the two right slopes. This is valid even though h is generally nonconvex when J has several elements.

Let M=max_i(b_i+z_i), s_A=max_A u_i and N=max_J z_j, s_B=max_B u_j. The first possible envelope switch is

\[
\tau=\min\left(
 \left\{\frac{M-b_i-z_i}{u_i-s_A}:u_i>s_A\right\}
 \cup\left\{\frac{N-z_j}{u_j-s_B}:j\in J,\ u_j>s_B\right\}
 \right),
\]

with the empty minimum equal to +∞. Every included numerator is strictly positive. For0≤t≤τ,

\[
h(z+t u)=h(z)+t h'(z;u).
\]

Consequently h'<0 certifies a reduction on this logit segment for any0<t≤τ. The theorem does not certify the base CE+MSE or game quality. It also does not describe an arbitrary nonlinear-network parameter update: the logit path must be affine, as in a final linear-head update with fixed features, or explicitly evaluated afterward.

**Counterexample and limits.** For v=(0,0,−1), z=(0,0,−1), u=(0,−1,1), choosing active numerator i=0 and denominator j=0 gives a selected slope0, while the true directional derivative is1. This is a nonsmooth mathematical distinction, not evidence that154 autograd was implemented incorrectly. For v=(0,−1), z=(2,0), u=(0,2), the first switch isτ=1/2; extrapolating the initial slope past it fails.

**Code and evidence.** `hinge_line_model` returns h, the right derivative, active sets and τ in O(|I|) time and memory.19,683 finite three-class cases were checked against independent exact-rational evaluations, plus the explicit tie and switch counterexamples. The prototype uses float arithmetic; the mathematical endpoint is not a certified floating-point enclosure. Status: derived; finite numerically checked; reserve implementation verified; not used by154 SGD.

## N154-C08 — complete-pipeline selection against a convex hull of timing environments

**Reuse.** Keep all-inclusive paired CPU accounting and the paid-gate null control. Repeated windows remain repeated observations of the same semantic states. The new application converts disagreement between timing environments into an explicitly scoped robust admission action rather than fitting a threshold after seeing a favorable average.

Let A be a **complete candidate pipeline**, either M or G, and F the complete baseline. In particular G includes the gate's cost even when its internal memory decision is bypass. Suppose a given causal context has true mean net gains Δ_w=E[C_F−C_A] in environments w=1,…,W. An outer choice made before either pipeline runs chooses the entire A pipeline with probability d and otherwise runs F; this d is not the internal154 memory_admit probability. Assume any common outer-selection overhead is charged to both comparators, and the deployment environment is an unknown mixture α over exactly these environments. Then

\[
\inf_{\alpha\in\Delta_W}\sum_w\alpha_w d\Delta_w
=d\min_w\Delta_w.
\]

Linearity gives the equality because a mixture can put all mass on a least-gain environment. Maximizing over d gives d*=1 if min_wΔ_w>0, and d*=0 if min_wΔ_w<0; the implementation chooses0 on a tie. Choosing complete F has gain0 against the comparator paying the same outer-selection overhead. If the actual comparator is bare F and the outer selector costs k, the gain is dΔ−k; that cost cannot disappear merely because d=0. This is an exact finite minimax decision under the declared mixture and accounting assumptions.

The currently deployed154 **internal** gate is a different decision. With retrieval-only gain m=C_F−C_M and always-paid gate cost g, its gain is d m−g, including−g on bypass. It is not d(m−g). For a fixed environment-independent g, the corresponding robust objective is d min_w m_w−g. For environment-dependent g_w, retain min_w(d m_w−g_w). An option to bypass the whole paid gate is an additional outer action with its own acquisition cost. `paid_query_gate_gain` encodes this internal accounting explicitly.

Actual154 window means can instantiate only a **plug-in diagnostic hull**. They have sampling noise, and a future environment need not lie in their convex hull. No population risk bound, confidence interval or guaranteed future CPU saving follows from two observed windows. If input gains already include gate CPU, subtracting the gate diagnostic again would be double counting.

**Code and evidence.** `replication_admission` is O(W), reports the lower/upper mixture gain and the chosen worst gain, and explicitly labels the outer complete-pipeline scope and future coverage false.1,875 exact rational mixtures were enumerated.36 additional paid-gate checks verify the bypass tax and the difference from the incorrectly gated fee. Status: derived finite-environment rule; finite numerically checked; reserve implementation verified. It makes no change to the frozen154 learned gate.

## N154-C09 — zero-sum typed residuals inside aliased policy classes

**Reuse.** Keep the154 typed action map φ and the existing multiplicity-corrected class decoder. The new coordinate construction adds precisely the within-class degrees of freedom missing from that decoder. It targets future states with real collisions, which were absent from the present reference panel.

Let m_i=|{a:φ(a)=i}|. Represent each legal typed-action logit as

\[
\ell_a=z_{\phi(a)}-\log m_{\phi(a)}+r_a,
\qquad\sum_{a:\phi(a)=i}r_a=0.
\]

For any finite desired typed logits ℓ, choose

\[
\bar\ell_i=\frac1{m_i}\sum_{a:\phi(a)=i}\ell_a,
\quad z_i=\bar\ell_i+\log m_i,
\quad r_a=\ell_a-\bar\ell_{\phi(a)}.
\]

Substitution gives exact reconstruction and zero-sum residuals. The residual subspace has dimensionΣ_i(m_i−1)=|A|−|I|. Thus, apart from the usual common-logit gauge, the representation covers arbitrary finite typed logits using the minimal number of extra within-class coordinates. When r=0 it recovers the current multiplicity-corrected class logits; when all m_i=1 it adds zero degrees of freedom.

This removes a representational restriction for a typed decoder, not a general learning or game-strength limitation. If exact one-step scores q are available, settingℓ=q makes the raw typed argmax select a q-maximizer. For example q=(1,−1,0) and φ=(0,0,1) give the class-only worst-member floor1, whereas the typed representation can select the action of score1. Finite MCTS references are still proxies with unknown uniform true-score error. A trainable residual head additionally needs meaningful causal action features, a native serialization contract and independent validation. The helper itself does not train a neural network or integrate such a head.

**Code and evidence.** `typed_residual_decompose` and `typed_residual_reconstruct` implement the coordinates in O(|A|) time and memory.210 different bounded coordinate inputs passed round-trip and zero-sum checks, plus the explicit positive-floor witness. The current1,104154 reference roots having zero collisions is retained as a limitation, not altered. Status: derived; finite numerically checked; reserve implementation verified; no positive-floor154 efficacy evidence.

## N154-C10 — paid acquisition of a causal memory-state feature

**Reuse and problem.** The deployed154 gate sees six family indicators, action-head dimension and nominal cap. Therefore two queries with exactly these same inputs necessarily receive the same learned score, even if compatible resident payloads, the last model epoch or the recent demand history differ. This is a deterministic feature limitation; it does not prove that an additional feature will generalize or save CPU. N151-03 already supplies a conditional-risk decomposition, and K134 already proposes pre-purchase observation/debit prediction. The new operator here values a second causal observation specifically through its effect on the binary F/M routing decision, including the observation's own cost.

Condition on cheap pre-search information X. An additional feature Y, acquired before taking the search action, has probabilities p_y and conditional mean memory gains m_y=E[C_F−C_M|X,Y=y]. Letm=Σ_y p_y m_y. Without Y the oracle chooses gain max(m,0); with Y it choosesΣ_y p_y max(m_y,0). The incremental information value is

\[
V_Y=\sum_y p_y(m_y)_+-\left(\sum_y p_y m_y\right)_+
=\frac{\sum_y p_y|m_y|-|m|}{2}\ge0.
\]

The identity follows fromx_+=(x+|x|)/2; nonnegativity follows from the triangle inequality. A useful upper bound is

\[
V_Y\le\tfrac12\sum_y p_y|m_y-m|.
\]

The triangle inequality |m_y|≤|m|+|m_y−m| gives this directly. If all m_y have one sign, V_Y=0 even when their magnitudes vary: better magnitude prediction can have no routing value. Buy Y only if V_Y exceeds the incremental feature, bookkeeping and second-decision CPU cost c. Common costs cancel only when both alternatives really pay them.

For known p and valid bounds|m_y−mhat_y|≤ε_y, the positive-part function's1-Lipschitz property gives

\[
|V_Y-\widehat V_Y|\le2\sum_y p_y\epsilon_y.
\]

Thus Vhat_Y−2Σp_yε_y>c is sufficient under those supplied assumptions. The code does not infer these error bounds or treat fitted residuals as certificates. Uncertain probabilities need additional treatment. All Y features must be available before the routing decision: using the realized target query's gain would leak the answer. A resident-header feature needs a read-only interface with its cost measured; mutating LRU/eligibility during a forced bypass would violate the current frozen contract.

**Code and evidence.** `paid_feature_value` evaluates the finite conditional model in O(|Y|), includes c, exposes the assumed error radius and marks ordinary empirical inputs forecast-only.2,205 exact-rational identity/error cases were checked, including the same-sign zero-value case. The new feature has not been fitted, added to the native protocol or deployed. Status: derived conditional design; finite numerically checked; reserve implementation verified; generalization and positive net CPU benefit unresolved.

## Execution record and handoff

The pure helper suite executed successfully in the local task environment. Its exact source hashes, command, return code, runtime and count summary are in `MUTATION_CLOSE154.json`. Four invalid-input contracts were also checked. The enumeration verifies these finite domains and implementation correspondences; it is not a substitute for the symbolic arguments above.

The next concrete research choice is to freeze one of these operators into a new prospective experiment. C07 requires actual base-loss/hinge/game comparison; C08 requires held-out environment robustness; C09 requires real typed collisions and native decoder parity; C10 requires causal feature acquisition plus paid inference and fresh target data. None earns154 empirical credit merely by being derived, coded or passing finite checks.
