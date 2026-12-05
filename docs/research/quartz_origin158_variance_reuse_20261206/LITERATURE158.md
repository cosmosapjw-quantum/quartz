# Origin158 literature and transfer map

Date: 2026-12-06 Asia/Seoul. This is a targeted primary-source review. Mathematical constructions are attributed to their original sources; Quartz-specific finite derivations and runtime claims have separate status. The historical audit found prior control-variate, successor-replay, predictive-coding and eligibility-trace components, so none of those broad labels alone is claimed as new.

## L158-01 — Accelerating Stochastic Gradient Descent using Predictive Variance Reduction

Rie Johnson; Tong Zhang; NeurIPS2013. [Primary source](https://proceedings.neurips.cc/paper_files/paper/2013/file/ac1dd209cbcc5e5d1c6e28598e8cbbe8-Paper.pdf).

**Checked:** Section2 Eq(7) centers each current component gradient with its snapshot gradient and an exact snapshot mean. The paper accounts for n+2m gradient computations per stage, or n+m when component snapshot gradients are cached.

**Conditions and transfer:** Its stated geometric-convergence theorem assumes convex smooth components, a strongly convex mean and the specified snapshot-selection procedure. These conditions do not automatically hold for Quartz full-network training. Known SVRG mechanism specialized to masked fixed-feature heads: snapshot probabilities reconstruct component gradients; fixed targets cancel from the innovation; the already-paid snapshot mean performs a fused refresh update.

**Historical scope:** Established method; earlier Quartz N153-R06 already has a different residual-corrected HT audit. New158 claim is the concrete specialization and paid runtime composition. Status: literature-supported mechanism; Quartz construction derived; runtime benefit unresolved.

## L158-02 — Not All Samples Are Created Equal: Deep Learning with Importance Sampling

Angelos Katharopoulos; Francois Fleuret; ICML2018, PMLR80. [Primary source](https://proceedings.mlr.press/v80/katharopoulos18a.html).

**Checked:** The method uses a tractable per-sample gradient-norm bound and relates variance reduction to sampling overhead to decide when importance sampling is useful.

**Conditions and transfer:** Its cost and variance model belongs to its own neural-network implementation. A raw probability score or norm bound does not establish measured speedup in a different runtime. Avoid full current-gradient scoring on every head update; charge proposal construction, refresh, selection, gradients, dense updates and setup. Compare fixed updates and matched total CPU separately.

**Historical scope:** Related prior art for cheap scoring and cost-aware switching; not a novel general allocation principle. Status: literature-supported motivation; Quartz cost advantage empirical.

## L158-03 — Variance Reduction in SGD by Distributed Importance Sampling

Guillaume Alain; Alex Lamb; Chinnadhurai Sankar; Aaron Courville; Yoshua Bengio; arXiv1511.06481v7,2016-04-16. [Primary source](https://arxiv.org/abs/1511.06481).

**Checked:** Importance weighting preserves the target gradient while a norm-based proposal minimizes its trace variance under the stated setup. The proposal factors can be stale; stale gradients are a different algorithmic issue.

**Conditions and transfer:** Use the actual normalized draw probability and a freshly computed current gradient, with positive support. Staleness can worsen variance even when unbiasedness survives. Reuse a paid proposal or static curvature-envelope allocation while evaluating selected current innovations. Record actual probabilities, snapshot identity, cache invalidations and current-gradient calls.

**Historical scope:** Stale-proposal/current-gradient distinction is already in the prospective final157 NEXT158 derivation.158 adds snapshot innovation rather than claiming this distinction is new. Status: literature-supported identity; conditional Quartz estimator derived.

## L158-04 — L-SVRG and L-Katyusha with Arbitrary Sampling

Xun Qian; Zheng Qu; Peter Richtarik; Journal of Machine Learning Research22(112). [Primary source](https://www.jmlr.org/papers/v22/20-156.html).

**Checked:** Loopless snapshot refresh and arbitrary sampling are analyzed through expected-smoothness-style assumptions, covering several convex and nonconvex settings under their corresponding hypotheses.

**Conditions and transfer:** The paper's sampling objects, refresh law and smoothness assumptions must be matched individually. Its full convergence result is not inherited by a deterministic envelope refresh with measured wall budgets. Use arbitrary-sampling literature to motivate explicit sampling contracts and separate the conditional unbiasedness proof from a convergence or runtime claim. A loopless randomized refresh is a reserve comparator.

**Historical scope:** No SVRG/expected-smoothness/JacSketch lexical match was found in the bounded historical text screen; this is not global novelty proof. Status: literature-supported; theorem transfer not claimed.

## L158-05 — Static and Dynamic Values of Computation in MCTS

Eren Sezener; Peter Dayan; UAI2020, PMLR124:31-40. [Primary source](https://proceedings.mlr.press/v124/sezener20a.html).

**Checked:** Definition3 values a computation by its expected effect on the eventual root-action value; Proposition2 connects greedy choice to one-step Bayesian simple-regret reduction. The implemented Gaussian leaf model treats adaptive UCT samples as iid despite their nonstationarity.

**Conditions and transfer:** Bayesian model and posterior assumptions are substantive. Infinite-budget or modeled one-step claims do not certify finite-budget Quartz root control. Retain expected root-decision benefit per paid compute as the scientific target. Head-loss improvements and cache savings remain intermediate quantities; use heldout-reference regret and separately matched strength.

**Historical scope:** Reinforces original Quartz objective; not a new VOI identity. Status: literature-supported framework; Quartz performance requires current evidence.

## L158-06 — Generalized Prioritized Sweeping

David Andre; Nir Friedman; Ronald Parr; NeurIPS1997. [Primary source](https://papers.neurips.cc/paper_files/paper/1997/file/7b5b23f4aadf9513306bcd59afb6e4c9-Paper.pdf).

**Checked:** A representation-specific priority estimates how a parameter change alters Bellman residuals, using gradient directional changes and conservative actionwise aggregation rather than recomputing every state after every change.

**Conditions and transfer:** The directional-gradient approximation is not a finite-displacement Lipschitz certificate for a nonlinear model. Representation and update rules determine the validity and cost of the priority. Use rigorous finite-displacement envelopes for gradient innovation and refresh. A first-order stale score alone cannot be labelled an upper bound. Charge the overhead of maintaining priorities.

**Historical scope:** Known selective-update mechanism; concrete curvature-envelope application is separately derived. Status: literature-supported design analogy; Quartz envelope independently derived.

## L158-07 — PARSR: Priority-Adjusted Replay for Successor Representations

Samuel A. Barnett; Ida Momennejad; Author-hosted manuscript; archival venue/year not independently verified in this pass. [Primary source](https://samuelabarnett.com/papers/PARSR.pdf).

**Checked:** Algorithm1 distinguishes successor prediction error from reward/value prediction error. It updates an action-conditioned successor map and uses either representation or value error to prioritize replay. Demonstrations use small tabular revaluation tasks.

**Conditions and transfer:** The source does not establish fixed-head gradient unbiasedness, whole-cost efficiency in Quartz, or biological causation. Publication metadata remains incomplete. Keep demand-model prediction error and teacher/optimization residuals separately typed. Any learned demand prior entering example sampling must retain full support and actual inverse-probability correction.

**Historical scope:** Successor replay already appears in Origin156; separating two error objects is the useful mechanism, not the broad SR label. Status: source-supported mechanism; Quartz adaptation reserve.

## L158-08 — Neural learning rules for generating flexible predictions and computing the successor representation

Ching Fang; Dmitriy Aronov; L. F. Abbott; Emily L. Mackevicius; eLife12:e80680,2023-03-16. [Primary source](https://elifesciences.org/articles/80680).

**Checked:** A recurrent network with transition-matrix synapses computes the successor representation at steady state. Gain controls predictive horizon. Local plasticity rules recover transition structure in an asymptotic limit; the source explicitly notes slow learning in that limit.

**Conditions and transfer:** The model supplies a proposed neural implementation, not a universal fast-learning theorem. Non-one-hot feature settings need not possess a unique ground-truth transition matrix. Separate learned transition state, prediction horizon, and exact computational payload identity. A reserve occupancy-cache refresh bound follows from a resolvent perturbation identity under a fixed row-stochastic kernel.

**Historical scope:** Concrete perturbation budgeting is a proposed new application; SR and eligibility mechanisms themselves were already represented historically. Status: literature-supported model; resolvent adaptation derived reserve.

## L158-09 — Trial-by-trial learning of successor representations in human behavior

Ari E. Kahn; Dani S. Bassett; Nathaniel D. Daw; PLOS Computational Biology21(11):e1013696,2025-11-17. [Primary source](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1013696).

**Checked:** Human graph-sequence reaction times are better explained by a hybrid of SR-TD(lambda) learning and recency prediction than by either alone; fitted trace parameters support a substantial eligibility-trace contribution without excluding bootstrapping.

**Conditions and transfer:** Behavioral model fit is evidence about that task and model set, not a proof of algorithmic efficiency. Asymptotically similar representations can have different transient learning dynamics. Keep recency and multi-step demand predictors separately measurable, with separate update costs. Do not infer transient equivalence from a shared fixed point or rename an existing EMA as a novel neural controller.

**Historical scope:** Eligibility traces and EMA were already proposed in153–156. Any158 adoption needs an operationally distinct construction and current evidence. Status: literature-supported behavioral finding; Quartz use conjectural.

## Derived reserve: occupancy-resolvent refresh budgeting

Let T,T' be row-stochastic kernels on the same finite state space, 0<=gamma<1, and d a fixed probability row vector. Define M=(I-gamma*T)^(-1), M' similarly, and normalized discounted need n_gamma=(1-gamma)*d*M. The resolvent identity gives M'-M=gamma*M'*(T'-T)*M. Nonnegativity and the stochastic row sums give ||M||_infty=||M'||_infty=1/(1-gamma), hence ||n'_gamma-n_gamma||_1 <= gamma*||T'-T||_infty/(1-gamma). This is an independently derived finite-kernel perturbation bound, not a claim from the neural paper. Kernel renormalization and any changed initial distribution need their own terms. A support-floor proposal rho*u+(1-rho)*n_gamma retains positive sampling support, but unbiased objective preservation still requires weighting by the actual proposal. This reserve is unimplemented and receives zero empirical credit.

## Retrieval and failure status

Exa's completed agent run performed three searches (reported USD0.025), with additional direct primary fetches. SciSpace returned eight optimization records. Parallel supplied cognitive-source discovery and focused primary extracts under session67fc34f0c859089ca32b3714008db9f3. A Wolfram symbolic request timed out with MCP-32603; no result from that request is treated as verified. The independent R03/R04 review records analytic derivations and exact source hashes. A browser challenge for the eLife page was handled by a readable primary extraction, not by assuming inaccessible content.

The strongest immediately implementable bridge is snapshot centering with actual-proposal correction and complete paid refresh. These sources do not establish that it wins against uniform training on Quartz's small finite populations, nor that lower teacher loss improves playing strength.
