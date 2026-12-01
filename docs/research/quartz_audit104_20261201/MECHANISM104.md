# Origin104 independent mechanism audit

Scope: read-only audit of the Origin103 controller and frozen historical evidence, plus authorized scratch computations. No engine change, new game, model deployment, or fresh strength credit. Reviewer is a separately spawned native agent, with raw files and code inspected independently. This is one review pass.

## Verdict

The evidence supports **low marginal value of the tested first-return channel under the present two-action, parent-stop model**. It does not establish convergence of Quartz's broader metacognitive controller class. The most plausible next discriminator is observation/action-space expansion under a frozen comparator, preceded by estimation and acquisition-baseline repairs. Observation bottleneck is a supported research hypothesis, not an established causal diagnosis.

The convergence case is strongest within the exact existing lane: the actual 3-fold continuation-aligned data show essentially no DIFF predictive improvement, worse FULL predictive MSE, negative paid net effects, and the three-action rule scarcely buys. The bottleneck case is strongest structurally: eligible states are parent k=0 stops; the comparison is restricted to the parent action and one maximum-prior rival; observations are only first backups; and the model is a 12-feature linear mean with one global 3x3 covariance. Neither unqueried replies, later stops, alternative rivals, nonlinear state dependence, nor multi-query complementarity are covered.

## Files inspected

Directory `/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130/docs/research/quartz_origin103_anchor_20261201`:

- `THEORY103.md`, `EVSI_BOUND103.md`, `NEXT103.md`, `MODEL_DIAGNOSTIC103.json`, `FIT103.json`.
- `anchor103.py`, `threeway103.py`, `native103.py`, `paths103.py`, `MODEL103.json`, `CAL_LOCK103.json`.
- All three raw `CAL103_{41,101,211}.jsonl.gz` files referenced by the lock, including initial callback state, pair receipts, and terminal parent-continuation outcomes.

Inputs were SHA256-checked against the lock and unchanged before/after the audit. Reconstructed M/P/S agrees with frozen MODEL103 at maximum absolute error `1.096345236817342e-15`. Python 3.12.3 / NumPy 2.4.2, one BLAS thread; actual remote command exited 0. Input hashes and full values are in `MECHANISM104.json`.

## New finite findings

### 1. Covariance regularization materially determines the DIFF information estimate

The fitted contrast residual second moment numerator consists of:

| Component | Value |
|---|---:|
| Weighted residual sum of squares | 0.0002512355386767991 |
| Ridge mean contribution | 0.0000017248693074336376 |
| Covariance prior contribution | 0.01 |
| Fraction due to covariance prior | 0.975328061562859 |

Thus **97.5328% of the fitted O-minus variance denominator comes from its prior**, compared with only 0.4147% for O-plus. This is not an implementation bug: it reproduces the registered estimator. It is a material modeling assumption, so the reported tiny model MI or resolved-variance fraction cannot be read as a measurement of the channel's intrinsic information content.

The raw family-weighted O-minus variance is `2.0490171703748295e-6`; raw D variance is `0.6067441874698626`. Small raw observation amplitude is not itself low information: an invertible rescaling leaves exact conditional inference unchanged. Fixed, untransformed additive covariance priors break that scale invariance. Any next covariance ablation should standardize on training families or transform its prior by congruence; no parameters may be selected on the final test families.

### 2. Removing that prior floor does not rescue observed performance

We independently repeated the **same three canonical-family folds** with observation covariance prior scale 1, .1, .01, and 0, keeping the feature mean model, target, costs, and fold split fixed. This is post-hoc historical sensitivity, not a new prospective experiment and not an estimator-selection validation.

| Prior scale | DIFF posterior MSE | FULL posterior MSE | DIFF threeway net | FULL threeway net |
|---:|---:|---:|---:|---:|
| 1 | .50729044 | .51232657 | -.000449735 | -.000489418 |
| .1 | .50726862 | .51246916 | -.000449735 | -.000489418 |
| .01 | .50743504 | .51317114 | -.000449735 | -.000489418 |
| 0 | .50783597 | .51401570 | -.000449735 | -.000489418 |

Prior-only MSE is `.50729527`; prior-only net is `-.000449735`. DIFF threeway buys zero at every scale. FULL threeway weighted buy frequency is `.00264550` at every scale. Consequently the simple explanation “the .01 floor alone prevents the needed improvement” is not supported. A richer estimator remains untested, but reducing regularization is not currently a justified deployment recommendation.

### 3. Available headroom is small for an unconditional paid b/r comparison on these historical contexts

Using actual parent-continuation outcomes, the family-weighted retrospective oracle improvement relative to always b is

`mean(max(D,0)) = .02113851095993953`.

If that oracle pays the declared `.02` charge on every context, its net improvement is only `.0011385109599395295`. This finite value describes an unconditional, perfectly informed b/r readout on the selected historical states. It is **not** an upper bound on selectively paid acquisition, other action sets, policy-distribution shift, or future populations. In particular, zero-cost knowledge of which contexts to query would be additional oracle information. The declared `.02` charge is not an actual-cost lower bound in terminal/cache cases.

One feature column (zero-based index 9) is identically zero in all 260 records; no learned effect along that coordinate is identifiable from this sample. Its formal inclusion in a 12-dimensional feature vector should not be confused with supported coverage.

## Derived claims and exact counterexamples

### A. Restricted saturation does not imply global saturation

For information sigma-fields F subset G and a fixed feasible action set A, let

`V(F) = E[max_a E[U_a | F]]`.

Conditional Jensen gives `E[max_a E[U_a|G] | F] >= max_a E[U_a|F]`, hence `V(G)>=V(F)`. Expanding the feasible action set also weakly increases the unpriced optimum. With computation costs, enlarging the class of admissible metapolicies still weakly increases optimal value because the old policy remains feasible. None of these inequalities guarantees the added option has *strictly* positive net value.

Exact finite counterexample: let D be equally likely +1 or -1, with the incumbent utility zero. A constant first-return observation has EVSI zero; an observation revealing D has EVSI 1/2. At cost .1 it has positive net value .4. The distinction is epistemic uncertainty about costly computations; no claim that a perfect-information board has hidden physical state is needed.

### B. A one-step stop certificate does not cover complementary computations

Let U,V be independent fair bits and D = +1 when U differs from V, otherwise -1. Observing U or V alone has EVSI zero. Observing both has EVSI 1/2. At cost .1 per observation, buying the pair yields net 3/10 while a greedy one-query rule always stops. `mechanism104.py --examples-only` enumerates all four states with exact Fraction arithmetic and verifies these values.

This supports a **bounded joint-query ablation** as a useful discriminator; it does not prove such synergy exists in Quartz. Hay et al. already analyze the danger of premature myopic stopping. Our finite example is explanatory, not a new scientific no-go or novelty claim.

### C. A robust version of the existing moment rejection bound

Let X=E[D|O,h], true conditional mean m=E[D|h], and resolved variance v=Var(X|h). The existing bound is valid:

`EVSI <= (sqrt(m*m+v)-abs(m))/2`.

If certified uncertainty gives `abs(m-m_hat)<=epsilon`, `v<=v_upper`, and conditional expected query cost is at least `k_lower`, define `d_lower=max(abs(m_hat)-epsilon,0)`. Since the bound increases with v and decreases with abs(m), a sufficient robust rejection condition is

`(sqrt(d_lower*d_lower+v_upper)-d_lower)/2 <= k_lower`.

This follows by monotonicity and retains the current tie-to-free convention. Origin103 does not provide these true-environment certificates. Its fitted covariance bound is therefore a working-model screen. A cost *upper* bound cannot substitute for the required cost *lower* bound when proving rejection.

### D. Information gain is not decision value

A signal may distinguish two strictly positive values of D perfectly and still have EVSI zero because r is already the free optimum. Conversely a small-scale invertible signal can reveal D fully. Research gates should target free-versus-paid expected utility and decision regret, with information-theoretic quantities as diagnostics. This preserves the information-theoretic/statistical-physics framework while aligning it to the original GM decision purpose.

## Findings rubric

| Severity | Finding | Status/confidence | Impact | Next module |
|---|---|---|---|---|
| Watch | Current MI/EVSI estimates depend strongly on DIFF covariance prior | Numerically checked, high | Prevents interpreting low fitted information as intrinsic no-go | context-survey / research estimation design |
| Watch | Parent/rival and first-return restriction leaves larger controller class untested | Code verified, high | Broader convergence not identified | product-planning / theory-to-code contract |
| Watch | One-step acquisition can miss complementary queries | Derived exact counterexample; application unresolved | Reply/combined probe requires explicit ablation | research design |
| Watch | Mean/variance/cost certificates needed for environment-level rejection are absent | Source verified, high | Do not promote fitted bound to theorem about all observations | computation-audit |
| Info | Covariance prior reduction alone did not improve threeway net | Numerically checked historical sensitivity | Avoid unmotivated threshold/regularization tuning | none for deployment |
| Info | Local b/r fixed-charge headroom is small on these 260 states | Numerically checked, high within sample | Better use of next compute is a discriminating structural test | research planning |

## Re-formulated next experiment

1. Keep PAID_PRIOR incumbent and the same frozen evaluators/opponents. Keep original P2 and game-specific physical-budget accounting.
2. Freeze a diagnostic fork before new outcomes: old first-return channel; opponent-reply channel; their combined channel. Use free b, free r, fixed acquisition, gated acquisition comparators. A fixed-acquisition calibration arm preserves information about states the deployed gate would skip.
3. Factor the problem: observation quality, rival coverage, estimator, and query cost. First compare channel additions at the same b/r set, then alter rival selection separately. Changing all at once would not diagnose the bottleneck.
4. Choose/train covariance scale on development families only. Compare one simple nonlinear or interaction estimator to the registered linear model by held-out **decision regret and cost-adjusted utility**, not only MSE. More complex estimators need enough independent families and a frozen selection rule.
5. Report actual query calls, control overhead, utility and win rate separately. Exact SEQ savings remain a valid efficiency result; they do not establish stronger game decisions. Include equal-cap and actual-evaluation-matched comparisons.
6. Decision rule: channel expansion with robust held-out gain supports an observation bottleneck; changing estimator with old observations supports estimation bottleneck; alternate rivals with same channel supports action-coverage bottleneck; no practically relevant gain across a declared finite intervention set supports **local operational convergence**, with that set named. If precision remains insufficient, classify as unresolved and expand independent families rather than claim convergence.

No fresh outcomes are available for these proposed interventions in this audit. No current promotion or broad no-go follows.

## Literature actually checked

Hay, Russell, Tolpin and Shimony (2012), *Selecting Computations: Theory and Applications*, UAI 2012, pp.344-353. Exa retrieved full section excerpts; the primary AUAI PDF was opened. Section 2, Definition 6 / Theorem 7 discusses the relation between myopic and optimal computation policies; Section 4 defines blinkered policies under explicit action independence. The independence hypothesis is not assumed for Quartz's coupled game tree.

- https://www.auai.org/uai2012/papers/123.pdf
- https://proceedings.mlr.press/r10/hay12a.html
- https://arxiv.org/abs/1207.5879

Web reference IDs usable after root retrieval: `turn724859849view1` (primary PDF), `turn782633941view1` (proceedings abstract). These references support the general metareasoning context; project-specific findings above come from actual code/data and direct calculations.

## Regeneration and completion

Remote full check: `OPENBLAS_NUM_THREADS=1 python3 mechanism104.py --docs /home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130/docs/research/quartz_origin103_anchor_20261201`.

Local exact examples: `python3 mechanism104.py --examples-only`.

Actual execution used the same source via stdin, without writing to the remote repo. Output JSON includes input hashes, Python/NumPy versions, all four scale variants, and finite exact examples. Full calculation completed with exit 0; no claim of causal intervention efficacy, population convergence, independent new strength, or full repository health is made.
