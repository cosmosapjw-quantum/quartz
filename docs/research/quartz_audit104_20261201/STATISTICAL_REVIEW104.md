# Origin104 independent statistical audit

Scope: read-only R6 adversarial review and R1 research-plan reformulation. No new arena, evaluator invocation, fit, production-code change, or strength-weight update. Existing Origin103 data receive zero new strength credit.

## Evidence and execution

`statistical_audit104.py` was executed on the authorized cosmosapjw device using Python standard library, process 3893120, and completed with all embedded assertions satisfied. It reads the original three NN gzip files, verifies their hashes against NN_LOCK103.json, checks 936 total games and 28,367 physical calls, and independently reconstructs 720 primary candidate games. The primary estimand has 20 opening-family clusters, three frozen checkpoints and both roles inside each cluster. The primary candidate count is 120 per arm; baseline selfmirror and four structural families are not silently added to that denominator.

- Raw seed41 SHA256: `6f1ba38c7bd5e4b9ba6b817a416b5ce37da78a8cc72b612b0ddef0ce6f5f9fb6`.
- Raw seed101 SHA256: `ea7743b346c85ce9e546c29cf091b61a38187b5d6076cdf83d1a4cf3aad94e77`.
- Raw seed211 SHA256: `e57fb113af8aa007a2a6cbfb590091852fa87814d20a49b92d3a8ad77658877f`.
- NN_LOCK103 SHA256: `27559d34f77f42defc8ac810e9ccfa369704cfe94b0ab3e2cc7d01f4c1b60d5b`.

Original data paths are `/home/cosmosapjw/quantum/research/quartz_origin103_anchor_run_20261201/NN103_{41,101,211}.jsonl.gz`. Source documents are under `/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130/docs/research/quartz_origin103_anchor_20261201`. Relevant raw fields are `job.primary`, `job.family`, `job.stratum`, `seed`, `color`, `winner`, `history`, and `rows[].arm/calls`. Signed payoff is `winner*color`, and utility is signed payoff minus 0.01 times own physical calls.

## Finding 1 — Watch / high confidence: the apparent decreasing improvement rate is not an identified longitudinal estimand

Origin100 and Origin101 use PAID_PRIOR minus COMPACT_GEOM, with one additional win among 72 and 96 candidate games respectively. Origin103 uses a different mutation and contrast, ANCH_PRIOR minus PAID_PRIOR, with one additional win among 120 games. The apparent sequence +1.3889, +1.0417, +0.8333 percentage points can be produced by the changing denominators of the same count of one divergent win. It is not itself evidence for a convergence curve.

The three frozen evaluator model hashes and price 0.01 are unchanged across cycles100–103. However, the family sample changes from12 to16 to20 to20; Origin101 uses8 early+8mid primary families, while102/103 use12 early+8mid. Arms change and Origin102's continuation target differs from103's parent-aligned target. Those differences preclude interpreting arbitrary best-arm means as a common learning curve. The original100/101 comparison remains evidence about that particular paid-prior mutation on its two benchmark samples; the limitation is the rate/convergence claim.

Impact: a fitted saturating curve over these cycle summaries would confound algorithm, target, benchmark mixture, and sample size. Minimum correction: define a common decision-quality and actual-cost estimand on a frozen representative evaluation population, and record each candidate's change against the same incumbent. Preserve fresh family-disjoint validation for any promotion. Next module: R1 experiment specification / task creation.

## Finding 2 — Watch / high confidence: the latest positive NN effect is one-family support, not established population benefit

Independent raw reconstruction gives ANCH_PRIOR minus PAID_PRIOR:

- Mean signed utility +0.0166666667, mean score +0.0083333333, no own-call change.
- Exactly one changed-payoff game: family `[0,1,14,17]`, checkpoint101, color+1, loss→win.
-119/120 primary paired histories are identical. One of20 family effects is+1/3, the other19 are0.
- Removing the influential family makes the mean exactly0. All20 leave-one-family-out means range from0 to0.01754385965.
- A paired sign-flip sensitivity calculation has one nonzero family, one-sided p=0.5 and two-sided p=1, under the corresponding sign-exchangeability null. This is not a randomized-population guarantee for a fixed benchmark.

The existing positive Bayesian-bootstrap interval is mathematically compatible with these facts. Dirichlet weights are strictly positive, so an empirical support containing one positive and19zero effects gives a positive weighted mean almost surely. That inference excludes unseen negative-effect families by construction. For the ordinary cluster bootstrap, the sole positive family is absent with probability `(19/20)^20=0.3584859224`. Its exact empirical-support percentile interval is `[0,0.05]` in signed utility, because the resampled mean is K/60 with K~Binomial(20,0.05). Neither bootstrap establishes negligible risk outside observed support.

Impact: current evidence does not distinguish a reproducible small population gain from a sparse benchmark-specific success. Minimum correction: retain PAID_PRIOR as incumbent; predeclare family-clustered independent validation and report influential-family sensitivity alongside the empirical-support interval. Do not promote or lower the evidential gate merely because the BB interval is positive. Next module: R1 validation design.

## Finding 3 — Watch / high confidence: paid first-return acquisition is locally dominated in the observed sample

| Contrast | Mean signed payoff change | Mean own-call change | Mean utility change | Negative utility families |
|---|---:|---:|---:|---:|
| KG_FULL−ANCH_PRIOR |0|+0.0166666667|−0.0001666667|1/20|
| FIXED_FULL−ANCH_PRIOR |0|+1.1416666667|−0.0114166667|12/20|
| FIXED_DIFF−ANCH_PRIOR |0|+1.1166666667|−0.0111666667|12/20|
| FIXED_FULL−FIXED_DIFF |0|+0.025|−0.00025|1/20|

KG_FULL and ANCH_PRIOR have identical histories in120/120 primary paired games. The KG purchase adds two physical calls to the same winning move already selected without purchase. FIXED_DIFF and ANCH_PRIOR also have identical histories in120/120 pairs. FIXED_FULL differs in one extra history but changes no final payoff. The FIXED_FULL utility penalty remains negative under every single-family deletion: range `[−0.01201754386,−0.01052631579]`. The fixed-purchase cost-loss evidence is distributed across12 families, while the alleged benefit of information is not present in any final payoff difference from free prior selection.

This is evidence to stop spending prospective game budget on unchanged first-return purchase/threshold variations. It is not a theorem that deeper observations, another evaluator, another task distribution, or different information actions have no value. Next module: R1 finite discriminating experiment for a qualitatively different observation, with best-free-action comparison.

## Finding 4 — Watch / high confidence about this sample: primary benchmark has limited nontrivial decision exposure

For PAID_PRIOR,59/120 primary games have zero own evaluator calls. Eight of20 primary families have zero calls in every checkpoint/role. Early games are66W/6L, with14/72 zero-call games and67 own calls total. Mid games are26W/22L, with45/48 zero-call games and6 own calls total. The seven zero-call mid families remain valid benchmark observations, but offer little exposure for testing paid metacognitive information acquisition.

Minimum correction: keep the declared representative population and its unconditioned score, while predeclaring a separate diagnostic stratum enriched for unresolved tactical choices. Do not retrospectively remove easy/proof cases or count an enriched-stratum gain as population gain. Record exposure rate, policy divergence, conditional gain when differing, and unconditional gain separately. Next module: R1 sampling/diagnostic plan.

## External-engine distinction

REPORT102/103 and the corresponding RAPFIAUDIT/MULTIAUDIT records concern an exact completion certificate. Origin102's IFULL100/SEQ100 and Origin103's IFULL50/SEQ50 do not have the same retention parameter or opening sample. The aggregate physical saving410→236 is therefore not a paired estimate of a declining return to the same intervention. Rapfi itself goes44→53 saved calls, whereas several other lanes decrease.

Origin103's144/144 external paired histories are preserved, which supports the implementation's cost-saving role on those paths. It supplies no additional playing-strength samples. Rapfi D100 is16W/16L while H50/IFULL50/SEQ50 is14W/18L, so saving calls within the H50 family does not establish H50 as the best parent. Seven chess games are censored; they must not become draws or be dropped. CPU/wall differences are mixed under active shared-host workload. Preserve exact completion as a reusable operator and evaluate parent choice, strength, physical calls and actual time separately.

## Adjudication and next plan

The strongest justified judgment is **local saturation of the present paid first-return recipe, together with unresolved observation and evaluation bottlenecks**. Global Quartz convergence is not established. A new plan should first make the decreasing-rate claim measurable, then test a qualitative information change against free b/free r, using canonical-family-disjoint development and independent validation. An honest null result for the new observation would support a wider local saturation claim only within its defined observation/action/budget class. The original GM separate controller, same evaluator comparisons, and original P2 budget-normalized noninferiority/30% call-reduction goal remain unchanged.

No raw engine job, original data, Git state, or MathHarness weight was changed by this reviewer. This audit is one independent pass; no further review recursion is requested.
