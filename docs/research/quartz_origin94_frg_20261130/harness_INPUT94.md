# Origin94 R2/R4: accumulated MathHarness inputs and FRG consumers

Source read: completed Origin93 `b88f087ec5c432013ddb5bfbf316dea31a96ed14`.
Attachment source pin: Origin93 C04 `c49e7538703ac1f163bdd1079a38a5ec975772ef`.
This is read-only analysis and a bounded implementation design. No fitting, model modification, game or Git mutation was performed. All reported dataset counts were recomputed from hash-locked actual shards, not copied from the previous summary.

## Reusable inputs

| Dataset | Changed-state pairs | Families | Stage 1 / 2 | Relation |
|---|---:|---:|---:|---|
| Origin92 forced-stage prior | 452 | 127 | 216 / 236 | Unique counterfactual labels |
| Origin93 actual HIST | 34 | 27 | 14 / 20 | Unique occupied stops |
| Origin93 actual TRAIN | 1 | 1 | 1 / 0 | Actual natural development |
| Origin93 actual TEST | 0 | 0 | 0 / 0 | 72 episodes, no eligible pair |

The 452 prior rows contain no duplicate key (seed, color, history, stage, current, previous). Prior versus actual has zero exact-row overlap and zero family overlap. Total known usable paired targets: 487. These counts do not equate their acquisition occupancy distributions.

Origin93 ARENA has 288 episodes / 48 families. Re-reading actual SX1/SX2/S04 stopped roots identifies **29 unique changed-stop states**: SX1 25 occurrences, SX2 5, S04 5, deduplicated jointly. This is a useful immediate development extension: acquire at most 58 GEOM terminal continuations, then reuse any exact matching continuation found in prior caches. Preserve source policy and state-stage identity. These old arena families become development evidence for Origin94; they are excluded from fresh Origin94 CAL/ARENA.

A fresh natural development panel of 16–24 families should record all eligible and ineligible stops and actual costs. Its role includes estimating natural incidence. It can legitimately yield zero changed pairs, as Origin93 TEST did. Enriched/forced-stage frequency must not be substituted for this incidence.

## Specific changes justified by source

1. **Compile genotype before assigning empirical credit.** Current `fit93.py` groups candidates by raw gene presence. RX2 has FISH then CORE, so its effective feature map is CORE; its implicit default likelihood is GAUSS although the raw list has no GAUSS. RX1 contains LABEL_G and LABEL_T but compiles FULL_G. Attribute observational utility by effective phenotype, keep raw genes for lineage.
2. **Use the joint net covariance for risk.** Current categorical RISK subtracts `sqrt(q.var)`, whose source is payoff posterior mean variance only. FRG target is $Z=D-\lambda F$, so uncertainty is

   $$
   \operatorname{Var}(Z\mid I)=\Sigma_{DD}+\lambda^2\Sigma_{FF}-2\lambda\Sigma_{DF}.
   $$

   Existing `policy83.predict` already returns a covariance for the posterior mean of the jointly regressed payoff/cost pair in physical units. It can implement a net LCB immediately. The covariance describes fitted posterior uncertainty; it is not a uniform calibration guarantee.
3. **Preserve continuous proposal credit.** Origin93 updated continuous credit, but every rounded multiplicity remained unchanged. Keep normalized continuous proposal probabilities, or a predeclared high-resolution integer bank that approximates them. A small empirical update need not change the most likely token; the requirement is that the actual sampling law consumes the update.

These are local constructive repairs, not grounds to invalidate prior game data.

## Actual whole-game credit input

For each of the 48 old ARENA families and effective phenotype $t$, compute

$$
d_{f,t}=\overline{(Y-.01 C)}_{f,t}-\overline{(Y-.01 C)}_{f,\neg t}.
$$

Colors and three checkpoints stay within family blocks; models in the two groups have their actual compiled semantics. All per-token means, sample variances, and members are in INPUT94.json. Selected results:

| Effective phenotype | Mean association | Across-family variance |
|---|---:|---:|
| kind=RISK | +0.0071527778 | 0.0024557870 |
| kind=GAUSS | −0.0028611111 | 0.0003929259 |
| features=JOINT | +0.0013624339 | 0.0000890988 |
| features=CORE | −0.0005960648 | 0.0000170541 |
| features=FISH | −0.0015895062 | 0.0001212734 |
| label=GEOM | +0.0017881944 | 0.0001534867 |

These are finite-panel, confounded proposal credits. They do not identify causal gene effects. An updated proposal prior may use them with shrinkage; neither they nor old holdout performance selects the final Origin94 policy. Feed once, with ARENA lock identity in an assimilation ledger. The existing 91→92→93 prior chain already includes earlier pooled credits; do not count their summarized family mass again.

## Bounded working-model proposal

Use frozen SX2 acquisition, intervene only at eligible final stage-1/2 readout, and retain actual current/previous IDs, enabledness and decoder. Keep controls GEOM, KX5, SX2, NORETAIN, old R05. At most eight base candidates and three mutation children are enough.

- Joint Gaussian posterior mean baseline and net-LCB variant. Reuse the matrix-normal/inverse-Wishart fit, $v=(1,-.01)$, score $v^T\mu-\kappa\sqrt{v^T\Sigma v}$. Test the diagonal-covariance ablation to expose the role of $-2\lambda\Sigma_{DF}$.
- Common-witness finite contextual retention: choose a small predeclared cell map (at most 8 cells). Form each law vertex using one shared draw of family weights applied to all cells and both D/F coordinates, never independently choose the worst law for each cell. Optimize a deterministic 8-bit policy by exhaustive enumeration (256 policies), or solve the randomized LP separately with explicit policy class. Bayesian-bootstrap vertices define a fitted working law region, not a frequentist confidence set. Include the all-current policy to guarantee nonnegative optimum within the supplied finite model. Unknown cells use current.
- Contrast-projection diagnostics: when supplying one joint Gaussian law for terminal contrast and the online observation vector, compute the Moore–Penrose projection loss. Exact duplicate columns retain singular support. Do not relabel payoff/cost posterior covariance as a prospective observation covariance. A known current representation can be compressed; a prospective acquisition policy needs paired future observations and their own cost law.
- Feature ablations can compare one Fisher/information map and one specified FEP/IIT-inspired proxy at a time. Give each its actual scalar feature formula and matched control. No abstract paradigm label is a performance guarantee.

Both changed readout and changed acquisition can alter future game occupancy. The common-witness optimization certifies only its fixed supplied population/model. Evaluate every frozen candidate by complete fresh same-checkpoint games and report actual score and physical NN calls separately. Preserve original P2/A1 independently of priced utility.

## MathHarness mutation contract

Keep `ga_ops89.py` unchanged and reuse `_lexicase/_cross/_mutate`. The genotype compiler must map new token classes to executable fields, read the attached QUARTZ_THEORY_CONTRACTS.json and source identity, and emit a hash-locked consumed-input manifest. Proposals from the three weakest current development parents are legitimate candidates for rescue. Require a new compiled phenotype and at least one effective inherited feature from the weak parent, not merely a raw shadowed token. Record parent IDs, actual random seed, mutation attempts, compiled phenotype, posterior credit and downstream results, including failed candidates.

Assign likelihood and shrinkage mass per family/source once. Leave history/forced-source labels distinguishable from current actual stops. Family-blocked validation removes all rows from a validation family, including historical or enriched copies. Checkpoint/seed-specific fits or indicators preserve evaluator identity. GEOM and FULL_G continuation targets remain separate, as do small-NN and Rapfi lanes.

## R2/R4 acceptance and implementation boundary

Observed data identities and source consumers are recorded in INPUT94.json. R2 reuse and R4 constructive design are ready for parent integration. Parent owns hypothesis selection, R5–R10, implementation authorization, stage publication and final selection. Once C5 begins, first implement a meaningful red/green example for net variance and genotype credit (RX2 shadowed FISH/default GAUSS); then implement the bounded common-witness model and its exact fixture. Unknown error bounds remain null.

Skill context used: PhysMath Research Loop 1.3.0 SKILL.md, THEORY_LOOP.md R2/R4, SUBAGENT_MODE.md, POLICY_INTEGRATION.md. One bounded production analysis; no recursive review.
