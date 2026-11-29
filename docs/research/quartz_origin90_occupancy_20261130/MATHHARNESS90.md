# Origin90 R2/R4: MathHarness source, cumulative credit, and historical drift

## Scope and actual execution
Read-only survey of Quartz at Origin89 parent commit 3b038d62b2785a3a203a9dbda1fabd716693e46b. No remote repository file, branch, policy, or binary was modified by this task. Local drafts are for parent integration.

Skill context used: physmath-research-loop 1.3.0, references/THEORY_LOOP.md R2/R4 and POLICY_INTEGRATION.md; openai-library SKILL.md and materialization.md. Reused source identities and meaningful tests; no recursive review.

## MathHarness original archive
Materialized the exact user-supplied MathHarness General 3.1.0 ZIP. Bytes 308596; SHA256 937ddfd13e860162e6bf454d0b3178c64d34a59de5c0d1df98dc513020f678ee. Exact identifiers and local path in harness90_evidence.json.

Original mathharness_general/search/ga.py hash:
623b439d50d2a44e6b44c2c7616469d5ed62d7ff699896afe9b9b42b04d2b061.

Extracting the three unmodified function bodies _lexicase, _mutate, _cross with the same minimal imports produces:
671884ede64dfe3bc883deaba9186692e0211e84ac0f781085febad3fa0a26c1.
This is BYTE_IDENTITY with ga_ops89.py. Original history83.py already records these same ZIP and GA hashes; the newly materialized source confirms that historical attribution.

Actually executed in the extracted archive, with no installation or external prover setup:
- python3 -m mathharness_general selftest — exit 0, PASS, 33 checks.
- python3 -m mathharness_general selftest3 — exit 0, PASS, 16 checks.
- python3 -m mathharness_general protected-verify — exit 0, PASS, 53 protected files, zero modified or unpinned files.
- Original-import vs extracted-function behavior on 10000 seeds, each _lexicase/_cross/_mutate — 30000 calls exactly equal, exit 0.

These checks validate archive and operator semantics. They do not certify scientific claims about Quartz or test its engine.

Source mapping:
- search/ga.py: lexicase retains case specialists; mutation inserts/deletes/replaces/swaps and deduplicates; crossover joins prefixes/suffixes.
- search/primitives.py ProposalBandit: independent Beta(1,1) proposal-mechanism state, Thompson pick, success/failure count update.
- selfimprove/policy.py: tactic priors use Beta posterior mean with context backoff; backend allocation samples Beta minus log-latency penalty.
- Quartz history89.py: uses original GA functions but supplies a problem-specific gene bank from family-balanced signed utility contrasts. This is a Quartz adaptation, not the original unmodified MathHarness Beta update and not a pretrained NN weight update.

## Actual cumulative data update
Remote inline Python executed with:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/wssg_p2_full_20261120/venv/bin/python

It called existing locked readers data80 through data89, applied history82/reused history83 reduced/utility/weighted_mean, and recomputed all gene credits using PLAN89's 100 native parents. Actual counts:
1282 roots, 330 opening families, 108066 native program labels, 100 native parents. Added Origin89: TRAIN50 + CAL19 + TEST60 =129 roots, 15093 native program labels. Historical TEST becomes development for the new cycle; new Origin90 TEST/ARENA must remain fresh.

For each gene g and root r, c_rg is mean utility of tested parents containing g minus mean utility of tested parents omitting g. Aggregate within opening family first, then equally across families:
mu_g = mean_f mean_{r in f} c_rg.
Use existing zero-mean shrinkage mu*_g = n_g mu_g/(n_g+8).
Multiplicity m_g = clamp_1^32(round(8 exp(clamp_-2^2(mu*_g/0.05)))).

These are proposal priorities. They are not causal gene effects or IID Bernoulli posterior trials; parents interact and historical panels differ. Preserve their existing limited role in generating candidates; fit actual controller parameters on appropriate development data.

Actual new multiplicities:
RETAIN28, FISH17, SUSC11, PRIOR10, VOTE10, GAP9,
DUAL8, JSD8, NOVEL8, RESID8,
FOCUS7, FRONT7, LATE7, PREC7,
CLIP6, GEOM6, SHRINK6.
Changed from GA89: RETAIN26->28, FOCUS8->7, PREC8->7. All continuous means/shrunk values in harness90_evidence.json.

Input locks:
GA89.json 07e02c31446c954880bc9bbccf784ec4082dbe71666c3db7dcd2d6dfacbcd475
PLAN89.json 046c53106430cc4d819e9148b5b50be3762c4ffc9fbc957985e4be323b2a8807
TRAIN_LOCK.json 53053f6dccbf116eca49b03d6b488296c94425ac4b216765ea6786f16f670abc
CAL_LOCK.json f074580e3efcaa84e1f8fcd013b9a2726b3671631c189632a204805066e9a0f7
TEST_LOCK.json e6d053048e319915fc2e6f5ef8bd0e508ec223ae83fa770ef47fd4d332e82d1a
MODEL89.json a11b4a33a7c6f859b8ada32912cd147eaed09d97bb7b42086e387bf572ac2f0e

## Constructive mutation recommendation
1. Preserve all historical typed parents, including failures, as the lexicase parent bank. Generate a small number of unique children from weak parents plus successful specialists; preserve at least one nontrivial parent motif. Use the new multiplicity bank above.
2. RETAIN is a component to preserve from weak M89_5 (RESID,DUAL,RETAIN), while the whole M89_5 policy was weak in Origin89 arena. This is exactly where component recombination is useful; positive pooled RETAIN credit does not promote M89_5.
3. Keep FULL_G frozen as the explicit whole-game exploratory candidate. Its stage-C0/U8 target and full-policy arena target disagree; refit against policy-matched occupied GEOM stops rather than tuning its threshold on old arena outcomes.
4. Limit new rescue representation ablations to categorical additive versus joint dependence and shrunk joint-to-additive mixing. Let mixing follow effective family count, not arbitrary integrated-information reward. For example, p_mix = w p_joint+(1-w)p_add, w=n_eff/(n_eff+tau), with fixed train-selected tau. This is a predictive dependence ablation; no IIT quantity has been derived.
5. Keep entropy/FEP-inspired information as a feature or ablation of estimated computation value. Origin89 FEP made zero arena rescues; that is an observed inactive branch, not evidence that entropy or FEP is impossible. A forced entropy bonus has no established payoff justification. Compare one information-rich posterior against otherwise identical posterior with those features removed.

Native token GEOM and frozen E13 GEOM policy are distinct objects. Low credit of native token GEOM does not lower the E13 controller's measured performance.

## Historical drift watchdog
Actually read git objects:
15f3a198:docs/QUARTZ_THEORY.md
3bcaa435:docs/legacy/mcts_study/tai-omoknuni-prd.md
7241ad0c:docs/THESIS.md

Original theory identifies observable-search-statistic root score shaping, adaptive stopping, and parallel allocation. VOC is expected improvement minus compute cost. The same document explicitly states fixed design constants rather than a hyperparameter-free guarantee.
Legacy TAI PRD motivates thermodynamic efficiency and active-inference exploration; it contains heuristic free-energy ingredients and tunable temperatures.
Later THESIS fixes the operative principle as expected decision-loss reduction per compute, with physics motifs as sources of statistical observables.

Preservation:
- Same evaluator and matched checkpoints maintain algorithmic attribution.
- Native compact execution belongs to measured P4 engineering cost; it does not itself establish original P2 NN-evaluations-per-move claim.
- Proper occupancy and continuation labels directly repair the link between computation-value principle and actual decisions, preserving P1.
- Statistical physics and information geometry motivate state summaries and predictions; literal quantum/thermodynamic superiority and literal FEP/IIT claims remain unsupported.
- Original P2 compares ≥30% physical NN/move saving at noninferior score to effective-budget-normalized A1_legacy_base. KX5/VX2 and Rapfi Q96 comparisons have different references. Origin90 should keep that original comparison explicitly unresolved unless actually executed.
- Learned coefficients, price, and safeguards remain explicit controls; do not rename the learned model zero-tunable.

## Next integration
Parent can copy the evidence JSON and this report into the Origin90 R2/R4 record, and extend history89.py with data89 readers/PLAN89 arms/seed90. The actual weight calculation above is complete; child generation and policy fitting are subsequent C-stage work. Archive extraction is local and already verified; no need to rematerialize or rerun unchanged selftests.
