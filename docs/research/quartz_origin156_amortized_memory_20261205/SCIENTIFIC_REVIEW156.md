# Origin156 independent scientific interpretation — C09

Reviewer: `/root/theory156`. Date: 2026-12-05. Scope: inspect the completed campaign's copied summaries and frozen analysis definitions; independently recompute their aggregation and completion bounds; identify the next concrete research step. No fit, game, weight update, remote mutation or Git operation was performed for this review.

**Assessment.** The observed complete-session cost result for immutable model+gate binding and the observed fit-cost result for Q are supported by the declared finite-panel estimands. Neither result establishes general game-strength improvement. Q's heldout advantage is concentrated in one Gomoku lane, and T's average heldout base-loss advantage is dominated by tic-tac-toe while T costs more than G and its blind control. The campaign also contains a constructive recovery path: memory-generated training data and memory used during online search have different observed outcomes. The former merits a separate next candidate with fresh search at deployment.

## 1. Source identity and independent calculation

| Evidence | Identity |
|---|---|
| Copied `RESULTS_BRIEF156.json` read by this reviewer | SHA-256 `44cb7cec3081e612457edc781ed114956af51ff369e81e2e87b5ee944be6845c`; 289,306 bytes |
| Complete results identified by the copy | SHA-256 `e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86`; 5,094,819 bytes |
| `analysis_agent/analyze156.py` | SHA-256 `94487d4d27d1956f494fbea693ede82c16cd679cd91d0227a7ab7e4b3ad0f215` |
| `analysis_agent/reconcile_fit156.py` | SHA-256 `3587256cd008750df3fdf3dd1b9f11c74d2d9806d5fa2d89fadbc9de1781bf63` |
| Frozen scoring `NUMERICS156.md` | SHA-256 `b61b8c137613bea19e0e18d7ee26334fc04cc34f6fd9a40e890c6b6592e514a2` |
| Execution contract | SHA-256 `fe3586270a4f03d63884a5b0b19aba3fc3b9b79ae88f4e7b445549152fb651f4` |
| Campaign driver read for interpretation | SHA-256 `ce66f7fb3363d73cd5ce82351fb490a9a64ae94fbfe669c2bbc05ac5fa6cfce0` |
| Independent calculation `check_scientific156.py` | SHA-256 `240b29b381ea1888b75678fed37b08a894e3307aaa1632ced83a57a1949cc9fd` |
| Independent result `SCIENTIFIC_CHECKS156.json` | SHA-256 `63edd9f1c324fbb65dc789b3dad0691ccf55cb2d1a1d714fdc1ddd8c78f2c147` |

The complete-results source path supplied by the exact field-copy record is `/home/cosmosapjw/quantum/research/quartz_origin156_amortized_memory_20261205/docs/research/quartz_origin156_amortized_memory_20261205/RESULTS156.json`. This review directly read and hashed the local copied summary. It does not claim to have independently downloaded and replayed every underlying archive or episode.

The independent Python3.12.16 calculation completed with exit 0. It checked **80 lane→family→macro summaries, 22 cost-ratio summaries, 279 native count/completion-bound rows, nine native contrasts and eight external routes**. Native completion arithmetic used exact Fractions before comparison with the reported floats. All checked values agreed. Input digest was checked again after computation; no source change occurred.

The recorded analyzer status is `reconciled_descriptive_pilot`. Its source checks accepted correction losses explicitly in `reconcile_fit156`; the reported zero local nonincrease violations is therefore conditional on those reconciliations succeeding, rather than an empirical claim about heldout losses. The separate parent-reported analyzer execution completed with exit 0; this review's own execution is the summary check described above.

## 2. What the aggregation measures

Cost contrasts are candidate/baseline ratios. A ratio below1 means lower observed cost. The primary cost summary averages **log2 ratios** within lane, then equally across lanes within each family, then equally across six families, and exponentiates. Family lane counts are chess2, connect4=1, go10, gomoku8, hex1 and tic-tac-toe1. This geometric estimand gives each family weight1/6; it is not the ratio of all CPU totals and is not the percentage reduction in the entire workflow.

Heldout improvements use `baseline_loss − candidate_loss`, so a positive CE+MSE or hinge number means a decrease. The same lane/family hierarchy applies. A small arithmetic loss difference is not a percentage change or an Elo quantity. Ratios, additive savings and heldout loss differences must remain separate.

Two windows are repeated complete-session measurements with shared artifacts and baselines. They are useful for displaying timing variation but do not supply two independent scientific populations. The 5,152 paired contrasts reuse 4,232 process cells; the contrast count is not an independent sample count. Similarly, paired colors, shared openings, two initialization seeds, common teacher data and related rules/board sizes induce dependence in the learning/game panel. No confidence interval, Bayesian posterior, independence claim or population-level noninferiority conclusion follows from these counts.

Complete-session CPU includes native process lifetime and client CPU once, including open, binding, warmup, search, close and binding destruction. Nested timing counters are diagnostics and must not be added again. The search CPU threshold is not a hard whole-session CPU bound. Gate acquisition plus three fits cost **106.319195896 seconds of CPU**, with panel/calibration costs outside that setup figure. These costs remain separately reported; the comparative search ratios do not erase them or establish a universal amortization threshold.

## 3. Binding result: real finite-panel improvement, heterogeneous payoff

For fixed-logical `model_gate/legacy155`, the independently reproduced geometric ratio is **0.9385821040910467**, corresponding to **6.1417896% lower cost under this estimand**. The two repeated windows give0.919416854 and0.958146854. The mean additive saving under the declared hierarchy is525,547.638ns per query, or about0.526ms.

| Family | Geometric CPU ratio |
|---|---:|
| Chess | 0.722187506 |
| Connect4 | 0.985166791 |
| Go | 1.013205863 |
| Gomoku | 1.019111725 |
| Hex | 0.976657403 |
| Tic-tac-toe | 0.952822804 |

Chess makes a large contribution. A **posthoc concentration check**, excluding the chess family, gives a geometric ratio0.989092091 but an additive saving of **−206,942.476ns/query**. These are different estimands; their different signs are not a mathematical contradiction. This diagnostic does not replace the frozen all-family estimate or justify dropping unfavorable families.

The observed fixed-logical lifetime ratios for repeat-root sessions with1,2,8,32 queries are0.977294352,1.012695355,0.926477998 and0.846349535. The longer measured sessions support the amortization mechanism, while these four noisy measurements do not identify a universal monotonic break-even query count. Gate-only binding is slower in this fixed-logical summary (1.014625364); model-only is0.980624483; combined is0.938582104. The combination is the supported implementation candidate; neither independent parse component should receive the entire combined credit.

There are **zero reported fixed-logical parity violations across2,576 paired contrasts**. The analyzer checks policy, chosen action, root value, model identity and logical iterations for those actual pairs. This supports semantic preservation on the covered fixed-logical cases with the adequate caps used. It does not imply identical timing features/admissions, equal CPU-threshold trajectories, identical evaluator-call counts or a universal algorithm theorem.

## 4. Q versus P: cost improvement is broader than heldout improvement

Q/P's equal-family geometric fit-CPU ratio is **0.8937760321870813**, a10.6224% reduction. Every reported family and all23 lane mean-log contrasts have lower Q fit cost. The actual summed fit CPU is44.579471205 seconds for P and42.513814116 seconds for Q: the pooled-total ratio is **0.9536634905447618**, saving2.065657089 seconds, or4.63365%. Both are correct, but they answer different weighting questions.

The average test CE+MSE improvement is **+0.001382585366566976**. Its family decomposition is approximately0 for four families, **−0.003640258312225342 for Go** and **+0.01193547248840332 for Gomoku**. Chess contributes only+2.98e−7. More specifically, `gomoku15_renju` improves by0.09512412548065186; `go9_cn` worsens by0.032793402671813965. Removing only the Renju lane and recomputing the same six-family hierarchy gives **−0.0005980968475341797**. That is an explicitly posthoc influence check, not a revised primary result.

Q/P's heldout hinge improvement is **−0.0009573331413169702**, so hinge is slightly worse on average. The reported proxy-regret improvement is exactly0 at macro, family and lane-mean levels. This does not mean every individual prediction, paired-seed value or model is identical: only one of46 final-model fit pairs is a byte alias. The zero proxy mean supplies no observed improvement in that particular finite-reference decision metric.

P and Q each made2,208 local correction attempts. P accepted2,065; Q accepted2,062; rejected attempts were classified as observed base increases. The accepted corrections have zero reconciled local nonincrease violations. Their comparator is **each arm's own current post-base training checkpoint**. Neither the guard nor the fact that Q is cheaper implies heldout dominance over P, G, or a shared post-base trajectory. Algebraic float32 reductions can lead the two arms to different subsequent checkpoints even with the same initial weights and G targets.

The Q/P native weight comparison has184 starts,32 unknowns and four alias-null-control games. Its equal-family eligible completion bound is **[−11/64,91/960] = [−0.171875,0.094791667]**. It does not resolve the sign of the panel's completed strength comparison. Q also remains about4.50684 times G's geometric fit cost; optimization of a costly correction is useful progress, not a free or universally beneficial training method.

## 5. T trace result: useful hypothesis, no promotion from the present evidence

T/G improves average heldout test CE+MSE by **+0.010183249165614446**, but tic-tac-toe alone contributes+0.01130447785059611 to that macro. The other five families average **−0.0013454744219779967**. T/B, the more direct trace-input comparison with the same14→7→1 architecture and paid trace updates, has a+0.010691534479459128 macro base improvement; excluding tic-tac-toe gives **−0.0007355320453643798**.

T/G fixed-logical complete-search cost is **1.0086327152895846** and its CPU-threshold cost is1.005246549731744. Its student-fit ratio is a separate quantity,1.0009341277468955. T/B fixed-logical search cost is1.0145306584164224. Thus neither the G comparison nor the matched blind comparison establishes a net cost benefit from the chosen pair traces.

T/G's heldout hinge improvement is−0.005783001333475112 and its proxy improvement is only+0.00006609042378071065. The native search completion bound is[−0.079166667,0.204166667]; the native trained-weight bound is[−0.116666667,0.2]. Both leave the sign unresolved. Three actual gate fits and their original arrays are present, but lower training MSE is not evidence of out-of-sample admission utility. Equal parameter count113 between G and T is not equal architecture; T/B is the relevant comparison for using the additional temporal inputs.

The L9 representation-separation theorem remains a statement about possible information. It is not invalidated by this outcome, and it does not convert these results into a demonstrated Quartz information gain. The temporal feature should remain a mutation candidate rather than become the default on this evidence.

## 6. Game outcomes and unknown completion bounds

For N starts with W wins, L losses and U unknown outcomes, assigning each unknown any outcome in[−1,1] gives

\[
I=[(W-L-U)/N,\;(W-L+U)/N].
\]

The macro interval averages these endpoints within lane/family under the frozen weights. It is an exact algebraic range for completing this finite panel, **not a sampling confidence interval**. Unknowns are not scored as losses or draws. Alias-null controls are excluded from strength credit, with any missing eligible coverage represented explicitly.

For **native online search M/F**, the family completion bounds are:

| Family | N | W | L | Unknown | Family bound |
|---|---:|---:|---:|---:|---|
| Chess | 4 | 1 | 2 | 1 | [−0.5,0] |
| Connect4 | 2 | 1 | 1 | 0 | [0,0] |
| Go | 20 | 5 | 5 | 10 | [−0.5,0.5] |
| Gomoku | 16 | 6 | 10 | 0 | [−0.25,−0.25] |
| Hex | 2 | 0 | 2 | 0 | [−1,−1] |
| Tic-tac-toe | 2 | 1 | 1 | 0 | [0,0] |

Their equal-family mean is exactly **[−3/8,−1/8] = [−0.375,−0.125]**. Every possible completion of the unknown outcomes remains negative for this fixed weighted panel. The pooled interval is instead **[−9/23,2/23] = [−0.391304348,0.086956522]**, because Go has20 starts while Hex has2. Reporting only the pooled interval would omit the sign of the preregistered family-weighted estimand; reporting the negative macro as a population confidence statement would overclaim it. One opening/color pair per search contrast/lane is a small, dependent panel.

There is a useful distinction for recovery: **native weight M/F** has equal-family bounds **[1/480,121/480] = [0.002083333,0.252083333]**, despite a pooled interval[−19/92,17/92]. Its92 starts have18 unknowns and no alias exclusions. In `research156.game_one`, weight comparisons use arm F for both players; only their trained evaluator weights differ. Thus this result concerns memory-generated teacher data followed by fresh search, whereas the preceding negative result concerns memory during online search. This is a constructive finite-panel signal for separating those two uses of memory, not evidence that all future M-trained students will be stronger.

All736 native starts are accounted for across the nine reported contrasts;155 outcomes are unknown and eight games are alias-null controls. The outcome and alias categories are not interchangeable. No additional strength credit arises from counting both correlated colors or the second Q/P opening as independent model-training replications.

For external play, the eight recorded routes sum to **76 losses,0 wins,0 draws,0 unknowns**: GNU Go28, Rapfi20, Stockfish8, and MoHex, NN7_X1_policy, OpenSpiel, Pons and Rapfi_NNUE_policy four each. The completed panel therefore has net-win score−1 without a censoring ambiguity. It directly shows no external wins for the tested G/T configurations under those routes and budgets. The opponents' budgets are heterogeneous and unequal, so this is not an equal-compute Elo comparison or a controlled estimate of the memory/trace effect versus F. It is still substantive negative evidence for any claim of current external competitiveness.

## 7. Concrete next algorithm work

**First priority: retain the useful memory-teacher component while removing online memory from the deployment comparison.** Implement a prospectively fixed student arm trained from M teacher targets and evaluated with the common immutable-bound F search. The existing weight experiment already supplies this decomposition and its positive finite-panel signal; turn it into an explicit algorithm/data path rather than describing memory as a single on/off package. Account for the M teacher-generation cost and common evaluator-binding cost. Continue to compare against F-teacher/F-search and G-teacher/F-search at the same update budget. The discriminator is whether the positive student signal persists on new reserved openings/seeds and across families, without the online-search degradation. The present heldout panel may motivate this candidate but must not select its future checkpoint or family exclusions.

**Second priority: separate cached computation from algebraic-gradient trajectory changes.** Add a cached-hidden/value P variant that retains the original policy-head autograd expression and tie/rounding path, with the same serialized candidate guard. This is a concrete reuse of L7; it can remove redundant hidden forwards while avoiding the extra L3 reduction-order change. Compare parent P, cached-autograd P and algebraic Q with fixed inputs/checkpoints. Reuse the existing P/Q gradient and acceptance archives to locate the first divergence in Renju and Go9-CN, then use the already identified cases as implementation discriminators. Such a mutation can identify whether a cheaper protected update is available without attributing Q's concentrated heldout changes to caching itself. It is a proposed next implementation, not an experiment executed in this review.

**Keep T as a constrained reserve.** Its actual extra-input value is not yet established by T/B, and its full costs increased. A subsequent trace mutation should target a declared future episode value or full-cost admission objective with causal prequery features and matched blind cost, then be tested against the current T/B pair. The existing immediate native-operation CPU label does not itself supply the counterfactual future retention value in L8; collecting that supervision would be new research, not a reinterpretation of this campaign. Do not enlarge the neural architecture merely to absorb the present adverse result.

The failed D direction also retains a specific useful component: D/G improves hinge by0.7603852344366412 and proxy regret by0.012723298816325189, while worsening base loss by0.03281995703776677. Preserve its original gradients as a source for protected direction mutations rather than promoting D unchanged. This supports the existing separation of objective benefit, base-loss damage and cost.

## 8. Status, limitations and publication boundary

Arithmetic and source-definition checks found no blocker to reporting these finite descriptive results. The coverage counts are internally consistent:2,760 main plus1,472 binding cells;368 fits =23 lanes×2 seeds×8 arms;17,664 ordinary SGD updates;4,416 P extra autograd head calls;4,416 Q algebraic head pulls. The three gate fits add1,536 separately recorded Adam updates. Original-gradient verification covers368 student archives with3,165,295,104 raw array bytes. These are completed-work counts, not independent statistical sample sizes.

Claims of broad strength improvement, external competitiveness, universal break-even or statistically established noninferiority remain unsupported by the present data. The declared finite-reference proxy has no uniform true-Q error bound; a zero proxy change cannot certify equal playing strength. The current report's posthoc exclusion checks only diagnose concentration and do not alter the frozen primary results.

Scientific execution and publication/restore are separate states. At assignment, the parent reported a C05 external publication backlog and a verified local C06 archive. This local review does **not** verify publication of C06–C10, an external restore, fsync completion or backup deletion. It makes no completion claim about those operations. Only the parent-side verified publication/restore receipts can establish them.
