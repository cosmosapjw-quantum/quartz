# C10 actual MathHarness projection

Source: `C10_MATERIALIZATION_VERIFICATION158.json`, SHA-256 `51c8988ef853a694892d5648491b9601c2b58780c838120adf91dd8637aa1c6f`. These are the final **20-candidate C10** weights, read from immutable actual artifacts. This projection ran no new game, training, root query, or unchanged control test.

The retained 38 observations comprise 13 active admitted events and 25 diagnostic events. Admitted score signs are 5 positive, 7 negative, and 1 zero. C10 added zero observed events, zero admission-state assignments, zero empirical event credit, and zero admitted-support components. All 1111 historical contexts remain. The 3113 admitted-support components are unique source bytes supporting admitted events, including negative and zero outcomes; they are not counts of positive gains or independent replications.

## Final resource-specific priorities

Each prior is the declared 0.25 mean of compatible final Origin157 parent log priorities, with a labelled zero fallback when no compatible namespace and unit exists. The score increment is clipped to [−0.25,0.25]. For each separately typed context, the scheduler uses `q_i = 0.2/20 + 0.8 softmax(prior_i + score_i)`. These are exploration weights, not posterior probabilities or significance estimates. The fixed96 and CPU-limited contexts retain separate contracts and distributions.

| Candidate | Namespace / unit | Context | Raw gain | Scheduling score | Inherited log prior | Current log priority | Proposal weight |
|---|---|---|---:|---:|---:|---:|---:|
| N158-R03 | cost / dimensionless_relative_cpu_saving | head_cpu_limited | 0.010500907169870267 | 0.010500907169870267 | 0.037300840637628896 | 0.047801747807499163 | 0.051042227714831911 |
| N158-R03 | cost / dimensionless_relative_cpu_saving | head_fixed96 | -0.29980563905909313 | -0.25000000000000000 | 0.037300840637628896 | -0.21269915936237110 | 0.042001022453087504 |
| N158-R03 | learning / nats_per_root | head_cpu_limited | -0.0073593468179120073 | -0.0073593468179120073 | 0.0060508406376288924 | -0.0013085061802831149 | 0.049807993952945620 |
| N158-R03 | learning / nats_per_root | head_fixed96 | 0.00059549201129262979 | 0.00059549201129262979 | 0.0060508406376288924 | 0.0066463326489215220 | 0.050129735385697906 |
| N158-R03 | root_proxy / dimensionless_named512_reference_proxy_regret | head_deploy_cpu_limited | -0.0021805453232716702 | -0.0021805453232716702 | 0.0000000000000000 | -0.0021805453232716702 | 0.049917220537481946 |
| N158-R03 | root_proxy / dimensionless_named512_reference_proxy_regret | head_deploy_fixed96 | -0.0099715546923902863 | -0.0099715546923902863 | 0.0000000000000000 | -0.0099715546923902863 | 0.049622776723492835 |
| N158-R05 | cost / dimensionless_relative_cpu_saving | head_cpu_limited | 0.0070342869658400510 | 0.0070342869658400510 | 0.034455486207489103 | 0.041489773173329150 | 0.050783986079276311 |
| N158-R05 | cost / dimensionless_relative_cpu_saving | head_fixed96 | 0.010285553686670199 | 0.010285553686670199 | 0.034455486207489103 | 0.044741039894159298 | 0.051396985046051412 |
| N158-R05 | learning / nats_per_root | head_cpu_limited | -0.0013211601178784067 | -0.0013211601178784067 | 0.0032054862074891045 | 0.0018843260896106977 | 0.049935297321644062 |
| N158-R05 | learning / nats_per_root | head_fixed96 | -0.011234351311634611 | -0.011234351311634611 | 0.0032054862074891045 | -0.0080288651041455061 | 0.049545123720892065 |
| N158-R06 | learning / dimensionless_relative_test_loss_reduction | fullnetwork48_test | 0.00028316050301860043 | 0.00028316050301860043 | 0.0031816831878733842 | 0.0034648436908919847 | 0.049978153046111903 |
| N158-R06 | root_proxy / dimensionless_named512_reference_proxy_regret | named512_horizon3 | -0.010168921663578965 | -0.010168921663578965 | 0.0000000000000000 | -0.010168921663578965 | 0.049615344480779124 |
| N158-R06 | strength / signed_terminal_utility | native_transfer | 0.0099206349206349201 | 0.0000000000000000 | 0.0031816831878733842 | 0.0031816831878733842 | 0.049969850757972639 |

The R03 fixed96 raw CPU saving is −0.29980563905909313, while its scheduling increment is clipped to −0.25. The separate CPU-limited saving is +0.010500907169870267. R03 fixed96 CE improves by 0.0005954920112926298 nats per root, but both deployed-head named512 proxy-regret gains are negative. These quantities measure different resource contracts and objectives and are not pooled into a performance claim.

The R06 full-network J/F test-loss reduction is 0.0002831605030186004, or about 0.0283161%, including exact-F fallback lanes as zero improvement. Its named512 root proxy-regret gain is −0.010168921663578965. The native-transfer row retains the finite-panel bookkeeping midpoint 0.00992063492063492 and completion range [−0.06106701940035273,0.08090828924162256]; one typed cycle-void has no defined terminal utility, so the performance score is zero. This range is not a confidence interval. External observations, predictable stopping, and the same-F search diagnostic receive no performance score. The original P2 claim remains unpromoted.

## Materialization and replay

First-creation receipt: `/home/cosmosapjw/quantum/research/quartz_origin158_variance_reuse_run_20261206/harness158/C10/f0f19b93bf706a14165e/MATERIALIZATION158.json`, SHA-256 `f196a04c58c369b561c69b508d0b093e72a16b5ce8db6541a592577e2cc6a418`.

The immediate identical-input replay returned `exact_replay`, introduced zero events and zero empirical credit, and preserved all five canonical outputs, five immutable outputs, the first-creation receipt, and its recorded cost. The scientific analysis bytes remain SHA-256 `3109db3657abe457c8f675ceac33706bd4d1010dd996b75f8596c134bc834015`; only the admitted candidate roster and derived priorities changed from C09.

| Immutable artifact | SHA-256 | Bytes |
|---|---|---:|
| ANALYSIS158.json | `3109db3657abe457c8f675ceac33706bd4d1010dd996b75f8596c134bc834015` | 14238060 |
| MATHHARNESS158.json | `3dc98df2858b7e426a1fc6f315d3760c76ef4a1aafb99a178decc694edb9ba06` | 23606312 |
| MUTATIONS158.json | `e19a5cd950b0f2a2595a84ff70f532231c6b57c993e71e53af8d03501b822cac` | 9731013 |
| HARNESS_SUMMARY158.json | `34a1ec715b029e2b077658216ea6640a0475c634f2aebd3673b4d4a1e65cf576` | 882 |
| WEIGHT_TRANSITIONS158.json | `bdfabe2e72eb4a9e879e3329c897063d23a9f3a23837470002508cf2d59848ec` | 5753 |

The 27-command scientific snapshot is unchanged, SHA-256 `b12983c3bf3c09e758068adc2417762b5044a318c4aa58b56f0ff66fd64d2b8e`, with 1297.866970934 CPU seconds. The first C10 materialization used 3.990808000 CPU seconds and 4.151062716 wall seconds. The enclosing C10 materialization-plus-replay command used 6.342655369 CPU seconds and 6.504764680 wall seconds. Inner and enclosing costs are not additive. The enclosing receipt is `/home/cosmosapjw/quantum/research/quartz_origin158_variance_reuse_run_20261206/complete_command_costs158/1796516445150440385-harness_c10.json`, SHA-256 `6b7ee0eb58b7d68a1b75b593f68a2c2fb06e5300fc649628f3e79afeb1be4dd2`; this late harness command stays outside the immutable scientific snapshot.
