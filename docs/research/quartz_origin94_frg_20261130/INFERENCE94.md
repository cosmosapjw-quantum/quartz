# Origin94 — frozen-policy inference

Date: 2026-11-30 Asia/Seoul. Scope: one completed theory-to-code cycle. The selected small-NN policy remains **COMPACT_GEOM** and the selected Rapfi policy remains **Q64**. The new learned candidates are not promoted. This is an empirical selection result for the declared panels, not a general impossibility result for the proposed theory.

## Estimands and experimental units

Terminal payoff is Y in {-1,0,1}, while reported score is (1+Y)/2. The priced objective is J = E[Y - lambda N_own], where N_own counts actual physical calls by the controlled player. Lambda is 0.01 payoff/call in the small-NN lane and 0.002 in Rapfi. Consequently a score difference is multiplied by two before entering a signed payoff difference. CPU and wall time are measured separately, not substituted for call cost.

Small-NN uses the three byte-pinned pretrained checkpoints 101, 41 and 211, each against its **same checkpoint B32 MCTS** opponent on 7x7 K4. The 48 ARENA opening families contain both colors and all three checkpoints. Every arm has 288 games. Rapfi uses the same pinned pretrained NNUE and a B128 MCTS opponent on 15x15 freestyle, with 24 ARENA families, both colors, and 48 games per arm. The two lanes are not pooled.

The 4,000-replicate percentile bootstrap resamples entire opening families. Colors/checkpoints stay together inside a family. Intervals below are exploratory marginal 95% intervals, with no simultaneous or P2 guarantee. An empirical zero-width contrast interval from identical observations is not proof of population equivalence.

## Small-NN whole games

| Policy | Score | Actual own calls | Own moves | Calls/move | Controller CPU ms/game |
|---|---:|---:|---:|---:|---:|
| COMPACT_GEOM | 0.805556 | 190 | 733 | 0.259209 | 2.618812 |
| KX5 | 0.802083 | 885 | 719 | 1.230876 | 13.378902 |
| SX2 | 0.805556 | 214 | 729 | 0.293553 | 4.141142 |
| F01 joint-net LCB | 0.805556 | 214 | 729 | 0.293553 | 4.222702 |
| F03 Gaussian entropic approximation | 0.805556 | 214 | 729 | 0.293553 | 3.925584 |
| F04 common-law witness | 0.805556 | 214 | 732 | 0.292350 | 4.176512 |
| FX1 FISH/witness/local rescue | 0.805556 | 214 | 729 | 0.293553 | 4.131119 |
| FX2 interaction/net-LCB rescue | 0.805556 | 214 | 729 | 0.293553 | 3.916146 |

All eleven new candidates have the same score and total own call count on this panel. Their signed priced utility difference from GEOM is -0.000833333 per game, with marginal interval [-0.001215278, -0.000486111]. The full 16-arm table is in AUDIT94.json and SUMMARY94.json. These small absolute differences coexist with a 12.8–13.2% calls/move increase because the proof-assisted controller already makes very few NN calls.

The key coverage observation is that CAL has **zero eligible changed-stop readouts**, and ARENA has **three per candidate**. The readout changes are real: F00 retained twice, F04 three times, F01/F02/F03/F05/F06/FX1/FX2 once, and F07/FX0 zero times. Yet the three opportunities did not separate payoff or total call cost. The data therefore support keeping GEOM; they do not identify a population advantage of covariance, entropy or interaction features.

GEOM versus the older KX5 control has 78.9411% lower calls/move (interval [77.5354%, 80.0548%]), a score difference +0.00347222 ([-0.00694444, 0.01388889]), and priced net +0.0310764 ([0.00805556, 0.05677083]). This is a replication contrast between existing controls, not an Origin94 learned-controller breakthrough and not the original A1/P2 comparison.

## Rapfi whole games

| Policy | Score | Calls/move | Calls/game | Execution CPU s/game |
|---|---:|---:|---:|---:|
| Q64 | 0.458333 | 37.985507 | 491.437500 | 0.148843 |
| Q96 | 0.489583 | 57.891549 | 856.312500 | 0.252776 |
| PROBE_LOW | 0.458333 | 37.985507 | 491.437500 | 0.151911 |
| PROBE_ALWAYS | 0.489583 | 57.891549 | 856.312500 | 0.278020 |
| PROBE_LEARN | 0.489583 | 55.299169 | 831.791667 | 0.258541 |
| SELECT = Q64 | 0.458333 | 37.985507 | 491.437500 | 0.137754 |

The learned gate purchased 430 of 524 exposed probes. Compared with Q64 its score difference is +0.03125 ([-0.041667, 0.104167]), but calls/move increase by 45.5797%. Its priced net difference is **-0.618208** ([-1.242594, -0.147331]). On the declared price and panel, the extra computation does not pay for itself. Execution timing excludes independent receipt/proof auditing; the latter costs about 0.003–0.005 CPU s/game. Differences between Q64 and its repeated SELECT execution show why tiny timing differences are not treated as mechanistic effects.

Q64 versus Q96 saves 34.3851% calls/move ([28.1800%, 39.1390%]), with score difference -0.03125 ([-0.104167, 0.041667]). Its priced net is +0.66725 ([0.207386, 1.285139]). The call-saving interval extends below 30%, playing-strength noninferiority is not established, and Q96 is not the original A1 anchor. Therefore the original P2 claim remains unresolved.

## Why the TRAIN signal failed to transfer

The new first-probe implementation allows an exact descriptive decomposition under its reset continuation contract:

    mean probe net = p_change * mean_changed_future_net - lambda * mean_extra_root_calls.

| Split | Changed / pairs | Mean changed future net | Mean extra root calls | Mean always-probe net |
|---|---:|---:|---:|---:|
| TRAIN | 1 / 22 | +3.536 | 23.727273 | +0.113273 |
| CAL | 1 / 16 | -0.676 | 23.875000 | -0.090000 |

These identities are recomputed exactly as fractions in summarize94.py, including paid root cost on unchanged-action outcomes. The positive TRAIN mean is driven by one pair with D=2, future-call difference=-768 and extra root calls=24. CAL's only changed pair has D=0, future-call difference=338 and extra root calls=32. This exposes sensitivity to a rare conditional outcome; it does not prove a unique cause of every whole-game result or imply an IID-binomial confidence model.

## Theory and model scope

Joint net uncertainty uses the covariance of posterior conditional means, including -2 lambda Cov(D,F), after restoring physical call units. It is not raw predictive outcome variance. The actual regression lineage is matrix-normal/inverse-Wishart; the marginal posterior is Student-t. The beta=2 entropic score is explicitly a moment-matched Gaussian working approximation, because a nondegenerate Student-t has no nonzero exponential moment. No Gaussian tail probability or calibration certificate is attributed to the deployed approximation.

The WITNESS models use one family-weight draw across both stage and observable-context cells, and directly enumerate 256 deterministic masks. Their positive development objective is conditional on the supplied reached population and finite law set. Family-bootstrap vertices do not by themselves establish population containment. The fresh whole-game panel measures the different candidate-occupancy estimand.

The development Gaussian projection diagnostic gives actual-only lost net innovation 0.0179961 for CORE and 0.0120455 for FISH, corresponding to model-local one-step KG bounds 0.0535179 and 0.0437848. A fitted contrast direction makes that fitted loss numerically zero. This is an in-sample algebraic property under the supplied Gaussian moment law, not an out-of-sample performance result or deployed neural compression. FEP-inspired entropy/KL and IIT-inspired interaction features remain explicit ablations; neither a biological FEP mechanism nor integrated information Phi was measured.

## Evidence volume and defects

Metered experiments contain 6,012 new small-NN terminal games and 328 Rapfi terminal games/continuations, totaling 6,340 scored terminal units. They use 204,119 NN and 646,805 NNUE calls, totaling 850,924 physical calls across both players (the policy tables separately report own calls). Dispatch/smoke adds 84+471 calls, yielding 851,479 metered experiment-and-smoke calls. Regression-test internals are not included in that meter. The 864 old HIST source games are reused provenance, not new games. Rapfi screening also contains 63 actual root records, included in its physical-call total.

All raw gzip shards remain unchanged. Rapfi's saved derived request history had a mutable-list alias in 9,226 of 9,340 rows; the native receipt preserved the actual prefix. Every row was checked against an independently reconstructed trajectory and exact alias target. The repaired auditor reconstructs requests only after these checks. It also excludes wall_ns from repeated proof semantic equality. A separately named corrected runtime uses owned history snapshots and new context/source guards, with eight focused regression checks. The frozen executed source remains available and byte-identical.

The NN auditor needed an explicit repository cwd for its Git blob check; this invocation repair changed no data, model or game runner. Initial failures and pre-repair auditor sources are retained. Numerical projection support and finite-entropy small-beta repairs are described separately in THEORY94.md. These implementation/numerical issues are not classified as failures of the underlying mathematical identities.

## Decision and next construction

Keep the selected existing policies. Retain the implemented FRG operators, weak-parent mutation lineage, first-probe native callback, exposure records and corrected request snapshot code. The next construction should put the natural change-event rate, conditional benefit and paid acquisition cost into one common posterior law, instead of adding readout complexity before sufficient opportunities are observed. The posterior target is E[p*m - lambda*c | data], including posterior dependence between p and m. An explicitly enriched diagnostic set must retain its sampling probabilities and stay separate from natural full-game confirmation.

The next actual execution should freeze that new model and its change-opportunity criteria before a new CAL/ARENA panel, then restore the exact A1/NI comparison if making a P2 claim. This document proposes the next cycle; it does not initiate one.

Sources: THEORY94.md, AUDIT94.json, RAPFI_AUDIT94.json, SUMMARY94.json, DIAGNOSTIC94.json, HARNESS_LINEAGE94.md, RAPFI_ALIAS94.json and the byte-pinned locks. RESULTS94.png/svg are generated only from these audited summaries.
