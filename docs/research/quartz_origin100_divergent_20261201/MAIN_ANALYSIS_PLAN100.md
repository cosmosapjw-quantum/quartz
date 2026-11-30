# Origin100 main-arena analysis contract

Status: fixed before prospective arena outcomes. This document governs the NN and Rapfi main lanes only. The arena consists of 528 physical terminal games: NN 396 and RAPFI 132. Other separately specified game lanes do not change this contract.

## Frozen inputs and admission

The authoritative plan is `PLAN100.json`; `ARENA_FREEZE100.json` pins the plan, frozen model, controller, receipt verifier and both lane executables. Analysis reads game records only after `ARENA_LOCK100.json` exists, its freeze hash matches, all five DONE receipts and compressed evidence hashes agree, and all expected games are present exactly once. A partial shard or a nonterminal game is not an outcome. Source/model identities and all analysis dependencies are recorded in the output.

The NN baseline is B32 and the frozen arms are COMPACT_GEOM, SAFE_PRIOR0, PAID_PRIOR, PC_ADD and PC_JOINT. Three already frozen checkpoint seeds (41, 101, 211) share each of twelve opening families. Rapfi's baseline is B128 and the frozen arms are Q64, GUARD99, D50, D100 and BROAD4 over twelve opening families. Each candidate is played in both colours. A baseline mirror is one physical game whose two seats both contribute to the colour-balanced baseline. No outcome-selected arm, hyperparameter change, refit or promotion is part of this analysis.

## Independent implementation audit

Replay the opening and every subsequent legal move on an independent board implementation, including side to move, terminal winner, no continuation after terminal, and exact history prefixes. Verify every row's move, arm, receipt, physical evaluator-call count, cap/visit accounting, CPU/wall values and request identity. Check the native100 resident receipts with verify100, resident99 with its verifier, and the remaining Rapfi safety receipts with their existing source verifier. For NN, verify physical/logical cache accounting, checkpoint identity, safe selected actions and replay the deterministic PAID_PRIOR/PC_ADD/PC_JOINT controller traces from stored prefix snapshots using the frozen model without new engine evaluations.

Audit D100 versus GUARD99 on all paired colour/family terminal games: exact terminal history and winner, same-root moves and physical calls, and the applicable skip/readout statistics. Equality is an implementation equivalence result, not independent repeated evidence for strength. Any failed identity, game completeness or board/receipt invariant blocks a passing main analysis and is reported.

## Estimands and units

For a seat with colour c in {-1,+1} and terminal winner w in {-1,0,+1}, define signed utility Y=c*w, displayed score S=(Y+1)/2, own physical evaluator calls C, own played moves M, and net utility U=Y-lambda*C. Lambda is 0.01 for NN and 0.002 for RAPFI, taken from the frozen plan and checked explicitly. Calls from the opponent are excluded from the seat's own cost.

Per-game own C, M, CPU and wall times are retained. Report own calls/game, own moves/game, calls/move=sum(C)/sum(M), CPU milliseconds/game, CPU milliseconds/move=sum(CPU)/sum(M), and wall milliseconds/game and/move separately. Physical-game totals count the mirror once; logical colour-seat outcome/cost summaries include both its seats. CPU means retain the accounting exposed by each runtime and are not silently substituted for wall time.

First average the two colours for each checkpoint and family. In NN average the three checkpoint-specific means inside the same opening family. Thus both lanes have exactly twelve family clusters; the NN checkpoints are not thirty-six independent opening samples. Checkpoint-disaggregated NN results are diagnostics only.

For each arm retain all twelve family rows, including family identity, job_id, Y, score, own_calls, own_moves, cpu_ms, wall_ms, net, delta_Y_vs_baseline, delta_score_vs_baseline and delta_net_vs_baseline; NN rows also contain the corresponding COMPACT_GEOM contrasts. Baseline rows have zero deltas to baseline. Missing labels are not imputed.

## Paired posterior summaries

Use 5,000 Bayesian-bootstrap draws W ~ Dirichlet(1,...,1) over the twelve observed opening-family clusters. Fix NumPy RNG seeds 2026120110011 for NN and 2026120110012 for RAPFI. Reuse each lane's identical draw matrix for every arm and every paired contrast. For ratios, apply each draw to the numerator and denominator separately before division.

For each arm and each preregistered pairwise contrast report the empirical mean, equal-tailed 95% posterior interval [q0.025,q0.975], posterior probability of positivity where meaningful, and the lower endpoint explicitly. This is an empirical-support Bayesian-bootstrap posterior conditional on the observed families. It is not a frequentist confidence guarantee, non-inferiority certificate, generalization proof or approval gate at n=12.

Report every arm and every unordered pairwise contrast with direction later arm minus earlier arm in [baseline]+the frozen plan order. This includes each NN candidate versus COMPACT_GEOM and PC_JOINT minus PC_ADD, plus D100 minus GUARD99. Preserve actual per-family difference lists for score, signed Y, own calls, net and timing. The checkpoint diagnostic uses the same opening-family cluster unit.

## Output schema and claim discipline

`MAIN_ANALYSIS100.json` contains `lanes.NN.arms.<arm>.per_family` and `lanes.RAPFI.arms.<arm>.per_family`, plus `lanes.<lane>.contrasts.<A>__minus__<B>.per_family` and `posterior`. Every per-family row includes `family` and `job_id`; contrast rows provide `delta_Y`, `delta_score`, `delta_own_calls`, `delta_net`, `delta_cpu_ms` and `delta_wall_ms`. Arm rows carry the values and matched baseline/GEOM differences above. Output also includes physical totals, logical seats, integrity audit, source identities, checkpoint diagnostics and same-path parity diagnostics.

`MAIN_ANALYSIS100.md` reports all frozen arms with the paired score and net posterior lower bounds, resource costs and material audit limitations. Statistical effects, numerical checks and implementation equivalence are stated separately. No winner selection or release/strength certification is inferred from the largest observed value. MathHarness may consume the actual family-level observations as evidence, with the twelve-cluster dependence and diagnostic status preserved; this script does not modify weights.
