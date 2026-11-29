# Origin75: typed tactical frontier

**Disposition: implementation-verified; adaptive acquisition NOT_PROMOTED.**
C0 remains the frozen research reference. Retain bounded frontier as a verified optional operation, not an always-on policy.

## Actual compute and identity

Games 8506 = 2922 development + 5520 independent NN arena + 64 Rapfi. Moves 69876. Game physical NN 586675; development diagnostic physical 26296, extra 4381; Rapfi evaluator calls 113571 (separate).
All NN games Quartz vs the same checkpoint B32; Rapfi Q96/Q104 each separately vs same Rapfi B128. No cross-evaluator games. Fresh locked 60 opening families; 16 fixed pretrained checkpoints. No post-holdout refit.

## Typed frontier and empirical labels

279927 frontier nodes, 61953 replies, 3357 resolved replies; 23 singleton contractions (20 losses, 3 wins). 14 of 20 proved-losing actions win at least one of two actual fixed suffixes. Preserve proof soundness and empirical opponent-dependent utility as distinct objects. PROOF_WITNESSES.json contains exact source identities.

Independent typed checks: 18 channels, 162 conditional groups, 1629 heldout summary checks. CPU reference 2139894 ns/NN. No independent reinference of each NN output.

## Arena outcome (points)

|Panel|C0 score|ADAPT score|FRONT score|LEAF score|LEAF2 score|C0 combined utility|ADAPT combined utility|
|---|---:|---:|---:|---:|---:|---:|---:|
|MAIN|0.910714|0.907738|0.910714|0.910714|0.910714|0.883698|0.874998|
|ARCHIVE|0.902778|0.875000|0.888889|0.902778|0.902778|0.870891|0.835489|
|NOVEL|0.777778|0.777778|0.777778|0.777778|0.777778|0.751611|0.745195|
|TRANSFER|0.791667|0.777778|0.791667|0.791667|0.791667|0.765022|0.746582|

## Paired gates (CPU-inclusive; point and one-sided lower95)

|Panel|Contrast|Combined point|Lower95|All gates|
|---|---|---:|---:|---|
|MAIN|ADAPT-C0|-0.00870024|-0.01712847|FAIL|
|MAIN|FRONT-LEAF|0.00274481|0.00144900|PASS|
|MAIN|FRONT-LEAF2|0.00548035|0.00398906|PASS|
|MAIN|FRONT-CUT|0.00029534|-0.00093515|FAIL|
|MAIN|HARD-FRONT|-0.00063155|-0.00201588|FAIL|
|MAIN|C0-MA4|0.03826115|0.01805729|PASS|
|MAIN|FRONT-C0|-0.00125304|-0.00217178|FAIL|
|MAIN|CUT-C0|-0.00154838|-0.00240322|FAIL|
|ARCHIVE|ADAPT-C0|-0.03540256|-0.06683244|FAIL|
|ARCHIVE|FRONT-LEAF|-0.00743540|-0.03406981|FAIL|
|ARCHIVE|FRONT-LEAF2|-0.00228230|-0.02976437|FAIL|
|ARCHIVE|FRONT-CUT|-0.01348592|-0.04086269|FAIL|
|ARCHIVE|HARD-FRONT|0.01226926|-0.00303355|FAIL|
|ARCHIVE|C0-MA4|0.05033891|0.02026083|PASS|
|ARCHIVE|FRONT-C0|-0.01442635|-0.04185611|FAIL|
|ARCHIVE|CUT-C0|-0.00094043|-0.00148919|FAIL|
|NOVEL|ADAPT-C0|-0.00641636|-0.03409020|FAIL|
|NOVEL|FRONT-LEAF|0.00412806|0.00152537|PASS|
|NOVEL|FRONT-LEAF2|0.00947603|0.00502961|PASS|
|NOVEL|FRONT-CUT|-0.00170247|-0.00337643|FAIL|
|NOVEL|HARD-FRONT|-0.00216967|-0.00565963|FAIL|
|NOVEL|C0-MA4|0.05750059|0.02848007|PASS|
|NOVEL|FRONT-C0|-0.00223495|-0.00413593|FAIL|
|NOVEL|CUT-C0|-0.00053248|-0.00177379|FAIL|
|TRANSFER|ADAPT-C0|-0.01843970|-0.04391377|FAIL|
|TRANSFER|FRONT-LEAF|0.00456127|0.00229700|PASS|
|TRANSFER|FRONT-LEAF2|0.00685450|0.00429850|PASS|
|TRANSFER|FRONT-CUT|-0.00014483|-0.00107568|FAIL|
|TRANSFER|HARD-FRONT|0.00016870|-0.00081414|FAIL|
|TRANSFER|C0-MA4|0.05661623|0.01622937|PASS|
|TRANSFER|FRONT-C0|0.00248643|-0.00081985|FAIL|
|TRANSFER|CUT-C0|0.00263126|-0.00050754|FAIL|

ADAPT fails all four combined benefit gates. FRONT vs typed LEAF and LEAF2 passes MAIN/NOVEL/TRANSFER but not ARCHIVE; this is not benefit over C0. FRONT-CUT never passes. CUT and HARD each have 552/552 identical C0 histories; time can differ. C0 vs MA4 passes all four scoped gates.

## Mechanism totals

- ADAPT-C0: {"better": 2, "bought_no_action_change": 202, "buy": 424, "common_actual_physical_delta": 0, "common_extra_physical_delta": 0, "common_op_disagreement": 302, "common_q_roots": 1530, "common_roots": 2849, "contractions": 2, "cross_target_change": 1, "delta_both_physical": 4866, "delta_score2": -8, "eligible": 560, "episodes": 552, "extra_cpu_ns": 652865471, "fallback": 182, "first_divergence": 165, "front": 424, "frontier_nodes": 81342, "one": 0, "physical": 0, "resident": 742, "same_history": 387, "switch": 670, "terminal_visits": 0, "two": 0, "worse": 6}
- FRONT-CUT: {"better": 0, "bought_no_action_change": 444, "buy": 476, "common_actual_physical_delta": 0, "common_extra_physical_delta": 0, "common_op_disagreement": 0, "common_q_roots": 1874, "common_roots": 3539, "contractions": 3, "cross_target_change": 32, "delta_both_physical": 162, "delta_score2": -2, "eligible": 476, "episodes": 552, "extra_cpu_ns": 591064137, "fallback": 170, "first_divergence": 32, "front": 476, "frontier_nodes": 91298, "one": 0, "physical": 0, "resident": 646, "same_history": 520, "switch": 552, "terminal_visits": 0, "two": 0, "worse": 1}
- CUT-C0: {"better": 0, "bought_no_action_change": 472, "buy": 472, "common_actual_physical_delta": 0, "common_extra_physical_delta": 0, "common_op_disagreement": 472, "common_q_roots": 2012, "common_roots": 3816, "contractions": 3, "cross_target_change": 0, "delta_both_physical": 0, "delta_score2": 0, "eligible": 472, "episodes": 552, "extra_cpu_ns": 601535939, "fallback": 168, "front": 472, "frontier_nodes": 90530, "one": 0, "physical": 0, "resident": 640, "same_history": 552, "switch": 537, "terminal_visits": 0, "two": 0, "worse": 0}
- HARD-C0: {"better": 0, "bought_no_action_change": 472, "buy": 472, "common_actual_physical_delta": 0, "common_extra_physical_delta": 0, "common_op_disagreement": 472, "common_q_roots": 2012, "common_roots": 3816, "contractions": 3, "cross_target_change": 0, "delta_both_physical": 0, "delta_score2": 0, "eligible": 472, "episodes": 552, "extra_cpu_ns": 1230222286, "fallback": 168, "front": 472, "frontier_nodes": 90530, "one": 0, "physical": 0, "resident": 640, "same_history": 552, "switch": 537, "terminal_visits": 0, "two": 0, "worse": 0}
- FRONT0-C0: {"better": 4, "bought_no_action_change": 303, "buy": 532, "common_actual_physical_delta": 0, "common_extra_physical_delta": 0, "common_op_disagreement": 424, "common_q_roots": 1463, "common_roots": 2713, "contractions": 3, "cross_target_change": 3, "delta_both_physical": 3132, "delta_score2": -6, "eligible": 532, "episodes": 552, "extra_cpu_ns": 1413759780, "fallback": 180, "first_divergence": 174, "front": 532, "frontier_nodes": 102101, "one": 0, "physical": 0, "resident": 712, "same_history": 378, "switch": 591, "terminal_visits": 0, "two": 0, "worse": 7}

ADAPT buys 424 frontier requests (no extra NN at common roots), but diverges in 165/552 games and has 4866 more total physical NN evaluations across both players, with 2 improved and 6 worse outcomes. Zero marginal NN does not imply zero trajectory cost.

## Rapfi (exploratory caps only)

{"Q104": {"cpu_saving": 0.22787827459222498, "saving": 0.33810883316754725, "score": 0.4375}, "Q96": {"cpu_saving": 0.26648303005468876, "saving": 0.3666597604969043, "score": 0.453125}}
Q96-Q104 score 0.01562500 CI [0.0, 0.046875]; saving 0.02855093 CI [-0.002363951927644159, 0.0628815466776198]. No new frontier transfer claim.

## Exact validation and limits

Constructed reachable late 7x7: 480 action intervals, 3480 reply intervals, 80290 trace intervals exhaustively checked; 89 singleton root intervals. Natural exact audit eligible roots = 0, not a nonzero natural exact check. Rust 676 passed, 0 failed, 89 ignored; Python 2/2. Legacy/new parity total 160. CPU only, no native subagents. See AUDIT_REPAIRS.md.

## Next: Origin76 budget redistribution

No more same-leaf or typed-channel refits without fresh evidence. Return to original P2: equal observed mean CPU/time redistribution of saved easy-state budget into hard states. Lock old A1 legacy baseline and C0, uniform vs redistributed compute, independent timing calibration and fixed budget tolerance, paired fresh families. Enforce nonnegative dual update lambda_next=max(0,lambda+eta*(C-B)); no retrospective gate tuning, no intrinsic FEP/IIT reward. Measure whole-game trajectory resource and controller overhead, not only marginal cost. Keep P3 expert search signatures diagnostic; general MERGE, expert equivalence, and 15x15 scaling remain open.
