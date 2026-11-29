# Origin90 implementation plan
Goal: compact native receipt plus occupancy-labelled selective computation, tied to real-game payoff/cost.
Architecture: preserve frozen engine/control while changing output-only construction; collect complete baseline occupancy and paired terminal continuations; fit a small Bayesian rescue layer. Tech: Rust/Python3, existing Torch CPU evaluators, original MathHarness operators. Spec: DESIGN90.md, CONTRACT90.md, THEORY90.md.

- C1: bind original frozen binary/model and baseline; read actual host resource headroom.
- C2: map k47_nn.rs output construction; frozen geom89.rs/coeff unchanged; label contract to selector functions.
- C3: preserve integer cost arithmetic; use stable shifted log partition and family-weighted generalized posterior.
- C4: freeze DAG/plan, data splits and resource budget; no new paid compute.
- C5: native worker owns k47_nn.rs and native test artifacts; harness worker owns history90/policy90/fit90; parent owns bridges/collection/arena/audit and stage publication. No conflicting writes.
- C6: old-binary compact request red; new-binary green, actual NN/fallback/proof parity; smoke actual data and integer telescope.
- C7: TRAIN/CAL run, freeze model, untouched TEST/ARENA; all NN counters actual and same evaluator on both sides.
- C8: matched costs/score, exact telescope residuals, call/receipt parity, numerical/label acquisition sensitivity.
- C9: one fresh independent read-only review of changed implementation and scientific claims; repair concrete findings and recheck affected scope.
- C10: result/next actions, final source/data locks, remote equality and verified bundle cleanup.

Review focus: same move with extra computation; fallback-stage response completeness; proof branch compaction; own versus opponent cost perspective; no test leakage; model conditions versus population guarantees. Existing stage commits are requested publication, not main merge.
