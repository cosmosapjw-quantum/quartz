# Origin77 historical drift watchdog (2026-11-29)
Source identity:
- Initial 15f3a198, docs/QUARTZ_THEORY.md: root scoring, uncertainty-adaptive stopping and thread allocation from observable statistics; fixed constants, no learned/user-tuned parameters.
- 3bcaa435, docs/legacy/mcts_study/tai-omoknuni-prd.md: TAI-MCTS, thermodynamics/active inference; target 30–50% fewer simulations at equal strength (historical aspirational target).
- 7241ad0c, docs/THESIS.md: P1 expected simple-regret reduction per compute cost; P2 >=30% physical NN-evaluation-per-move reduction at noninferior quality against exact A1_legacy_base; P3 human signatures are emergent, not reward targets; P4 CPU viability.
- Immutable parent 2a6c5f8ce348d1f7dd658462faeec12f436241e4 (Origin76 C07). No Origin76 holdout read or modified.

Preserved: same trained evaluator on both sides, proof-safe root, search-state statistical observables, explicit physical evaluation and time accounting, cost/strength contrast rather than proxy optimization alone. Retain all 28 archived genomes, including weak ones; actual MathHarness lexicase/cross/mutate used for two revival candidates from an eight-parent subset. No protected kernel edits, no externally trained reward model, no human-signature reward.

Drift risks: adaptive cap and rank quantiles are proxy policies, not a derivation of expected simple regret reduction per unit compute. FEP-inspired surprise and IIT-inspired nonadditive combinations are analogies, not variational expected free energy or IIT Phi. Evolved features, price constants and cap ranges are tuned design choices, not a demonstrated zero-tunable theory. B32 includes proof prepass; U8 is a Quartz control, not A1. Four-in-row on 7x7 is a restricted development domain; a 15x15/Rapfi transfer is untested. Per-move CPU savings may disappear per game. No equal-time or P2 claim admitted. No production change, no main merge.

Decision: retain PARENT, ADD and both revival children as exploratory candidates; retain AND/OR/XOR as negative-control evidence, not as preferred production algorithms. Refocus on action-sensitive counterfactual simple-regret benefit and compute cost before a new mutation generation; avoid maximizing novelty or information alone.
