# Origin90 design
Outcome: executable occupancy-labelled selective computation and optional compact native GEOM, tested with frozen identical evaluators.

Alternatives: (1) port all stage4 logic now, with a large semantic surface; (2) remove unused receipt construction while keeping exact early and stage4 decisions; (3) train more off-policy root gates. Choose (2) for engineering and replace (3) with actual occupied-root GEOM continuation labels. (1) stays deferred unless profiling demonstrates a concrete need. These implementation choices are the researcher's calls within the user's authorized cycle.

Frozen controls: Python GEOM, full native GEOM, compact native GEOM, KX5, frozen FULL_G, same-checkpoint B32. Learned rescue motifs: joint posterior/cost, epistemic exploration ablation, geometry/Fisher context and retained failed motifs via actual MathHarness mutation. No retraining of evaluator weights.

Acceptance: compact/full exact per-root decisions, paths/cache digest and physical NN on audit sample and complete matched games; measure process CPU, wall and response bytes. Scientific model is frozen before fresh TEST/ARENA; report paired opening-family uncertainty and costs. A no-trigger learner is an observed result; never force activation to manufacture improvement.

Actual implementation plan and exact checks are finalized in R09/R10 after constructive derivation and source survey. C5 follows those stages.
