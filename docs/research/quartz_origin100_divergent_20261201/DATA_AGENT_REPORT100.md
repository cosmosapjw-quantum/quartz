# Origin100 handoff intake and neural readout experiment

## Directly checked evidence

Portable `verify_handoff.py` completed with exit 0: 642 payload files, including 136 and 487 original manifest matches. The parent verified the RAW ZIP hash `6e3bbd0b676bb66d7a69c7c8206f006bcef5799e511f8ba6098d23beb40fa571`. The intake script separately checked every raw file it read against RAW_MANIFEST.json.

Q03 arithmetic was independently recomputed with Fraction: 17 measured utility contrasts sum to -273/100, four unmeasured optimistic bounds sum to 187/100, and total utility is at most -43/50 for that exact rejected candidate and panel. Missing labels remain missing. Q02 contains 94 continuation cells, of which 48 are historical reuse; its four omission roots are 18, 19, 31, 61. These root identifiers are provenance and regression witnesses, not model inputs.

All 2,544 independent R124 field records were read, representing 636 actions with four field measurements each. Their means and sample standard deviations match the compact field within 5.551115123125783e-17. All 611 first-ever marks were also matched to the native event records. Equal-geometry-block field MSE is 0.01227390696275044 / 0.01239300786071642, versus empirical-pool MSE 0.38942314011129503 / 0.4973521201139054. The recorded free forecast still passes zero robust gates. These are auxiliary process observations, with no transfer of game-strength credit to the 7x7 neural lane.

## Mechanism discrimination

The 90 actual Origin97 stage-zero contexts contain zero visited root alternatives. At stage one, 57 have a paid action different from the GEOM base. In the full cumulative paired panel (911 earlier contexts plus 90 Origin97 contexts), 659 of 1,001 have such an alternative, all with labels, and exactly zero are outside the existing Origin97 readout pool. Expanding the pool to include first visited actions at stage one would duplicate existing semantics.

Existing policy97.py already implements family-cross-fit learned one-visit acquisition and paid readout. A new auxiliary first-backup predictor and prediction-error interactions were first tested inside this old pool. Three nested-family variants all bought zero visits and produced the same 29 stage-zero switches; family mean utility difference was -0.00040787981859410433. Conditional fixed-paid stage-one readout also gave the same decisions: 138 switches, signed payoff sum zero, one additional future actor call in aggregate. The auxiliary first-mark head reduced family-weighted OOF MSE from the zero predictor's 0.03222678151073889 to 0.02718284159433697. Predictive accuracy did not activate a profitable acquisition policy in that test.

## Constructive replacement

The new controller preserves GEOM's computation schedule. When GEOM continues, it returns exactly the same continuation decision and baseline move. At the final stop it ranks every currently admissible action using paid root priors, geometry, visit/return statistics and a frozen learned model. It makes zero additional evaluator calls; CPU overhead must be measured in the live arena.

Three matched arms are calibrated:

- PAID_PRIOR: utility ranker using paid prior, visits, bounds and geometry.
- PC_ADD: the same ranker plus an auxiliary first-backup mean, uncertainty, observed residual and missing-observation indicator.
- PC_JOINT: PC_ADD plus predictive mean/residual interactions with prior, entropy and tactical geometry.

The stage-zero observation indicator is zero. Predicted first returns at stage zero are labelled predictions, not observed Q. R124 supplies the experimental rationale for refreshing a one-step predictor; its coefficients and 13x13 field values are not applied as 7x7 neural labels.

An action representation phi(a) defines pair inputs phi(a)-phi(b). Thus the posterior mean is a consistent scalar utility field. Baseline-relative DIAG_LCB scores also subtract uncertainty and are not themselves antisymmetric. The terminal payoff / future actor-cost model is a family-weighted working Bayesian ridge, not an IID MCTS theorem.

## Mutation and fitting

The preliminary genetic draw reproduced its old parent and was rejected as a functional mutation before C5 freeze. That complete preliminary source, model, results and hashes remain in draft0_preliminary.

A revised acceptance criterion was fixed before the replacement CV: change both the gene sequence and effective feature/gate pair, retain at least one effective failed-parent token, and reject only unsupported HURDLE gates. From the full FIT95 + MUTATION96 pool, historical lexicase selected M3 as partner to failed MUT0. Weighted mutation using the latest 100:R10 bank produced genes [DIAG_LCB], compiled as CORE + DIAG_LCB, retaining DIAG_LCB and changing FISH to CORE. PAID_ALL and PREDCODING are explicit new operators. The first accepted replacement draw was fitted once; CV scores did not select its genotype.

Fitting merges exact paid-state duplicates before learning: 4,120 raw snapshot contexts become 4,078 unique contexts across 213 conservative D4 canonical opening families. Stage counts are 1,141 / 1,025 / 956 / 956 at 0 / 1 / 2 / 4. Q02/Q03 labels enrich these states; label conflicts would abort rather than be overwritten.

Held-out-family historical stage-zero predictions use the full safe pool, so some selected actions lack historical labels:

| Arm | Contexts | Changes | Known labels | Missing labels | Known-subset net sum |
|---|---:|---:|---:|---:|---:|
| PAID_PRIOR | 1141 | 201 | 1020 | 121 | 9.97 |
| PC_ADD | 1141 | 201 | 1020 | 121 | 9.97 |
| PC_JOINT | 1141 | 200 | 1024 | 117 | 9.98 |

These sums do not estimate whole-pool benefit. Every missing label retains its optimistic bound; a fresh full-game arena is the required decision experiment.

124 real snapshots per arm checked finite features, legal mask membership and zero evaluator-call request. A zero utility model keeps the baseline. A continuing baseline is delegated unchanged.

## Prototype interface and files

`Controller(model, seed, ctx, base_fn)`, with `base_fn(snapshot, seed, ctx) -> (go, move)`. Calling the controller with a native prefix snapshot returns the same tuple type. Model dictionary keys are PAID_PRIOR, PC_ADD, PC_JOINT.

- neural100.py: runtime controller
- fit_neural100.py: reproducible calibration and historical OOF coverage
- NN_MODELS100.json: frozen models
- NN_FIT100.json: data identities, coverage, verification and hashes
- NEURAL_MUTATION100.json: actual weighted lineage and rejection history
- TRAIN_FAMILIES100.json: 213 canonical groups to exclude from prospective families
- intake_handoff100.py and HANDOFF_INTAKE100.json: independently checked raw intake
- discriminator100.py / DISCRIMINATOR100.json: unchanged-pool dormancy diagnostic

Final model SHA256: c78299e4b9fcfe441abd44d8824b60459cd9358695c3336409dbc518347fb4af.
Runtime SHA256: 2fddaec3786caf86169387c899bd0ed0c1b1381864dc2010887d36e480ee3d22.
Fit SHA256: 6596acce5036a687dead431ac8920e5598cd51142ea8e9e71883446a59e70d40.

## Divergent routes retained

1. Paid-prior full admissible readout: implemented above.
2. Predictive coding with a refreshed one-step model: implemented, additive/joint ablation.
3. Discounted resident return memory: finite old/new statistics family, delegated to native Origin100 work.
4. Conditional joint-information gate: implemented as predictive interactions, not literal IIT Phi.
5. KL-trust random mixture: a separate bounded-risk readout candidate; not fitted here.
6. Counterfactual-cost acquisition: retain the future-own-cost target; unchanged-pool one-visit diagnostic was dormant.
7. First-return guided allocation: valid auxiliary proposal direction, conditional predictions refreshed after real observations; no free recursive closure.
8. Spatially resolved features: preserve tactical/legal arrangement instead of replacing it by entropy alone; existing geometry retained in every neural arm.

The historical-intake/prototype phase above used no new native query or game. The subsequent C5 migration and C6 integration are recorded below. Prospective full-game performance and any production decision remain parent-controlled.


## C5 migration and C6 native integration

The seven finalized implementation/model/report files were copied into the Origin100 research directory with source-byte equality. The model and runtime hashes above are unchanged. The exact calibration script intentionally writes its outputs to the run handoff_analysis directory. To reproduce the frozen fit after a restore, first place the committed NEURAL_MUTATION100.json in that output directory; the script reuses this accepted genotype and does not resample it from later weights. Then run the committed fit_neural100.py with the pinned quartz_kinetic33_env_20261126 Python. Data paths and hashes are recorded in NN_FIT100.json.

verification_neural100.py completed with exit 0 on all 12 registered fresh openings and all three checkpoints. It ran 180 actual root queries and metered 160 physical evaluator calls. Native COMPACT_GEOM and full-callback GEOM matched move, calls, cap, visits and cache receipts. Each of the three all-safe candidates matched the baseline's calls, cap, cache receipts, paid snapshots and continuation decisions at the same history. There were 81 active candidate queries and 27 proof-bypass candidate queries; the latter made zero evaluator calls and did not invoke the new controller. The reference traversed 32 callback stages across 36 contexts, so some baseline continuations were exercised as well.

Move changes relative to baseline were PAID_PRIOR 8, PC_ADD 7 and PC_JOINT 7. These are implementation observations, with no terminal continuation, game or strength credit. The 12 registered openings have no overlap with the 213 conservative D4 canonical training families. Model weights were not changed. Timing was descriptive under the current host load.

Native reference binary: quartz_origin94_frg_run_20261130/mcts_frozen93, SHA256 451900233f31b936ea6b73aed2a78d96d87a2ae271f83160a5aec9fd92406bdd, exactly PLAN100's NN reference. NEURAL_CHECK100.json records the checks and source identities; NEURAL_CHECK100.jsonl.gz preserves all receipts. The fit's existing 124-snapshot pure checks per arm remain independently replayable in fit_neural100.py.
