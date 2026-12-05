# Independent R06 geometry/training/export source review

Date: 2026-12-06, Asia/Seoul. Reviewer: theory158. Scope: source-level comparison
against frozen R06 and the fixed-head export contract. No new model fit, engine
query or game was executed by this review.

Initially reviewed `../engines/research158.py` SHA-256
`85caf55c85eb15de9724e0b25402bd3ffec189c6180fe673ed1a874e7504073f`.
Amended source reviewed SHA-256
`ffb6f857ca24fc6411231f91ec6d4a404fa7126cd2f941271be25fba9f918a42`.
Reviewed `../engines/fit158.py` SHA-256
`a4f2b3c783e4f7247fc5bf2e30f4c1fce27c22754a63c38f3fae074f421725c0`.

## Accepted formula/code relationships

`normalized_tensors` aggregates typed aliases into policy classes in float64,
normalizes there and casts once to float32. It preserves actual stored masses
in the normalization ledger. `mixed_data` mixes actual stored endpoint policy
and value tensors in float64, casts once and performs no additional nonlinear
renormalization. Alpha zero clones the exact F tensors.

`initial_gradient` computes masked policy CE plus value MSE with coefficient one
for each, at one common initial network. Six parameter blocks are flattened in
the same network order for every teacher; inner products and seedwise geometry
use float64. `safe_alpha` implements the per-seed quadratic interval and its
pooled projected vertex, including zero directions. Only calibration gradients
select the common lane coefficient; later training/test outcomes are not read
by the selector.

The actual stored-J guard recomputes each seed's full-network initial gradient
and compares its discrepancy against F using the fixed tolerance. The affine
gradient residual is retained. This is a finite numerical guard; it is not an
outward theorem for all later full-network parameters.

`actual_fit` performs48 ordinary full-network SGD updates at step0.08, retains
the original six pre-update gradient blocks, and returns the fixed final48
model. It neither applies the fixed-head certificate to hidden adaptation nor
selects a later checkpoint by heldout loss.

The source delegates its actual training objective to inherited
`loss_parts(...,lam=0)`. The supplied source version was read and has the same
CE+MSE objective, with a zero-weight diagnostic hinge. The current live helper
SHA remains the producer plan's authority. A newly added narrow control
compares `initial_gradient` with backward through that actual imported training
objective on the existing synthetic fixture. Its code is present; its runtime
result must come from the producer's actual controls receipt.

`export_head_inputs` loads the common initial model, freezes its actual
float32 ReLU features, casts to float64, appends the unit bias coordinate, and
exports policy weight/bias in the matching matrix layout. Training Q is J;
calibration/test Q is the named fresh128 reference. Actual masses and immutable
source/array identities are recorded. This is a separate policy-head CE study;
its float64 logits need not be bit-identical to the float32 full-network path.

## Finding and resolution before source freeze

The initial selector loop could execute ten joint gradient attempts, including
the terminal F fallback, and perform a discarded ninth halving. That exceeded
the frozen R06 limit of nine J attempts and eight halvings. The amended source
uses `range(9)`, halves only when attempt<8, and then takes the exact F byte
fallback with the already recorded actual F gradients. Its separate terminal
ledger records zero new joint gradient evaluations. Thus up to27 seedwise J
gradient evaluations remain the actual maximum. A nominal initial alpha zero
still receives its ordinary independently recomputed J check.

The corrected source matches the stated coefficient/guard accounting. No
remaining formula-level blocker was identified in these named functions.
Compilation/import controls, saved-array replay and actual new experiments
remain distinct runtime evidence owned by the producer.
