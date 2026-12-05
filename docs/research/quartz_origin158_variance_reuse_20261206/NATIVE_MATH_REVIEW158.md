# Independent formula-to-native-source review

Date: 2026-12-06, Asia/Seoul. Reviewer: theory158, separate from native producer
root. Method: source inspection and independent mathematical substitution. No
native build, new training, game or primary timing run was performed here.

Reviewed Rust source: `../root/native_head158/src/main.rs`, SHA-256
`baf40e3eee439c5c76ea604243d9e43be8f6f10fc21dfd043ef8fc3cccc36db7`.
Initial driver reviewed: `../root/head158.py`, SHA-256
`c884ffb1dfa64fe8b97dc0171647880edc56c7987eae0d7274b22c8b892ea13e`.
Narrow amended driver reviewed: SHA-256
`9242dc0d360268f599b3acbc0bee564a50a9f8ead9ddf2036133e0cdde31e0f5`.

## Mathematical disposition

The inspected native formulas agree with the stated finite fixed-feature
policy-head contracts. Implementation verification remains the producer's
following compile, controls and independent trace replay.

| Source component | Checked relation | Disposition |
|---|---|---|
| `load`, `probs`, `coefficients`, `add_outer` | Nonnegative legal targets; actual mass; `g_i=(nu_i*p_i-y_i)h_i^T`; exact legal-index softmax | Aligned; single-action Lipschitz bound is zero |
| `waterfill`, `digital`, `Proposal::select` | Real floor optimizer followed by integer counts summing to2^53; exact floor ceiling for epsilon1/5; half-open integer CDF | Aligned; actual `q=k/2^53` is both sampled and divided into gradients |
| Main raw estimators | Selected outer product scaled by `1/(m*N*q_i)` | Aligned for m1/m4; fresh scoring's selected probabilities reuse the current paid forward |
| Snapshot `mean`, `raw_variance` | `sum_i ||g_i||^2/(N^2*q_i)-||mu||^2` under the same fixed proposal | Aligned in exact real arithmetic; negative cancellation is guarded/clamped within recorded allowance |
| CV reuse and damping | Initialize `beta*mu`; selected coefficient `nu*(p_t-beta*p_s)-(1-beta)*y` | Aligned, including the noncancelled target term below beta one |
| Curvature envelope | `U=||theta-theta_s||^2*sum_i L_i^2/(N^2*q_i)` | Aligned finite implementation; no outward rounding guarantee |
| Refresh decisions | Initial, age32 or adaptive pre-draw envelope threshold | Aligned; no current selected gradient is used to select its own coefficient/proposal |
| Fused refresh | Copy paid population mean; selected-index loop is bypassed | Zero additional selected gradients by source control flow; actual counters are later runtime evidence |
| Random stream | Integer SplitMix64 output indexed by initial seed/global step/slot | Skipping fused draws preserves later addresses; deterministic streams do not themselves prove iid randomness |
| CPU boundary | Check process CPU before beginning the next atomic update | Predictable stopping; setup is included and final update/output can exceed requested budget |
| Reuse population work | CV reuse calls `probs` only for selected rows | No hidden full-population scorer in the inspected reuse branch |

The variance and damping conclusions remain scoped to ideal current-gradient
arithmetic with valid envelope inputs. Measured binary64 deviations and the
snapshot variance cancellation allowance must be interpreted as finite
numerical controls, not exact stochastic certificates.

## Findings and narrow resolutions

1. The initial driver retained the expected binary-input identity in its
   receipt without rehashing that file immediately before launch. The amended
   `invoke` now asserts actual SHA equality before starting the child. That
   driver hash cost remains outside the native child comparator and inside
   campaign accounting. The native embedded id is a provenance field, not a
   native content-hash calculation. Runtime changed-input controls are still
   the producer's following verification step.

2. Head exports use J targets for training and the named128 reference for
   calibration/test. The initial broad `loss_scope` wording obscured that
   distinction. The amended driver labels it explicitly; the actual primary
   test comparison and equations were already correct.

No remaining formula-level blocker was found in this focused source scope.
This review does not cover external engine play, the entire publication system,
or arbitrary future source changes. Preserve these exact identities or attach
a narrow amendment receipt after a material implementation change.
