# Origin158 native fixed-feature training contract

Frozen prospectively at R10, before new engine queries or training. This is a
policy-head cross-entropy experiment. Full-network CE+MSE belongs to the separate
engine contract. All69 lane/initial-seed exports are used; none is selected by
outcome. Actual stored target masses, masks, features and initial weights are
immutable inputs. Every input and executable has a recorded SHA256.

## Algorithms and mathematical consumers

Use eight arms on exactly the same float64 feature/head representation:

| Arm | Per-update estimator and proposal | Refresh |
|---|---|---|
| uniform1 | one current gradient, uniform | none |
| uniform4 | four current gradients, uniform | none |
| fullbatch | complete current mean | every update |
| fresh4 | four corrected current gradients; floor-optimal current-gradient-norm proposal | every update, paid full scorer |
| stale4 | four corrected current gradients; frozen gradient-norm proposal | every32 updates |
| cv_fixed1 | snapshot mean plus one corrected current innovation; static curvature proposal | every32 updates |
| cv_adaptive1 | same estimator; static curvature proposal | age32 or scalar variance envelope above0.25 snapshot raw-q variance |
| cv_damped1 | R05 pre-draw covariance-safe beta with the same curvature proposal | every32 updates |

All actual sampling probabilities obey q_i>=0.2/N. The real-valued floor optimizer
is R04's active-set water filling. Realize it on a 2^53-cell uniform integer grid:
use at least ceil(2^53*0.2/N) cells per row, deterministically repair rounded cell
counts to sum to2^53, and use the resulting exact binary probability k_i/2^53 in
both integer-CDF sampling and correction. Record its difference and envelope cost
relative to the real-valued optimum. This finite-grid realization is not claimed
to be the exact discrete optimum. The conditional expectation theorem uses ideal
fresh uniform grid draws; the deterministic seeded stream is an executable
pseudorandom approximation, not a proof of independent randomness. Gradient-norm
scores use ||g_i||, while curvature
scores use L_i=nu_i||h_i||²/2 (zero for single-action rows). Objective row weights
are1/N. Proposal calculation, normalization, cache construction, dense updates,
displacement and beta calculation are paid. Reuse steps execute no full current
population scorer. Snapshot mean/probabilities belong to the same parameter.
At a CV refresh, use the paid complete mean directly and evaluate zero additional
selected gradients. Reuse masks/targets/features are fixed identities.

The damped arm uses beta=(1-sqrt(U/Vs))_+, or0 for Vs=0, computed before the draw;
its cached snapshot variance uses the actual fixed proposal. Its raw-q comparator
in the theorem is distinct from the uniform experimental arms. The adaptive
arm's U=D² sum_i L_i²/(N²q_i) uses computed Frobenius displacement. This finite
float64 implementation is checked numerically; it is not an outward-rounded
variance certificate. Record the actual U, Vs, beta, age and refresh cause.

Use SGD step eta=min(0.08,1/Lmean) when Lmean>0, otherwise0.08. This choice depends
only on frozen geometry. No ridge or value-head update is included. All arms run
96 updates in the fixed-update experiment. Random uniforms are deterministic
SplitMix64 variates indexed by initial seed, global step and slot; skipping a
refresh draw never shifts subsequent steps. A common index stream supports paired
comparisons but does not turn seeds or lanes into independent statistical trials.

## Timing and equal-resource panel

Run three serial, counterbalanced windows over all69 inputs and all eight arms.
No other Origin158 scientific workload overlaps these windows. Keep complete
unrelated-user process noninterference. An invocation starts a native executable,
reads its binary input, constructs data/proposals/caches, trains, and writes the
final head and trace. The driver measures waited-child whole-process CPU and
wall, including loading and output; native phase timers are nested diagnostics.
Driver preparation, immutable feature export, compilation and independent audit
costs are separately reported and included in an explicitly named end-to-end
campaign total. They are not silently subtracted from the native comparison.

Before any CPU-limited outcome is evaluated, calibrate each input's budget from
the three uniform4 fixed-update invocation CPU values:
B=max(0.02 seconds,median(uniform4 whole CPU)). This is a resource calibration,
not validation/test selection. In the separate CPU-limited experiment, stop
before starting the next update when the native process clock exceeds B; impose
an update cap4096. Input/setup time is included in that native clock. Final
serialization and the finishing atomic update can exceed B; report requested B,
internal elapsed, actual child CPU, update count, overshoot and cap reason. The
actual whole child CPU, not B, is the comparison resource. Fixed-update and
CPU-limited measurements have different estimand/event identities.

## Independent validation and observables

Keep final heads and lossless per-step traces (sample indices, actual q, refresh
causes, operation counts, parameters/updates sufficient for replay). The native
loop does not evaluate test/calibration losses. An independent NumPy evaluator
uses immutable reference Q and final weights afterward. Report train CE,
calibration CE and final test CE; no test-based step, alpha, q or arm choice.
Primary method is cv_adaptive1 versus uniform4; all other arms are diagnostic
controls. The fixed-update primary quantities are whole-CPU ratio and test-CE
difference. The CPU-limited primary is test-CE difference with actual CPU ratio,
so requested-budget equality is never claimed to imply exact consumed equality.
Within each lane average three seeds; within each family average its lanes;
then average the six family summaries equally. All lane/seed cells remain visible.

Implementation controls compare masked actual-mass gradients to independent
finite-difference/NumPy forms, enumerate conditional estimator means/covariances,
exercise full support, target cancellation, one-action and zero-mass rows,
parameter-shift gauge invariance, refresh fusion, pre-draw beta, RNG indexing,
and deliberately changed cache identity. Preserve failed attempts and fixes.
Check a source-bound replay for all distinct input/arm trajectories, compare
constant-norm operation counts with actual calls, and quantify numerical errors.
These checks are separate from timing; no audit scorer is hidden in reuse cost.

## Promotion and failure boundaries

An implementation failure blocks scientific interpretation of its affected
consumer. Fixed-update speed alone earns no learning or playing-strength credit.
Any positive finite-panel result is an empirical result under this objective,
geometry, step count and CPU protocol. A nonpositive result retains useful exact
identities and failure decomposition. Original Gomoku7 P2 remains unpromoted.
