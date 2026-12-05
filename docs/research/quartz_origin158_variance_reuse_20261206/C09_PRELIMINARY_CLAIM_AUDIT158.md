# Preliminary Origin158 claim/evidence inspection

Date: 2026-12-06, Asia/Seoul. This read-only inspection occurred after the exclusive
head-timing window ended. It recomputed summary arithmetic and inspected recorded
work counters; it ran no new training, search or game. Full C09 judgment remains
pending root decisions, games, deployment, harness materialization and restoration.

## Directly inspected sources

| Artifact | SHA-256 | Bytes |
|---|---|---:|
| `HEAD_ANALYSIS158.json` | `58e5cfcedfb86a0d081f9e1857fc2cea0f8f33f375d2d056d6549ebacf68320d` | 12515248 |
| `HEAD_REPLAY158.json` | `eba12f10005dfc845b9c882ebd2e9c737168b4403b82036edfbe2fc986eb2b7c` | 256236 |
| `learning158/FIT_SUMMARY158.json` | `fbd381f2e1cd9851a8a01861afb8e6f833153f57478a09ed9a1f336363c05680` | 975195 |

Exact paths, source metadata, selected recorded values and independently
recomputed aggregates are retained in `C09_PRELIMINARY_READBACK158.json`.
Root reported publication at P06 HEAD
`6435ce51dbd5e0f6dc5b5f031a1f38b2e6f9c411`; source SHA identities above are the
direct readback evidence. The two read-only remote commands finished; a shell
warning concerned a stale working directory, while every data path was absolute.

## Primary fixed-feature head result

Positive CE gain means the uniform4 test CE minus candidate test CE, against the
named128 reference. The aggregation gives equal weight to each of six families,
with equal lanes inside family. Fixed96 and the CPU-stop-threshold contract are
different estimands and must remain separate.

| Resource contract, CVadaptive versus uniform4 | Whole-child CPU saving | Test CE gain, nats/root | Relative CE gain |
|---|---:|---:|---:|
| Fixed96 | −29.9805639% | +0.0005954920113 | +0.0509918002% |
| Same declared CPU threshold, cap4096, actual overshoot retained | +1.0500907% | −0.0073593468179 | −0.2645520750% |

The fixed96 CPU ratio is `1.299805639`, so the negative saving means more CPU.
All six family-level fixed96 CPU savings are negative. Fixed96 CE has three
positive and three negative family means; 12 lanes improve and 11 worsen.
The small positive family macro includes a tictactoe gain `0.0057525624`, while
chess, Go and Gomoku family means are negative. The CPU-limited CE contrast has
9 positive and 14 negative lane means.

The CPU-limited experiment uses a common prospective stopping threshold, with
atomic completion/serialization overrun and an update cap. It is not an assertion
of identical realized CPU time. Neither row establishes improved accuracy at an
equal realized cost, nor noninferiority, population generalization, or a terminal
game-strength effect.

## Concrete paid-work diagnosis

For every inspected CV observation, the recorded counters satisfy

\[
N_{\rm head\ forwards}=T+(n-1)R=T+31R,
\]

where `T` is actual updates, `R` is paid refreshes, and `n=32`. A refresh performs
32 population head forwards and fuses its update; a nonrefresh update performs
one selected head forward. The inspection found zero violations for the three
CV arms in either resource mode.

Uniform4 uses 384 head forwards at 96 updates. Therefore a CV arm can use fewer
head forwards at that update count only when `R <= 9`. Across all 207 fixed96
timing rows, adaptive refreshes range from **4 to 36**, mean `18.5652174`;
59 of the 69 distinct input/seed trajectories, repeated across three timing
windows, exceed uniform4's 384 forwards. The mean recorded adaptive count is
`671.5217391`. The timing repeats are not 207 independent learning trajectories.

The preregistered diagnostic `cv_fixed1` has three refreshes and 189 head forwards,
an exact `50.78125%` reduction from 384 within this head-only work counter.
Its measured fixed96 CPU saving is only `1.5794849%`, and its CPU-limited CE gain
is negative (`−0.0011236335`). It is not the prospectively selected primary arm.
These facts support retaining the paid-refresh mechanism for a subsequent
cost-aware construction; they do not authorize retrospective winner selection.

Head forwards here operate on already-exported fixed features. They are not the
original P2 MCTS neural-network evaluations. The counter identity and its
reduction therefore cannot satisfy the original Gomoku7 evaluation-reduction
target or its separate preregistered noninferiority condition.

## Full-network J/F training result

The 207 completed fits include 69 J/F comparisons. Independent recomputation of
`(F_test_loss - J_test_loss) / F_test_loss`, then seed/lane/family aggregation,
gave maximum arithmetic discrepancy **0.0** from the stored paired values.

The six-family mean is `0.0002831605030186004` as a fraction, equivalently
**+0.0283160503%**. There are 8 positive, 13 negative and 2 zero lane means, and
6 of 69 paired models are byte aliases. Three family means are positive and
three negative. Thus the result is a small mixed finite-panel observation.
The M/F diagnostic mean is `+0.0075534833%`, with 9 positive and 14 negative
lane means. Neither diagnostic establishes a robust cross-game training gain.

R06 concerns the calibration gradient geometry at the common initial network,
including actual stored target masses and the numerical guard. It does not
guarantee the sign of a 48-step full-network heldout loss difference. The mixed
training results do not contradict the scoped R06 derivation, and they cannot
be used to strengthen its conclusion after observation.

## Implementation evidence and remaining boundary

The source-bound replay artifact reports 552 groups, 3,312 invocation endpoints,
and 628,400 unique prefix steps. Its maximum weight discrepancy is
`5.773159728050814e-15`; the recorded status is `implementation_verified`.
The reported numerical replay supports formula-to-implementation agreement for
these actual finite trajectories. It is not an outward floating-point proof,
new independent replication, or performance improvement.

At this checkpoint, the supported conclusion is: the intended current-gradient
CV computation runs, skips population work between refreshes, and matches the
independent trace replay; the primary adaptive policy has not demonstrated the
requested matched-resource performance improvement. Signed adverse results must
enter their proper harness contexts. Root/strength, actual deployment, C08
materialization, and C10 backup-only checks remain separate pending evidence.
