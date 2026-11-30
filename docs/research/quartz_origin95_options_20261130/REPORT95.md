# Origin95: resource-priced finite search options

Branch research/quartz-origin95-options-20261130, parent 242a9ce3d094dcfb29e0c9a2c054c6393917fb03.
Actual initial engine and evaluator unchanged. Original mission/history audited
from 15f3a198, 3bcaa435 and 7241ad0c. See INTAKE and R10.

## Scientific outcome
Nested safe candidate retention with exact conditional laws has nonnegative gross
information value by conditional Jensen/tower; priced gain can be negative. The
finite option controller chooses a committed horizon among 0,1,2,4 and selects
among observed safe candidates; neither fitted posterior accuracy nor unrestricted
MCTS optimality follows from that theorem. Theory checks: 3584 tower partitions,
1296 exact fractional hurdle cases and XOR joint-information example. Literature
and FEP/IIT analogies remain scoped, not literal mechanistic equivalence.

Development reused 967 roots/153 families, with 492 missing safe-prior labels
recovered by 32969 actual evaluator calls. Eight base phenotypes and four real
weighted mutations tested by nested grouped CV. O02 selected before arena.
Fresh 24 NN opening families x three checkpoints x both seats, 12 Rapfi opening
families x both seats. 1512 NN terminal games, 84 Rapfi terminal games and 48
inherited-state diagnostic continuations: 1644 games, 11860 moves, 224578 physical
calls, including controls. Smoke: 390 calls. Total new metered physical calls
257937 including fill, smoke and arena. Different evaluator work units cannot
be equated to common FLOP.

NN O02/OPTIONS score .895833, calls/move .53691; COMPACT_GEOM .888889 and .30612.
Paired signed priced gain .00660, 95% family bootstrap [-.00903,.03507].
M3 score .895833, calls/move .328889, net vs O02 +.00639 [.00361,.00951],
38.744% fewer calls/move [28.105%,46.44%] and 29.723% lower CPU/move.
M3 vs GEOM net .01299 [-.00146,.04125]; it is not yet an incumbent replacement.
GEOM vs SAFE_PRIOR0 score delta .08333 [.03472,.13889], priced net .17208
[.07556,.28306]; clear panel-specific evidence beyond the cheap safe prior.
Rapfi OPTIONS .45833 vs Q64 .41667; calls/move 39.52941 vs 37.80727;
net +.05375 [-.13509,.32550]. Q64 retained.
On 12 inherited discordant roots with GEOM continuation, all payoff values match;
with B32 continuation GEOM better on 6, equal on 6; these are selected roots and
policy-relative outcomes, not optimal-play regret or independent holdout.
No P2 claim, production promotion, whole-repository test, literal FEP/IIT model,
or native-subagent review. All recorded C9 checks are same-context.

## MathHarness
Old94 ARENA results consumed once, grouped CV credit computed on all tested
phenotypes, provisional base weighting used for actual four mutations, final
within-stage credit replaces provisional credit, fresh C7 outcome applied once.
R1-C2 weight snapshots reconstructed after the user's stage-wise requirement,
not falsely claimed as contemporaneous. C3-C10 publication hooks preserve actual
stage state, numerically updating only with new admissible contrasts. Rapfi
policy distribution kept separate. C9 replayed all 18 preceding weight snapshots,
four exact mutations, ten fresh token contrasts, 1116 NN live traces/1549 paid
snapshots and 186 Rapfi gate decisions. Final ledger is the next-cycle authority.
See MATHHARNESS_CONTINUATION.md and NEXT95.md.

## Disposition
Both requested tracks completed within scoped experiments. New controller is
runnable, not production-promoted. Priority is the low-overhead native short
option path, followed by independent matched arena, rather than expanding the
architecture or merely adding a new controller theory. Preserve source/locks,
raw shards and stage publication receipts. Bundle is incremental relative to
the verified parent and is not a standalone full repository archive.
