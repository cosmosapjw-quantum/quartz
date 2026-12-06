# Origin158 root/game evidence addendum

Date: 2026-12-06, Asia/Seoul. Read-only inspection of closed actual artifacts and
independent finite-panel arithmetic; no new scientific execution. This adds the
root/game/deployment outcomes that were explicitly pending in the preliminary
claim audit. C08 materialization and C10 restoration remain separate checks.

## Direct readback identities

| Artifact under the Origin158 run directory | SHA-256 |
|---|---|
| `learning158/ROOT_ITERATIONS158.json` | `6dc01df3f7f3af04c6d7238096ac81850a5a9e13cd13620f5c8087d13108b55f` |
| `learning158/GAME_SUMMARY158.json` | `b48fffea0e3bf00dc7b5b9221eb6967e34aa734771c8508b14a75288999d7b22` |
| `learning158/ENGINE_OBSERVATIONS158.json` | `cb9d1562fce7fdd75f9aa3ab575e5999e738d0e4263ea9eac085af0f194c2ac0` |
| `head_deploy158/SUMMARY158.json` | `40345537d66fb3161b55e7d9a5b856ccc3f1bf6d3fee40e18b103cc9a632a344` |

The accompanying `C09_ROOT_GAME_READBACK158.json` retains exact paths, bytes,
selected source values and independently recomputed signed-utility summaries.

## Realized planning depth

| Scope | Actual queries | Zero iterations / root minimum | Positive iterations | Mean iterations |
|---|---:|---:|---:|---:|
| Full-network consumers | 4968 | 1486 (29.9114%) | 3482 | 24.3702 |
| Deployed-head consumers | 6624 | 2141 (32.3219%) | 4483 | 21.0054 |
| Shared named references | 184 | 0 | 184 | exactly512 |

All zero-iteration consumer queries in this artifact have the exact
`cpu_budget_root_minimum` stop reason. Such a query performed initialization and
a root decision using a fresh or cached root value; it supplies no evidence of
tree expansion beyond the root. A cache hit need not perform a new root neural
evaluation. Tree-iteration counts and new evaluator-call counts remain distinct.
The remaining queries did perform positive native tree iterations. Therefore
neither "all consumers only initialized" nor "every query exercised multistep
planning" is supported. The actual nominal16 regime is mixed, with roughly
30%–32% root-only decisions. Head resource labels `fixed` and `cpu` concern how
the policy head was trained; both deployed root consumers use the common
nominal16 search resource.

## Actual deployed policy effect

Both resource modes have 552 nonalias paired roots and zero model-byte aliases.
Against the same184 named references, the six-family primary-horizon3 proxy
regret reductions are:

| Training resource of deployed head | CVadaptive versus uniform4 proxy regret reduction |
|---|---:|
| Fixed96 | −0.00997155469239 |
| CPU-limited | −0.00218054532327 |

Positive would mean lower candidate regret; both observed macro differences are
negative. Four family means are positive in each mode, while Hex and tictactoe
are negative; the six-family macro remains negative. The absence of byte aliases
means these are actual different-model comparisons. It does not remove finite
CPU-stop variation or make the reference an oracle.

The bridge therefore demonstrates actual model consumption, while this finite
named-root observable worsens in both training-resource modes. It cannot be
presented as a successful downstream-performance transfer from the head loss.
There is no asserted true-score error bound or terminal-strength implication.

## Native games and typed unknown outcomes

All552 scheduled native attempts are retained: 533 reached a defined terminal
outcome, 18 were stopped by the declared ply cap, and one was a native Japanese
cycle void. There are zero execution-error records. Successful process completion
does not turn censored or void games into terminal wins/losses.

The same-F-model memory/fresh **search diagnostic** has 276 attempts: 268 terminal
outcomes and eight ply-censored outcomes, no aliases and no void. Assigning every
censored outcome an arbitrary signed utility in `[-1,1]`, then preserving the
declared seed/lane/family weighting, gives the finite completion envelope

\[
[0.0513888889,\;0.1625],\qquad
\text{zero-imputed midpoint}=0.1069444444.
\]

This is a positive finite-panel signal for the existing memory/fresh search
contrast. It is not a population confidence interval, an independent trial count,
evidence that the new CV optimizer improved strength, or satisfaction of original
P2's separate evaluation-reduction/noninferiority conditions. The harness may
retain it as the declared diagnostic without assigning it to an unrelated new
candidate.

The J/F **transfer** contrast has 276 attempts: 265 terminal, ten ply-censored,
and one `go13_jp` cycle void. Twenty-four byte-alias control games are excluded
from student-improvement evidence, leaving252 nonalias attempts with241 defined
terminal outcomes, ten censorings and the void. A void has no defined terminal
utility under this contract. The mechanically computed artificial-completion
range `[-0.0610670194, 0.0809082892]` is retained only as a diagnostic; it is not a
valid defined-utility transfer-strength claim. The midpoint is not a measured
score. The existing harness guard must leave strength promotion unavailable.

## Claim boundary

The useful positive finding is narrower than the overall research goal: the
native implementation, model bridge and heterogeneous campaign executed, and
the pre-existing same-model memory-search contrast has a favorable finite-panel
completion envelope. The new adaptive CV optimizer has adverse paid-cost or
CPU-limited learning evidence and negative deployed-root macro differences. The
full-network J/F result is small and mixed, with transfer strength unresolved.
These facts support preserving useful components and selecting a next mutation;
they do not support a current effectiveness or original P2 promotion.
