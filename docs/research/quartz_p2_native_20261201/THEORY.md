# QZ-Meta: metalevel computation control for short-budget neural MCTS

Status vocabulary follows the task contract: Established, Literature-supported,
Derived, Numerically checked, Implementation-verified, Empirically supported,
Conjectural, Refuted, Unresolved, Blocked.

## 1. Metalevel decision problem

At a root state `s` the object-level search maintains a tree `T`.  The final
action is produced by the decision rule

    delta(T) = first legal immediate win, if one exists      (root_forced_win)
             = argmax_a n_a(T)                                otherwise

(`MctsEngine::best_move`, temperature 0).  The metalevel state is
`(s, T, k)` where `k` is the remaining budget.  Computational actions:

* `NN(t)`: one PUCT iteration (selection, expansion with one NN evaluation
  unless the leaf is terminal, backup).  Cost `c_NN` per NN row.
* `PROBE`: exact terminal-semantics probes (`is_winning_move`) up to depth 3.
  Cost `c_P` per probe; measured CPU cost is reported with the results.
* `STOP`: emit `delta(T)`.

Utility of stopping after a computation sequence: `E[V(s, delta(T))] - cost`,
with `V` the game value of the emitted action (against the actual opponent in
the empirical evaluation; game-theoretic in the certificates below).  This is
the rational-metareasoning objective of Russell & Wefald and of Hay, Russell,
Tolpin & Shimony (2012): pick the computation with the largest expected
utility gain net of cost; stop when no computation has positive net value.
[Literature-supported]

The original QUARTZ principle (THESIS P1: allocate and stop computation to
maximize expected decision-loss reduction per unit cost) is this objective
with the decision loss measured as simple regret of the root choice.

## 2. Zero-value computations

**Lemma 1 (decision invariance implies zero VOC).**  If every continuation of
the remaining admissible computations yields the same emitted action `a*`,
then every remaining computation has zero value for the emitted decision, and
stopping now is optimal for any positive computation cost.

*Proof.*  The stopping utility depends on the computations only through
`delta(T)`; if `delta` is constant on all reachable trees, the expected
decision value is the same for every continuation, and each continuation adds
non-negative cost.  [Derived]

**Proposition 2 (exact budget lock).**  Let `t` be the committed root visit
total, `n1` the leader's visits, `n2` the largest other count, and `R` an
upper bound on the number of further committed root visits.  If
`n1 > n2 + R`, then at every stopping time `t' in [t, t + R]` the leader's
count is at least `n1` and every other count at most `n2 + R < n1`; the
argmax, hence `delta`, is unchanged (independently of the tie-break).  By
Lemma 1 the remaining NN computations have zero decision value.  [Derived]

Remaining-visit bounds used by the implementation (`src/mcts/meta.rs`):
serial loop `R = max_visits - t`; parallel adaptive loop
`R = max_visits + n_threads - 1 - t` (each worker tests `should_stop` before
starting an iteration and has at most one iteration in flight); parallel
ticket loop `R = limit - t` (tickets bound the committed total).  The lock is
tested before each iteration, after the legacy halt test, so an A1 halt
earlier than the lock is unaffected.  [Derived; Implementation-verified:
`exact_lock_preserves_serial_quartz_decision`, 120 deterministic positions,
identical decisions, never more evaluator calls]

Relation to prior work: this is the "unreachable leader" / futile-search
pruning used in practical engines (e.g. Leela Chess Zero's smart pruning with
factor 1) and the every-prefix SAFE certificate of Origin110 (Hex7); here it
is stated for the multi-threaded QUARTZ loops and wired into the production
A1 path.  [Literature-supported / Derived]

**Proposition 3 (exact shallow certificates).**  Assume the opponent plays an
immediate win whenever one exists (true for every arm in this benchmark:
`root_forced_win = true`).  Using only `legal_moves`, `apply_move`,
`is_terminal` and `is_winning_move`:

* `Win`: an immediate win exists; it is the action `delta` itself would emit
  (same first-legal-win choice).  Remaining computations have zero value.
* `Block`: exactly one legal move leaves the opponent without an immediate
  win.  Every other move loses at once, so the unique safe move weakly
  dominates every alternative in game value.
* `Lost`: every legal move allows an immediate opponent win; the outcome is a
  loss whatever is chosen (the move minimising the number of opponent wins
  is emitted, which matters only against a fallible opponent).
* `Win3`: a safe move after which every opponent reply leaves us an immediate
  win; it wins by force (3-ply minimax over terminal semantics).

For `Win` and `Lost` the decision value of NN search is exactly zero; for
`Block` and `Win3` the certified action is game-theoretically optimal among
all actions, so no computation can improve on it.  [Derived;
Implementation-verified: `meta::tests`, `tactical` tests]

Note on scope.  `Block`, `Lost` and `Win3` are *dominance* certificates, not
*decision-preserving* transformations of A1: where A1 would emit a different
move, A1's move is (weakly) worse.  They therefore change play strength, and
their effect is separated from the pure stopping effect by ablation (arms
`L`, `C`, `C3`, `CL`, `C3L`).  They use no board pattern or game-specific
heuristic (THESIS "not claimed" list), only the generic terminal semantics
the engine already exposes; Win3 is additionally a 3-ply exact proof search
and is switched separately (task 6.2: tactical knowledge as its own ablation).

## 3. Relaxed lock (deliberative layer, not decision preserving)

`kappa_lock`: stop when `(n1 - n2) * kappa > R` with `kappa > 1` and root total
at least `m`.  Interpretation: a trailing arm is assumed to receive at most a
`1/kappa` share of the remaining PUCT budget.  This is a model assumption
about future PUCT allocation, not a certificate; its parameters may only be
chosen on the development split and its quality effect must be measured.
[Conjectural until measured]

## 4. Cost accounting

Per move the runner records logical NN requests (`evaluator_calls`), physical
NN rows (torch forward-pre-hook; process-wide Python NN cache disabled so no
cross-search reuse can leak into the metric), wall time, Rust-server CPU time
(includes certificate probes) and Python CPU time.  A certified move costs
zero NN rows and a measured number of probes.  P2's primary metric is
NN evaluations per move; CPU and wall time are the P4 engineering gate.

## 5. Separation of evaluation VOC and runtime VOC (THESIS P3 guard)

No oracle, reference search, or game outcome is consumed at runtime.  The
lock uses only the current visit counts and the budget; certificates use only
terminal semantics of the current position.  Shadow mode (`meta_cert = 8`)
records what the controller *would* have done inside unmodified A1 searches;
those records are analysis data and are never fed back into the controller.
