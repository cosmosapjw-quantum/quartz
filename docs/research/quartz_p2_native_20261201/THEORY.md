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

How much can the lock save?  Suppose that from the start the leader
receives a fraction `f > 1/2` of the root visits and the runner-up the
rest of the contested visits, so after `t` visits `n1 - n2 ~ (2f - 1) t`,
while `R = N - t` for a cap `N`.  The lock fires at `t* = N / (2f)`, a
saving of `1 - 1/(2f)` of the budget: 0 for `f -> 1/2`, 22% for `f = 0.64`,
50% only when the leader takes every visit.  Virtual loss in the parallel
A1 loop pushes in-flight visits away from the leader, i.e. towards
`f = 1/2`, which is the likely reason the same lock saves 22% in the serial
configuration and about 1% in A1's 4-thread configuration (RESULTS.md
section 2; leader shares were not logged, so this explanation is not
measured directly).  [Derived under the constant-share idealisation;
consistent with the measurements.]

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

## 6. Decided-leaf certificates inside the tree (mutation M1)

The root certificates of Proposition 3 act once per decision.  The same
blindness exists below the root: a leaf at depth 1-3 where the side to move
has an immediate win, or where every move concedes one, is evaluated by the
(near-uniform) NN like any other leaf.  M1 replaces those evaluations by
exact values.

**Proposition 4 (exact decided-leaf values).**  Let `s` be a non-terminal
leaf with player `p` to move.  (a) If `p` has a legal move `m` with
`is_winning_move(s, m)`, the game value of `s` for `p` is `+1`.  (b) If no
such move exists and every legal move `m` leaves the opponent a legal move
`m'` with `is_winning_move(apply(s, m), m')`, the game value of `s` for `p`
is `-1` (forced loss in two plies).  Both statements are game-theoretic
(they do not assume a fallible opponent).  [Derived]

Implementation (`meta_cert` bit 16): `TranspositionTable::set_decided_leaf`
is set when the engine is built; `prepare_edge_slots` (expansion) asks
`meta::decided_value(state)` for every new child and, when it returns a
value, creates the child as a terminal node with that value, so selection
and backup treat it exactly like a terminal state and no NN request is
issued for it.  Draw-by-full-board and states with an early exit return
`None` (no claim).  Unit tests: `decided_value_cases` (value table) and
`internal_certificates_make_search_block` (with a uniform evaluator the
plain search picks a losing move in a must-block position after 65 calls,
the M1 search blocks after 21).  [Implementation-verified]

Relation to prior work: MCTS-Solver (Winands, Björnsson and Saito,
Computers and Games 2008, LNCS 5131, 25-36) marks proven wins and losses in
the tree and propagates them with minimax-style backups.  M1 is the shallow
end of that idea: it proves values only at newly created leaves, from
one-ply terminal semantics, and lets the ordinary averaging backup carry
them; it adds no solver backup.  [Literature-supported]

Scope.  M1 changes the backed-up values of the tree, so it is a strength
intervention like Proposition 3, not a decision-preserving one, and its
effect on cost is indirect: a decided child costs zero NN calls, but the
search may spend the saved visits elsewhere up to the same cap.  Its
empirical effect is in `RESULTS.md` section 7: on the NN7 development
split `I@64` scores 0.981 against A1 at 0.722 of its NN evaluations
(exploratory, not pre-registered).

## 7. Why probe first: the certificate gate as a satisficing-search order

Treat "the decision is settled" as an all-or-none goal.  Two kinds of
computation can settle it: the exact probe suite (Win, Lost, Block, Win3) and
NN search.  The probe suite settles the decision with probability `p_P`
(the fraction of positions that carry a certificate) at cost `c_P`; NN
search never settles it exactly at any budget, it only reduces expected
decision loss.  For satisficing search over alternative methods, Simon and
Kadane (Artificial Intelligence 6:235-247, 1975) show that methods should be
tried in decreasing order of success probability per unit cost.  With the
measured `p_P` of about 0.4 of A1's searched positions (RESULTS.md section 3)
and `c_P` of a few percent of one NN evaluation (section 10), the probe suite
dominates every NN iteration in that order, so it goes first; when it
fails, the remaining problem is the ordinary NN-search budget question.
[Literature-supported for the ordering rule; Derived for its application,
under the idealisation that NN search has no exact settling event.]

The same idealisation marks the limit of the result: the gate is valuable
when certificates are frequent and the evaluator misses them.  With an
evaluator that already ranks the certified move first, the probe still
saves the NN calls of a settled decision, but no longer changes the move,
so its benefit shrinks to the stopping part (Lemma 1).  The transfer study
(RESULTS.md section 9) measures where a better evaluator sits between the
two: with EXIT1, which ranks most certified moves first, the strength gain
vanished (score 0.490 against A1) and the saving stayed at 31% of A1's NN
calls, as this argument predicts.  [Empirically supported, exploratory]

Decided leaves (Proposition 4) are not limited in the same way: a proven
win or loss below the root replaces a value-head estimate inside the
backed-up averages, so it can change the root choice even when the prior
already ranks the root tactic first, and a decided leaf is never sent to
the evaluator.  With EXIT1, adding them to the root gate and the lock
raised the score against A1 from 0.490 to 0.549 at 0.601 of A1's NN calls
(exploratory), and the pre-registered held-out test gave 0.553 at 0.484
(RESULTS.md sections 9 and 9b).  [Mechanism Derived; effect Empirically
supported, one evaluator]

## 8. Controller architecture as implemented

One request to the gomoku7 `search_nn` handler, with the per-request flags
`meta_cert` (bits: 1 certificate, 2 Win3, 4 exact lock, 8 shadow, 16
decided leaves), `meta_kappa`, `meta_kappa_min`:

```
request (board, player, A1 configuration + meta flags)
  -> meta_root_certificate: exact probes on terminal semantics (CPU only)
       certificate acts (bit 1, Win3 also needs bit 2)
         -> reply: best move, policy one-hot, 0 iterations, 0 NN calls,
            stop_reason MetaCert(kind)
       otherwise (or shadow, bit 8: record only)
         -> MctsEngine with the unchanged A1 configuration
              expansion: decided_value(child) when bit 16 is set
                         -> terminal child with exact value, no NN request
              each iteration: legacy halt test, then exact lock test (bit 4)
              readout: first legal immediate win, else argmax of visits
reply.realized_budget.meta: flags, certificate or shadow_certificate,
                            first_exact_lock, lock_stopped, kappa fields
```

Nothing in this path reads an oracle, a reference search, a game outcome or
any learned VOC estimate; every decision of the controller is a theorem
about the current position or tree (Lemma 1, Props. 2-4); the relaxed
kappa-lock of section 3 is the exception and is off in every reported arm.
The evaluation
side (shadow records, counterfactual cost, head-to-head games) only reads
the telemetry.  [Implementation-verified: `src/mcts_server.rs`,
`src/mcts/meta.rs`, `src/mcts/policy/tactical.rs`, `src/mcts/mod.rs`,
`src/mcts/expand.rs`, `src/mcts/tt.rs`]
