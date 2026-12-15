# R05 · Constructive derivation of the deadline rule (attempt 1)

Inputs: R03 (`assumptions.md`), R04 (`candidates.jsonl`). Notation of R03 §1. Every time is an
integer number of nanoseconds on the server's monotonic clock; differences saturate at 0.

## 1. Model

A request has budget `B`. The server passes decision points `t = 0, 1, 2, …`. At `t` it knows
`F_t` (R03 §5): the elapsed time `d_t`, all costs observed so far in this and earlier requests,
the load state sampled so far, and static properties of the position. Steps `t < t₀` form the
**first stage** (stage-0 GPU prefetch and the minimum of block 0); they always run. At an
**optional** decision point `t ≥ t₀` the controller either stops or runs one step (one guarded
simulation, a block of simulations, or a GPU call) whose cost `C_t ≥ 0` is not yet known. After
stopping at `τ` the server spends the **terminal** cost `Q` (final selection and whatever lies
between the search and the clock that defines the target). The latency is `L = d_τ + Q`.

The reserve `r` is fixed per request at `t₀` from `F_{t₀}` (for P_compat the terminal part inside
the search clock is the final selection; for P8 it is `Q` of R03 plus the request-scope
bookkeeping). The slack at `t` is `s_t = (B − d_t − r)⁺`.

## 2. Proposition 1 (per-request risk ledger)

Let `β_t` be `F_t`-measurable with values in `[0, 1]` and let the controller run an optional step
at `t` only if

    ρ_t + β_t ≤ A,   ρ_t = Σ_{k < t, k optional and run} β_k,   A = α − α₀ − α_R.

Assume

1. (step bound) `Pr(C_t > s_t | F_t) ≤ β_t` almost surely at every optional step that is run;
2. (terminal bound) `Pr(Q > r | F_τ) ≤ α_R` almost surely;
3. (first stage) `Pr(d_{t₀} > B − r) ≤ α₀`.

Then `Pr(L > B) ≤ α`.

*Proof.* If `d_{t₀} ≤ B − r`, every run optional step has `C_t ≤ s_t` and `Q ≤ r`, then by
induction `d_t ≤ B − r` at every decision point (each run step keeps `d_{t+1} = d_t + C_t ≤ B − r`),
so `L = d_τ + Q ≤ B`. Hence

    {L > B} ⊂ {d_{t₀} > B − r} ∪ ⋃_t {t optional, run, C_t > s_t} ∪ {Q > r}.

By the union bound and the tower property, with `1{t run}` being `F_t`-measurable,

    Pr(⋃_t {t run, C_t > s_t}) ≤ E Σ_t 1{t run} Pr(C_t > s_t | F_t) ≤ E Σ_t 1{t run} β_t ≤ A,

because the rule keeps `Σ_{t run} β_t ≤ A` on every path. Adding `α₀` and `α_R` gives the claim. ∎

What the proof does **not** need: independence between steps, a bound on the number of steps,
identically distributed costs, or a model for the first stage beyond assumption 3. What it does
need is assumption 1 at every executed step, conditionally on everything the controller has seen.

**Estimation error.** If `β̂_t` replaces a valid `β_t`, the same argument gives

    Pr(L > B) ≤ α + E Σ_{t run} (S_t(s_t) − β̂_t)⁺,   S_t(s) := Pr(C_t > s | F_t),

so under-estimation of the conditional survival *at the slacks actually used* adds directly to
the risk. Over-estimation only costs simulations. Calibration therefore has to be checked at the
end of requests, where `s_t` is small, not on the bulk of steps (R03 §4, censoring).

## 3. Why fixed pads and per-block quantiles fail

The pad rule runs a step while `s_t ≥ p` (plus twice the per-simulation EMA). Its implied risk at
the last step is `S_t(p)`, which is not controlled: it grows with load and with the length of
stalls, and two or more steps near the deadline add up (R03 counterexample A). A per-block 95%
quantile `u_t` with `Pr(C_t > u_t | F_t) ≤ 0.05` at every step keeps each step's risk at 0.05 but
the request's at up to `1 − 0.95^k` for `k` steps whose bound reaches the deadline. The ledger
spends the request's budget across steps instead, and steps far from the deadline cost almost
nothing because `S_t(s)` is tiny for large `s`.

## 4. Step-cost survival model

A simulation (or block) costs compute time plus, possibly, a stall in which the thread is not
running (preemption, page fault, lock wait):

    C = c + D·1{stall},   S_t(s) ≤ Pr(c > s − δ | F_t) + π_t · G_t(δ),  any 0 ≤ δ ≤ s,

where `π_t` is the probability that the step contains a stall and `G_t(x) = Pr(D > x | F_t)` is
the stall-length survival. The bound is the union of "compute alone exceeds `s − δ`" and "a stall
longer than `δ` occurs". Choosing `δ = s − ĉ_{0.999}` (the compute upper quantile) leaves

    β_t(s) = 0.001 + π_t · G_t(s − ĉ_{0.999}).

`π_t` is conditioned on the request's own evidence (K-R04-02): stalls already seen in this request
(wall time minus thread CPU time per block) and the server's recent stall rate. `G_t` is the
empirical stall-length survival pooled over recent requests with an upper envelope. GPU calls get
their own `(c, π, G)` per batch tier. Every estimated quantity enters with a conservative bias
(upper quantiles, posterior upper bounds), and invalid inputs (NaN, negative, out of range) map
to `β = 1`, which stops.

## 5. First stage (`α₀`, K-R04-03)

The first stage consists of a GPU wait `W₀` and the compute `c₀` of the two minimum simulations.
With a bounded wait `w_max = (B − r − d_now − ĉ₀ − m)⁺` (where `ĉ₀` is an upper quantile of `c₀`
and `m` a margin for one stall-free context switch), the server stops waiting at `w_max`, marks the
GPU transport as owing one reply, and continues on the CPU. Then `d_{t₀} ≤ d_now + w_max + c₀ +`
(stalls during `c₀`), so `α₀ ≤ Pr(c₀ > ĉ₀) + π₀ G(m)`. If `B − r − d_now < ĉ₀`, the server runs no
simulation and returns the highest-prior legal move it already has (or the first legal move) with
the flag `deadline_fallback`; `α₀` then reduces to the stall risk of that return path.

Waiting longer for a late reply does not pay when waits are heavy-tailed: for a decreasing failure
rate distribution the expected residual wait `E[W − w | W > w]` grows with `w`, so the longer the
reply has been late the longer it is expected to remain late. The late reply is not lost: it is
read before the next GPU call and inserted into the cache under its own key, so a later search of
the same position uses it.

## 6. The value side

Within one request with a hard ledger, the search maximizes value by running every step the
ledger allows: unspent risk is not carried over. This is the Zero-Salvage KKT rule of Origin171
with the ledger as its constraint (dual price 0 for the request). Two refinements are justified
only by structure:

- **Locked decision (K-R04-06).** The final pick under `decide162` with `Tie162::Eb` is the edge
  with most root visits, ties broken by the EB score. Each simulation adds one visit to exactly
  one root edge. If `n₁ − n₂ > N_rem`, where `n₁, n₂` are the largest and second-largest visit
  counts among the edges eligible for the pick (the safe subset when one is active) and `N_rem`
  is an upper bound on the simulations still possible, then no continuation can change the pick.
  Stopping removes risk with zero change of the chosen move. `N_rem` needs a lower bound on the
  per-simulation cost; the minimum observed in the request halved is used, and a violation shows
  up as a pick change in the shadow replay (R04 falsification). `visit_probs` do change, which
  matters for training targets.
- **Risk priced across requests (K-R04-05).** The spec clause is a quantile per lane, i.e. an
  *average* constraint: `p95 ≤ B` ⇔ the share of requests with `L > B` is at most 0.05. Allocating
  risk `A_k` per request to maximize `Σ_k V_k(A_k)` subject to `n⁻¹ Σ_k A_k ≤ α` gives the KKT
  condition `V_k'(A_k) = λ`: requests whose value of further search is small (decided positions)
  get less risk. The per-request ledger with a common `A` is the special case that ignores `V`.
  The value curve `V_k` is estimated by the controller's existing `blended_voc`; this refinement
  is kept as a candidate and needs the paired regret evidence of M03 before it can be shipped.

**Proposition 2 (per-lane risk account).** Let a lane keep an account: request `k` receives a
budget `A_k` fixed at its start (`F`-measurable at that time) and the account obeys
`Σ_{j ≤ k} A_j ≤ α* k + A₀` for every `k`. If each request runs the ledger of Proposition 1 with
`A_k` (and valid `β`, `α₀`, `α_R` folded into `A_k`), then `E[#{j ≤ k : L_j > B}] ≤ α* k + A₀`.
*Proof.* Proposition 1 applies to each request conditionally on its start, so
`Pr(L_j > B | F_{start,j}) ≤ A_j`; take expectations and sum. ∎ Unspent risk of a request that
stopped early (locked decision, or a quiet request) stays in the account and can fund a later
undecided request. The expected exceedance share is at most `α*` plus `A₀/k`. This is the provable
counterpart of the price `λ` above; it is recorded as **K-R05**.

## 7. Calibration feedback (K-R04-07)

A per-lane level `a_k` with update `a_{k+1} = a_k + γ(α* − err_k)`, `err_k = 1{L_k > B}`, is the
adaptive conformal inference recursion (Gibbs & Candès 2021). Their long-run bound
`|K⁻¹ Σ err_k − α*| ≤ (max(a₁, 1 − a₁) + γ)/(γK)` rests on Lemma 4.1, which needs that the most
conservative setting never errs (`a_k < 0 ⇒ err_k = 0`). Here an OS stall can push even the
immediate fallback past `B`, so the lemma's premise fails and the deterministic bound is **not**
claimed. With a floor `a_min` the recursion stays bounded, and the long-run excess over `α*` is
at most the share of exceedances that occur at the floor plus the same `O(1/(γK))` term; R06
tests this numerically. The feedback is a calibration device; the guarantee of Proposition 1
does not depend on it.

## 8. Edge cases and units

- Zero or negative slack: `s_t = 0` gives `β_t = 1`, so no optional step runs.
- Zero budget or a request whose pre-search time already exceeds `B − r`: the first-stage rule
  returns the fallback move immediately (§5); the response carries `deadline_fallback: true` and
  counts as an exceedance whenever `L > B`.
- Saturating `u64` arithmetic for all times; no step cost is ever negative.
- Clock reads: `Instant::now` costs tens of ns; thread CPU time needs a system call (hundreds of
  ns), so it is read per block, not per simulation (C05 measures both on and off).
- Observation error of `d_t` is below 1 µs and is absorbed by the margin `m`.
- The terminal cost is subtracted once, inside `r`; `s_t` does not subtract it again.

## 9. What is proven, estimated and assumed

| item | status |
|---|---|
| Proposition 1 given assumptions 1–3 | derived (§2) |
| Excess risk equals the summed under-estimation at used slacks | derived (§2) |
| `β_t` of §4 is a valid upper bound | assumed; requires the stall model and conservative estimates; tested in R06/R07 and C05 |
| `Q` is conditionally independent of the search path given lane and load (assumption 2 with a fixed `r`) | assumed; checked in C05 |
| Locked-decision stop never changes the pick | derived for `decide162`/Eb given `N_rem` is an upper bound; the bound on `N_rem` is assumed and replayed |
| ACI long-run bound | not claimed (premise fails); replaced by a tested floor variant |
| Heavy-tailed GPU waits favour bounded waiting | assumed (DFR); checked on C05 call traces |
