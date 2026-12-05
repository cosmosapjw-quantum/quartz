# Origin156 native design: immutable bindings and causal coactivation traces

Status: **read/design complete; production implementation not started**. Prepared for the parent R10 design freeze on 2026-12-05. Parent commit is `33dab1ff1a06b162fdb64c5401159fb22ff58026`. This document is an implementation handoff, not an empirical speedup or test-pass claim.

## 1. Evidence and scope

Primary inspected files are the exact Origin155 sources copied into `origin155_build/native_code/src/mcts/` and the parent-source copies in `origin156_build/parent_source/`. `NEXT156_SPEC.md` is the parent scientific scope.

| Source | SHA-256 | Observed fact |
|---|---|---|
| `memory155.rs` | `40eca660f3edce2c00af6e575beee7c5086bbb80158ea4ca83a11334ef0ff3bb` | Every active paid query reads and parses a gate, then observes the resident header and runs the fixed f64 loop. |
| `state152.rs` | `ed5dc32627ae9c3d86fa9715e3b1ef82c7a42e8003cd314e6b4f30f74e32bfb6` | Every nonterminal search reads model bytes and builds SmallNet. The initial search CPU clock precedes that load. Successful155 queries consume one ordinal; terminal queries skip both files. |
| `memory153.rs` | `9e839343e83f6486693675baac7e442020372c2e84b71760bf18462bef1079ad` | Memory epochs compare complete model bytes, encoder, action dimension; origin/history remain separate. The newly initialized live tree has zero N/W/M2. |
| `hetero139_nn.rs` | `26148127418f25a70762d3e8421df76bf1cbd9d39963f73212baef9df9e1823e` | SmallNet owns immutable float32 vectors. Its `predict`/`evaluate` methods take `&self` and contain no adaptive evaluator state. |

The pure SmallNet observation supports model snapshot binding without adding a mutable evaluator-state key. It does not establish that every future neural evaluator will have that property.

Use the existing native search, exact payload validation, game rules, and SmallNet arithmetic. Add explicit156 arms and binding commands, with existing155 requests retaining their old dispatch and per-query load behavior. Keep `memory154.rs`, SmallNet arithmetic, and game rules byte-identical unless a separately evidenced defect requires a new parent decision.

## 2. Minimal native decomposition

Recommended files after R10 approval:

1. New `src/mcts/memory156.rs`, as a sibling child of memory153. It owns binding-independent controller logic, trace schema, strict new gate parsing, receipts, and focused tests.
2. Small visibility-only changes in `memory155.rs` to expose its **unchanged** gate parser, gate predictor, and borrowed header builder to the sibling module. Reuse these exact functions for the static155 gate rather than reimplementing its floating-point loop.
3. `memory153.rs` registers the new child module; its store/epoch/search algorithms remain unchanged.
4. `state152.rs` adds the immutable model/gate binding owner, a `bind156` command, explicit156 dispatch, session-local156 ordinal/memory, and protocol tests. The SmallNet type is already visible in this module and can be retained as `Arc<nn::SmallNet>`.

The session owner can hold one current `Binding156`:

```text
Binding156 {
    id: u64,
    scope: model | gate | model_gate,
    model: Option<{ complete_bytes: Arc<[u8]>, parsed: Arc<SmallNet>,
                    source_path: String, encoder_revision, action_dimension }>,
    gate: Option<BoundGate156>,
    trace: [f64; 2],
    trace_event_index: u64
}
```

`BoundGate156` retains the complete source bytes and a parsed static155 or trace156 gate. Server-generated handles identify the owned object inside its session. The complete owned bytes and type/schema contract define its meaning. The existing FNV field remains explicitly a noncryptographic display/index; it is not an equality witness. The campaign separately records cryptographic file hashes.

One current binding bounds retained setup state and makes replacement unambiguous. A successful rebind creates a new handle and invalidates the previous handle. It resets binding-local traces and reports that reset; it does **not** reset the successful-search query ordinal. Any previously retained exact evaluator payload remains available for ordinary byte/encoder/action validation. A gate-only change does not modify an evaluator epoch.

### Scope matrix

| Binding scope | Model source on each156 query | Gate source on each active paid156 query | Main use |
|---|---|---|---|
| `gate` | Original per-query exact read/validate/decode | Bound static155 snapshot | Gate-only ablation against155 |
| `model` | Bound complete bytes + parsed SmallNet | Per-query static155 gate when needed | Model-only ablation; F/M156 baseline |
| `model_gate` | Bound complete bytes + parsed SmallNet | Bound static155 or trace156 snapshot | Main G156 and trace-controller paths |

The main comparison uses model binding for **all F/M/G156**, with gate binding added where the algorithm needs a gate. Do not improve G's model-loading path while keeping its F/M comparison on the old per-query model-loading path and attribute the difference to meta-control.

Trace156/T and trace-blind156/B require `model_gate` binding. The gate-only ablation uses the static155 gate. This keeps a trace episode tied to an immutable evaluator and gate representation. Extending per-query gate/model replacement to a trace controller would need an explicit state-transition/reset contract.

## 3. Wire contract and atomicity

Suggested explicit binding request:

```json
{"cmd":"bind156","session_id":1,"state_version":0,
 "scope":"model_gate","model_path":"/frozen/model.bin",
 "gate_path":"/frozen/gate.json"}
```

For a successful nonterminal bind, validate version, scope, counter capacity, required paths and forbidden plastic-evaluator overrides; read complete file snapshots into local temporaries; validate the entire model and gate contract; decode; then install the complete binding in one commit. Charge reading, validation, decode, replacement/drop and response handling through the outer process ledger. The response names its handle, binding scope, bytes, schema/arithmetic contract and nested setup CPU.

On malformed/unknown/nonfinite/failed read/decode, the prior handle, trace, query ordinal and resident memory remain unchanged. Preflight counters are checked before file access. If `bind156` is invoked on a terminal session, return a terminal binding-skip result without accessing model/gate paths or installing a new binding. The ordinary terminal search remains sufficient and never requires a valid handle.

Nonterminal156 search uses a session-local handle:

```json
{"cmd":"search","session_id":1,"state_version":0,
 "arm":"cpu_gate156","binding_id":1,
 "iters":4096,"logical_limit":8,"cpu_budget_ns":1000000000000}
```

A model-bound query forbids an additional model path override. A gate-bound paid query forbids an additional gate path override. Missing per-query paths are required only for the unbound part of the declared scope. A stale/wrong handle is rejected before observing resident state or incrementing the ordinal.

Binding explicitly selects snapshot semantics. If the original file is subsequently modified or removed, the handle continues to refer to the owned validated snapshot. A new snapshot requires an explicit successful rebind and a new fee. The path and filesystem mtime never authorize reuse.

Terminal156 search follows the155 ordering: validate the resource contract and checked next ordinal; return native terminal result before handle/file/header/gate access; consume one successful ordinal; leave trace state untouched. Invalid resource contracts and ordinal overflow reject before any file/handle access. Bind, inspect, step, certify and failed searches do not consume a query ordinal. Each successful156 search, including bare F/M and terminal, consumes one. Mixed155/156 sessions maintain explicitly separate versioned ordinals and resident stores; paired studies use dedicated sessions per arm.

## 4. Causal two-trace controller

Proposed exact feature contract, subject to parent R10 freeze:

- Existing header `x_t` has twelve clipped components in `[-16,16]`.
- Softsign normalization is `z_i,t = x_i,t / (1 + abs(x_i,t))`.
- Fixed ordered pairs are `(4,5)` and `(7,9)`: root-key candidacy × eligible-prefix ratio; compatible-resident fraction × historical root-forward cost feature.
- Decays are fixed `lambda=(0.5,0.9)`; initial traces are zero.
- Gate input for event t is `(x_t,q_1,t-1,q_2,t-1)`.
- Compute provisional `q_k,t = lambda_k*q_k,t-1 + (1-lambda_k)*z_i,t*z_j,t` from the current pre-query header. The gate still uses the **old** q. Commit q exactly once after the native query succeeds.
- Trace event count advances only for successful active trace/trace-blind controller queries. Terminal queries skip the trace event while consuming the general query ordinal. Static/bare arms do not pay an extra resident-header pass just to maintain unused trace state.

These are **uncentered coactivation traces**, not centered statistical correlations. Each product satisfies `|z_i*z_j| <= (16/17)^2 = 256/289`; convexity therefore gives the same bound on the ideal-real recurrence from zero. The implementation requires finite inputs, computes the candidate state before the stateful native search, checks its finite bounded contract, and commits it only after success. Scalar operation order is declared and matched by the independent Python oracle. No current-query cost/outcome or future event is an input to the current decision.

Use strict gate schema `quartz_gate156_paircorr14x7_v1`, fourteen inputs, seven tanh hidden units and one millisecond output. Parameter count is `14*7+7+7+1=113`, matching static155's `12*8+8+8+1=113`. New schema includes feature ordering, normalization, pair indices, decays, threshold zero, and period16/phase0 revival. Reject unknown top-level parameters, shape/unit mismatch and nonfinite weights/intermediates.

Trace-blind uses the same schema, trace calculations, event clock and update cost but zeros the final two **network inputs**. State transitions are still performed and recorded. Distinctly trained T/B artifacts are separate models with identical architecture and update budget; they are not assumed to have equal weights or admissions. This gives the requested real temporal-input ablation at matched parameter count. Static113 vs trace113 is also an architecture change; T/B is the tighter temporal-input comparison.

Training can reconstruct these traces sequentially from source-bound pre-query headers because the recurrence does not depend on trainable gate weights. Freeze episode membership/order/reset points; separate train/calibration/test episodes; recompute each current row from preceding rows only. If headers were collected under forced-memory acquisition, record that behavior policy and evaluate the learned gate in its own actual closed-loop session. Runtime headers are affected by actual prior admissions and timing, so offline prediction agreement is not an end-to-end causal performance estimate.

CTM contributes the design idea of temporal pair activity summaries. This implementation uses normalized causal header features rather than CTM's learned neuron-level models/internal ticks, and it does not implement the full CTM/CMM architecture. The evaluator remains immutable; controller traces do not become part of the pure evaluator payload key. A future evaluator whose output depends on mutable state must bind that state or establish an output-equivalence/invalidation rule.

## 5. What can be proved before performance measurements

### P1: snapshot gate equivalence, pointwise

For the same validated static155 bytes B, legal feature vector x, ordinal n, mode and inference arithmetic, a parser result retained by a binding and a fresh parser result give the same prediction and routing result. Reuse the same parse/predict functions, not a mathematically similar vectorized rewrite. The proof is equality of all decoded parameters followed by the same ordered f64 operations and the same revival/override boolean operations.

This pointwise result does **not** assume that independent timed sessions generate equal future x. Header indices9–11 include measured historical CPU information; binding changes the machine execution and can change those observations. Same model bytes, history and seed are insufficient to assert identical scores/admissions over every session.

### P2: snapshot model equivalence

Given identical complete QZ139MLP bytes, action/encoder contract and concrete native state, `SmallNet::from_bytes` yields the same float32 parameters. Reusing the immutable parsed object executes the same prediction path as redecoding those bytes. The inspected evaluator has no interior adaptive state. Legality ordering and the concrete native encoder remain preconditions of the comparison.

### P3: controller-only state separation

The pure evaluator depends on `(native rule/history state, encoder, typed legal actions, complete model bytes, numerical contract)`. Updating a controller trace can change whether evaluation is fetched or recomputed but does not change the evaluator function. Therefore it does not by itself require a new evaluator epoch. Old live visits remain excluded exactly as in153/154; this argument grants no permission to import them.

### P4: honest amortization identity

For N queries, let `L_i` be old per-query load/decode cost, `A_i` bound access cost, B binding setup, D final binding destruction, and `E_i` every other measured path difference. Then the actual saving is

`S_N = sum_i(L_i-A_i+E_i) - B - D`.

Only under a declared constant mean total increment `delta = mean(L-A+E)>0` does positive saving require `N > (B+D)/delta`. Treating `E_i=0` is an explicit model assumption, not a consequence of read-only access. Full-cell measurements supply the empirical estimate. A favorable gate-only nested timer does not establish positive full-cell saving.

### P5: end-to-end fixed-logical acceptance

The code path continues to use the same MCTS search and exact payload admissibility. For all validation fixtures use a CPU threshold and physical cap large enough that the declared logical cap is reached. Compare actual policy/value/chosen action, legal support and fresh statistics across old and bound paths. Record header/admission/physical-call differences rather than requiring their identity. CPU-threshold stopped results are a separate resource estimand and can change when setup is amortized.

## 6. Receipts and cost boundaries

Every experiment cell charges **process start/open + binding + warmup + all query calls + close/drop + process end**, plus the declared client work once. The bind command has its own measured operation CPU. Do not copy a positive one-time setup debit into every query's additive total. Per-query `model_load_cpu_ns`/gate load fields are zero only when a valid bound object was actually used; the binding receipt locates the corresponding paid setup event.

The inherited154 budget receipt says its threshold begins at state152 search entry before a model read. For156 bound paths, retain the actual original **current search** CPU start but replace the descriptive scope with an accurate156 string: binding setup is a separate paid cell component; the query threshold starts at search entry and includes bound access, header/inference and search. Whole-cell cost remains the comparison authority. Do not describe the query threshold as an episode-wide hard cap.

Required156 telemetry: binding handle/scope/source byte identity; bound components used; model and gate access/load policy; current query ordinal; trace event ordinal; trace before/provisional/committed after; reset reason; raw header; fourteen raw/used features for T/B; learned/revival/actual decisions; all inherited physical/logical/stopping and fresh-statistics receipts. Persistent source bytes, parsed model vectors and gate/trace state are additional session memory. Record their measured/known payload sizes and RSS separately from the resident replay-store budget.

## 7. Discriminating implementation tests and campaign controls

### Focused tests after implementation

1. Bind/read/validate exact model and static gate, then remove or overwrite source files: old handle still executes its original snapshot; explicit rebind reads new bytes and issues a new handle.
2. Failed bind at each preflight/read/parse/shape/nonfinite check preserves prior handle, trace, ordinal and resident store; stale binding handles reject before search state changes.
3. Successful rebind resets binding-local trace but preserves query ordinal. Changing only gate bytes preserves exact evaluator payload compatibility; changing model bytes requires current-epoch evaluation under existing153 admissibility.
4. Terminal calls with absent model/gate/handle perform zero file/evaluator/header work, validate budgets and consume only the query ordinal. Invalid budget and ordinal exhaustion reject before accesses.
5. Static gate pointwise parity for known nonzero weights and representative headers, including zero/tie threshold and revival indices0/16. Full-logical wire parity checks policy/value/action and fresh N/W/M2 separately.
6. Native model snapshot vs fresh decoder parity on each supported action dimension and representative game rules; confirm zero stale hits after a rebind with changed bytes at the same path.
7. Trace recurrence oracle over zeros, signs, clip extrema, long bounded sequences and episode resets. Verify event t uses q from t-1 and performs one commit only.
8. Trace-blind zeros only the two network inputs, retaining actual trace updates/cost. A nonzero trace-weight fixture distinguishes T and B while zero trace weights give pointwise equality.
9. Invalid trace gate/features are caught before the stateful search. Failed preflight and terminal calls do not change trace; bind counters and trace-event counters use checked arithmetic.
10. Run actual whole-process cells and independent receipt reconstruction to catch duplicated setup debits, missing bind/close CPU, or source/model/binary mismatch. Existing155 regression tests still exercise their original semantics.

### Prospective controls

Compare old155, gate-only156, model-only156, and both-bound156 for the static gate. This small factorial decomposition measures interactions rather than assigning all gain to the gate. The main policy comparison uses common model binding for F/M/G/T/B. Reuse frozen paired root/seed orders across variants, retain all failures, and fit fresh T/B gates from declared training episodes.

Declare cell lifetime N in `{1,2,8,32}` (or another parent-frozen finite set) to expose setup-dominated and amortized regimes. Include cold, repeated-root and advancing-history contexts. Fixed-logical equality is the semantic test; complete-cell additive saving is the compute-economic test. A CPU-threshold panel is reported with actual total CPU and overshoot. New game evidence uses fresh openings/seeds and the common evaluator for search-arm comparisons. All registered compatible external routes remain independently inventoried by the parent campaign.

Do not run timed cells concurrently with controlled fitting/build/game jobs. Unrelated host activity is observed rather than silently treated as absent. Full CPU/learning/strength claims require the actual parent campaign; this design alone establishes none of them.

## 8. Handoff / checkpoint

- Question supported: can immutable model/gate binding and two causal traces be added while retaining exact evaluator validity and honest full-cost measurement?
- Evidence quality: inspected primary source bytes match the recorded final155 identities; new choices are proposed contracts and conditional derivations.
- Changes made: this design artifact only. No native source, remote file, Git state or production runtime was changed.
- Completed: source survey, pure-model identification, pointwise-vs-session equivalence boundary, binding ownership/transaction/cost design, causal113-parameter trace design, discriminating test plan.
- Pending: parent R10 freeze; exact new schemas/arms and panel budget chosen by parent; implementation, actual focused/native/wire tests, fitting, timing and games.
- Recommended next module: Keystone implementation after the parent theory handoff. The explicit user research request already authorizes scoped implementation/publication; this document adds no approval gate.
- Skill note: Keystone context-survey main instruction was read. Its optional external checkpoint resource could not be resolved through the exposed skill reader; the explicit fields above preserve the relevant checkpoint without blocking source work. Superpowers using-superpowers main instruction was read and directs specifically dispatched subagents to ignore its global entry workflow.
