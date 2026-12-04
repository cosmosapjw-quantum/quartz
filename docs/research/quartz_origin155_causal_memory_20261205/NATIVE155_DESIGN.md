# Origin155 native design — read-only inspection, before R10 freeze

Status: design only. No native source change, build, experiment or publication was performed by this task. The inspected parent is `25db97642444e38c74facf7eca6fa0ad120a681f`; its working tree was clean. Byte-identical local copies were used after checking their SHA256 against the remote files.

## Findings from the actual154 implementation

`Session<G>` owns independent `Memory152`, `Memory153` and `memory154: Memory153` stores. `search154` implements the CPU governor over the153 exact-demand evaluator. When admission is false, it uses a new scratch store and leaves the resident store untouched. The existing test serializes every resident field, checks equality after bypass, and then confirms later recall.

`initialize153` is not a read-only interface: it increments `store.clock`, interns origin/evaluator identities, and evaluates the root. It cannot be used to obtain predecision features. `Store153::identities` is similarly mutating when it allocates new IDs. `used`, `admit`, `retire153` and `enforce_caps` also change resident state. The new header must use an immutable borrowed store guard and call none of these functions.

Each record contains exact origin bytes, complete model bytes, encoder revision/action dimension, typed history, player, evaluation payload, historical paid evaluator CPU, and fast/slow payoff traces. The two traces are updated on actual retrieval and are historical forecasts, not causal savings for the upcoming query. Historical live N/W/M2 are not present in these153 records.

## Minimal integration

Create `src/mcts/memory155.rs` as a child module of `memory153`. This permits access to its private borrowed store/record structures without making them public. Add one module inclusion in `memory153.rs`. Add opt-in155 dispatch and a separate `memory155: Memory153<G::Move>` field in `state152.rs`. Keep `memory154.rs` byte-identical. Unchanged154 search machinery receives the selected boolean and the separate155 store.

The recommended operation is fused:

1. Parse/validate the155 request and gate artifact contract before resident mutation.
2. Preserve the existing terminal fast path: no evaluator/model/gate load and no header when terminal.
3. Start the query CPU clock before model read, as154 does.
4. Read evaluator bytes once, build the existing SmallNet once, and serialize exact origin configuration.
5. For gate/control arms, compute the read-only header from these bytes and the current history.
6. Compute the tiny native gate; choose or override admission according to the explicit arm.
7. Call unchanged `search154` with the original start clock and a corresponding Request154.
8. Return the predecision header, gate output, actual decision, diagnostic CPU costs and original search receipt. These diagnostics are nested inside the query CPU; they must not be added a second time.

A separate header RPC would duplicate model reads, serialization and round trips. At154's small fixed-logical saving, that avoidable overhead could consume the gain. It is unnecessary because the server is serial and the header and decision can be made within one operation.

## Proposed feature schema, pending root freeze

This proposal is family-name blind: it does not read a lane/family identifier or insert a game-specific strategy. It still exposes action dimension and resource controls, which can correlate with family. It does not assert statistical family invariance.

Let R be the total resident record count. Exact origin and evaluator identity matches are established using complete byte equality, encoder revision and action count. A compatible record has those identities and a stored typed history beginning with the current typed history. A root candidate additionally has exactly the current history and player. Candidate counts do not authorize a payload hit; actual lookup retains its existing full-support validation.

| Index | Feature | Definition |
|---|---|---|
|0|action dimension|`log2(n_actions)/12`|
|1|logical resource|`log2(logical_limit)/13`|
|2|physical resource|`log2(physical_cap)/12`|
|3|CPU threshold|`log1p(cpu_budget_ns/1e6)/20`|
|4|root candidate|0 or1 for exact key match|
|5|compatible forward-prefix records|count / `max(1, restore_limit)`|
|6|compatible payload bytes|sum of `Record153::heap_bytes` / `max(1,max_store_bytes)`|
|7|current origin+epoch fraction|all matching origin+epoch records / `max(1,R)`|
|8|lookup burden|R / `max(1,max_records)`|
|9|historical root forward cost|`log1p(root_eval_cpu_ns/1000)/16`, zero if absent|
|10|fast demand/payoff trace|mean compatible `fast` /1e6, clipped to[-16,16]|
|11|slow demand/payoff trace|mean compatible `slow` /1e6, clipped to[-16,16]|

The prefix count may exceed the restore limit: that ratio is a bounded-store feature, not a probability and not necessarily at most1. Zero denominators are handled explicitly. Raw counts/bytes/traces should accompany the vector so its construction can be independently checked. The header must not copy evaluation policies, run a forward pass, traverse hypothetical future nodes, mutate LRU/tier/clock/IDs, or compute full `prefix_links` (quadratic diagnostic work).

Full model equality should be checked once per distinct stored epoch, not once per record. A small temporary distinct-ID set is acceptable if its allocation and CPU are paid. Use existing bounded store limits; do not introduce a permanent identity cache whose mutation would violate bypass immutability. Total work is bounded by record/history scanning and distinct full-byte identity checks; positive net value remains an empirical question.

## Tiny gate and its cost semantics

Root-approved design:12 inputs,8 tanh hidden units, scalar output,113 trainable parameters. A tanh gate JSON contract fixes `schema`, exact feature names/order/transforms, dimensions, `w1[8][12]`, `b1[8]`, `w2[8]`, `b2`, output units milliseconds and routing threshold. Reject absent, unknown, mismatched or nonfinite parameters before search mutates resident state. Preserve exact gate bytes and their digest in experiment records. Gate identity is separate from evaluator identity. Apply a final feature clip to[-16,16] for all12 transformed values and retain unclipped raw header fields. Blind C zeros indices4 through11 after this transformation.

Important distinction: if G always reads the header and evaluates the gate, those costs g are already paid before selecting F/M. The conditional exploitation optimum is `m(x)>0`, not `m(x)>g`; the whole-pipeline gain is `d*m-g`. Freeze `routing_threshold_ms=0`. A criterion involving acquisition cost belongs to an outer feature-purchase decision before the header is acquired. Fused execution here does not by itself implement that outer value-of-information controller.

The initial seed-modulo floor was corrected before R10: a fixed logical search seed repeats the same residue and can leave15/16 seeds cold forever. The exact old draft is preserved under `design_history/`, with its identity and correction reason.

The current design uses a separate per-session0-based successful155-query ordinal. It resets on open, survives step, and advances once on each successful155 search (bare F/M, G/C, paid forced Z/M, including a terminal response). Failed requests and legacy152/153/154 calls do not consume it. Checked increment must reject exhaustion before computation rather than wrap. This counter is controller state, not resident LRU, tier or eligibility state; a bypass may advance the counter while every resident field remains identical.

The serialized gate contract fixes `revival_period=16`, `revival_phase=0`, and `revival_due = query_index % 16 == 0`. For active nonterminal G/C, admission is `learned_score_ms>0 OR revival_due`. Root score, learned decision, due opportunity, selected revival, forced override and actual admission are separate receipt fields. Z always overrides to false; forced M overrides to true. Terminal requests skip model/header/gate and do no memory execution, while their successful request still consumes the ordinal.

There is a due opportunity at the first query and once per16 consecutive successful query indices, independent of logical search seed. Actual G/C revival within such a block requires G/C to govern a due nonterminal query. Intervening forced bypass, bare-arm or terminal operations can consume the due index, so no bound in terms of scattered G/C-call count is asserted. A due opportunity is not a guaranteed payload capture, hit or positive payoff. No Bernoulli, independence or random-exploration claim is made.

PyTorch training can use the same small network. Native scalar inference and Python inference require numeric parity checks, including sign agreement away from a declared roundoff enclosure. Do not assert bitwise tanh parity across libraries without observing it. Return the actual native gate score so acquisition and evaluation datasets use the deployed decision. Full evaluator identity remains the complete stateless SmallNet bytes+encoder/action contract. An unknown requested plastic evaluator state should be rejected rather than ignored; a future supported fast state must be included in the identity bytes.

## Required arms and ablations

- Bare F155 and M155: no header/gate; admission false/true. These are the cost baselines.
- G155: paid header, paid learned gate, positive-score exploitation or explicit ordinal revival (`index%16==0`).
- Z155: identical header and gate, forced false. This isolates always-paid observation/decision tax.
- Paid force-M control: identical header and gate, forced true, useful for acquisition and an upper comparison.
- Blind C155: same trained architecture and native execution, resident features4–11 set to0 after acquiring the real header. The header is still paid. This isolates information content from moving154's gate from Python into native code.

The forced controls need explicit returned fields for learned decision and actual decision. They must not silently report forced routing as the learned policy. Data acquisition should replay the same prior warmup in separate paired sessions; sequential F then M in a single changing memory state does not identify matched counterfactual costs. Sample the header before initializing either path. No feature may come from the target search's realized hits, outcome or CPU saving.

Cold-state caveat: a purely myopic gate can reject memory forever if no payload exists and capture has immediate cost. Fixed warmups and the explicit ordinal revival schedule are real paid interventions and must remain in the cost/trajectory records. The revival schedule can acquire payloads under a negative immediate prediction, but is not a solution of optimal long-horizon memory acquisition. Actual native games should test the endogenous stores induced by each policy.

## Focused verification obligations after R10

1. Deep resident snapshot before/after header equals exactly: contents, capacities, clock/IDs, counters, tiers, traces and identity bytes. No evaluator calls.
2. Header changes after genuine capture/retrieval, prefix advancement or model-byte change, but remains unchanged across observation-only repeated calls.
3. F and Z preserve the resident store; later G/force-M can recall the old compatible payload.
4. Same logical budget, seed, state and evaluator yield the same policy/chosen/root value under bareF, bareM and forced arms. CPU-stopped equality is not required.
5. Changed evaluator bytes reject old payloads even at the same path; history/config/player/encoder/action mismatches are also rejected.
6. Native gate vector and prediction match independent Python construction within explicit tolerances. Test malformed dimensions, NaN/infinity, missing contract and threshold ties.
7. The original CPU clock includes model loading, header and gate. Gate/header diagnostics are nested, while complete wait4 CPU remains the primary process cost. Retain initialization/minimum-root overshoot and tail accounting.
8. Terminal requests skip model and gate loads, even when paths do not exist. Bad resource contracts fail before any mutation.
9. Use an identical logical search seed across17 consecutive successful G queries with a zero-score gate; due revivals must be at indices0and16. Check matched C ordinals, step preservation, open reset, error/legacy nonadvance and forced-Z override. Controller ordinal advancement must remain distinct from resident immutability.
10. Smoke the23 lanes and byte-compare old154 behavior on deterministic logical cases. Run the new focused Rust suite and one release build; broader checks only resolve actual risks.

## Preserved source identities

| Source | SHA256 |
|---|---|
|memory154.rs|3f9876e7a04b884be31629117a9bdb057ed0ce355ffbb46188c8ec87ea2fab7f|
|memory153.rs|b013b9df73783af387d6d8c886fa4e1790361efc9ae23ee5ad2f637c70cf7442|
|memory152.rs|598db16635dfad0ca00cc2d35ee6de71be3efec82e868f0564155ca45b260e96|
|state152.rs|37ae1115853bd85a7e5e1b510fe4a87ce6bc8bb636dcbc17ffc0587d1cbfcb4f|
|NEXT154.md|62960c05674c4e723c00b9c817303a0852a8c542595a7a1c614638cd8e916d27|

Repository AGENTS.md was read. Native work must use cargo; Python must use the project venv. The foundry skeleton ZIP/patch are protected. No parent154 source or evidence was changed.
