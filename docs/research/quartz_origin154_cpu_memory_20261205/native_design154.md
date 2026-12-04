# Origin154 native CPU governor and action-score bridge — design only

Status: read-only source inspection and proposed implementation contract. No native source edits, build, or new scientific experiments were performed for this note. R10 approval remains the implementation gate.

## 1. Verified source and scope

The parent worktree `/home/cosmosapjw/quantum/research/quartz_origin153_demand_memory_20261204` and new worktree `/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_20261205` were both clean at commit `e32108111b7ae665b57efe041fb937d45e7a0d47` when inspected on 2026-12-04 UTC. The new branch is `research/quartz-origin154-cpu-memory-20261205`. Parent153 remains frozen.

| Source | SHA256 |
|---|---|
| `src/mcts/memory153.rs` | `8dbdade344f5ec8c4d4948fa51195c07e9cb6fa3e430049b21a33fe8e3186bd6` |
| `src/mcts/memory152.rs` | `598db16635dfad0ca00cc2d35ee6de71be3efec82e868f0564155ca45b260e96` |
| `src/mcts/state152.rs` | `13caca9dbc3e978babfc8e9c4908cfdf9da362018fbb0b5b47b98ae2e4e2133a` |
| `src/mcts/search.rs` | `20fad7dc16701f398f05dcd0a9f0b98c07a1006497946a3fe9cee2caac3b62b6` |
| `src/mcts/mod.rs` | `9d5f7723bf6e1bd0df16f313bd0faf424c4bf573b24c75f05b72292880271d84` |
| `src/mcts/node.rs` | `8ef29aa1c9107cb953dc4e897120dfeb83849a6dfeb0e53dad4afd7b379bce1e` |
| `src/mcts/backup.rs` | `bbc4ff31ccb0d36e5803c9fb506d09385643c94db045b81ff74ffbef7246c7f8` |
| `src/mcts/expand.rs` | `05f6d75534ff457d3b9b23ceaf538676eb50f45205ac51a18d0e86061305cfc1` |

Native source scope after freeze: new `src/mcts/memory154.rs`, a minimal child-module seam in `memory153.rs`, explicit154 dispatch/session/timing fields in `state152.rs`, and meaningful native tests. No game-rule, PUCT, expansion, backup, transposition-table implementation, or production-default changes. Existing153 arm parsing, behavior, and response fields remain unchanged.

Keystone context-survey and Skillquiver brainstorming guidance were read for this design phase. The repository `AGENTS.md` was read; its venv/toolchain and provenance-file constraints apply. The Keystone auxiliary checkpoint resource was unavailable through the skill provider; this did not require or justify mutation of source or permissions.

## 2. Evidence motivating the smallest change

Primary evidence is frozen local source and frozen153 measurements, rather than new performance outcomes.

`docs/research/quartz_origin153_demand_memory_20261204/RESULTS153.json` has SHA256 `732a57c6941c61334dac78b17ea54c503d0635b9e40cc3521adb5877cdb5a743`. Its canonical cost summaries report:

| Context/comparison | All-in CPU ratio | Physical-call ratio | Logical-iteration ratio |
|---|---:|---:|---:|
| repeat8 L/F | 0.9777984040 | 0.1515151515 | 1 |
| repeat_root L/F | 1.0156912721 | 0.5151515152 | 1 |
| trained_epoch L/F | 1.0239703296 | 1 | 1 |
| repeat8 R/P | 1.1934882818 | 1 | 1.9032258065 |

These are descriptive measurements on the declared153 panel. They do not identify one source loop as the causal bottleneck. The three-window aggregate in `REPORT153.md` is a different aggregation from this canonical JSON; do not substitute one for the other. Report SHA256: `a45246d98363f810ba9ea50673ebaa3dc82329bb443d2189593b2e2f066561f0`. Cost-pair SHA256: `be4c7ffef161b36821df2719f743d05968c0c23044f67adf90ead6f75ee1b59c`.

Source inspection identifies plausible overhead mechanisms: complete history reconstruction, a linear exact-header scan, legal-support validation, payload cloning into each hit journal, duplicate preflight/admission, byte-accounting scans, and prefix-topology diagnostics. This is implementation evidence of work being performed, not a measured decomposition of total153 cost.

The smallest154 intervention is a query-level gate that bypasses lookup, acquisition, and retirement mutation when disabled. A separate journal optimization would be a separate ablation; it is not necessary for the initial CPU-governed/gated comparison and should not be folded into it silently.

## 3. Three154 modes on the existing protocol

Keep the binary endpoint `--state152` and schema `quartz_state152_v1`.

| Arm | Effective memory behavior |
|---|---|
| `cpu_fresh154` | Isolated scratch store; no recall or journal acquisition |
| `cpu_memory154` | Resident exact153-style demand memory enabled |
| `cpu_gate154` | Explicit `memory_admit` bool selects one of those two paths |

All three use the same exact `History152` TT equivalence, config, root evaluation/ordinary expansion, deterministic payload ordering, seed, fresh statistics, serial native run loop, and CPU/safety controller. Reuse the existing private initialized engine/observer/retirement machinery through `memory154` as a child of `memory153`, instead of copying the history implementation or changing core MCTS.

Suggested native types:

```rust
struct Budget154 {
    cpu_start_ns: u64,
    cpu_budget_ns: u64,
    physical_cap: u64,
    logical_limit: u32,
    // Shared physical-call counter and atomic polling receipts.
}

struct Search154<M> {
    common: Search152<M>,
    budget: BudgetReceipt154,
    root_action_scores: Option<Vec<ActionScore154<M>>>,
}
```

The function receives the CPU start sampled by `state152::search` before model read/decode. It must not silently replace that start inside initialization or `SearchController::reset`.

### Request

```json
{
  "cmd": "search",
  "session_id": 1,
  "state_version": 0,
  "arm": "cpu_gate154",
  "model_path": "/absolute/model.bin",
  "iters": 64,
  "logical_limit": 256,
  "cpu_budget_ns": 10000000,
  "memory_admit": true,
  "include_root_action_scores": true,
  "seed": 154
}
```

For154 only, `iters` is the root-inclusive physical safety cap, retained for helper compatibility. `logical_limit` and `cpu_budget_ns` are explicit independent fields. Recommended parser ranges to freeze: `iters` in1..4096; `logical_limit` in1..8192; positive unsigned `cpu_budget_ns`. These upper integer limits are API safety limits, not allocations of logical work proportional to CPU.

`memory_admit` is required for `cpu_gate154`. Fresh and memory arms have fixed effective values false and true; if the field is accepted for those arms, reject a contradictory value rather than silently changing the arm. `include_root_action_scores` is an optional154-only bool. No inference of gate state from current search outcomes is permitted.

Zero CPU or physical budgets should be rejected before model loading, consistently even on terminal requests. A successful nonterminal zero-budget response cannot promise both zero cost and an evaluated root. Terminal requests with valid budgets still skip model loading and produce zero simulation/evaluator work.

### Memory preservation when disabled

Do not pass `Mode153::Fresh` with the resident store directly. `initialize153` still increments the store clock and resolves identities; `retire153` can still enforce caps. Instead select an isolated empty scratch store with the same frozen limits for fresh/gate-off calls. Use the resident154 store only for memory/gate-on calls. Session-owned154 storage should be separate from the pre-existing153 session field.

A gate-off query must leave resident records, IDs, epoch bytes, tier/use/EMA metadata, and charged capacities unchanged. It can disclose resident counters through a read-only receipt, but such observation is itself charged in the measured CPU. Gate-on later resumes recall using the retained exact model/history/origin contracts. No arena pointer, old N/W/M2, virtual loss, or model-stale payload is introduced.

The gate is a once-per-query Python inference using the frozen8D feature contract: six family indicators, action-dimension transform, and nominal physical-cap transform. Freeze the exact transforms, preprocessing, model bytes, and threshold in Python. Gate model SHA, input vector, output, bool, and actual inference/client CPU belong to driver provenance. They are not native exact-state identity or authorization to weaken a hit check.

## 4. CPU governor, stopping, and honest overrun accounting

Use the existing `CLOCK_PROCESS_CPUTIME_ID` helper. `MctsEngine::run` already polls a controller before every serial simulation when `visit_limit_hint()` is absent. Set `needs_elapsed_ms()` false and retain the no-hint path for all154 modes. One poll obtains one process-CPU timestamp and reads root visits and root-inclusive physical calls.

Stop before the next simulation if any condition holds:

1. CPU elapsed from the pre-model-load start is at least `cpu_budget_ns`;
2. physical calls are at least `iters`;
3. root visits are at least `logical_limit`.

Record all three condition flags. Recommended reason precedence is terminal, CPU, physical, logical. CPU at the first polling boundary, before any simulation, is `cpu_budget_root_minimum`; later CPU exhaustion is `cpu_budget_exhausted`. The safety reasons are `physical_safety_cap` and `logical_safety_cap`. `controller.reset()` may reset receipt counters, but not the supplied start or budget.

Root model loading, exact identity resolution, evaluator request or compatible recall, and ordinary root expansion are mandatory/nonpreemptible for a successful nonterminal search. If they exhaust the threshold, return zero simulations, current validated root priors, the current root value, and explicit initialization/overrun receipts. This preserves the existing zero-visit fallback semantics while exposing their cost. A root hit may use zero physical calls but still incur substantial initialization/expansion CPU.

Let c0 be the supplied start, B the threshold, cs the stopping poll, and cp the preceding continue poll. If the CPU threshold is first crossed after a simulation, `max(0,cs-c0-B) <= cs-cp`. The right side is an observed nonpreemptible quantum, not an a priori time bound. If the first poll already crosses the threshold, initialization is the relevant quantum. With the root included, at most one fresh forward per simulation and the pre-simulation safety checks give physical calls<=physical_cap and iterations<=logical_limit.

Post-stop retirement, TT destruction, result extraction, model/observer cleanup, receipt building, and serialization still cost CPU. A polling controller cannot guarantee a hard full-request budget, and no finite numerical overrun guarantee follows without a separately justified bound for each nonpreemptible operation and cleanup tail.

Suggested154 budget receipt fields:

| Field | Exact meaning |
|---|---|
| `cpu_budget_ns` | Requested native CPU stopping threshold |
| `cpu_clock` | `CLOCK_PROCESS_CPUTIME_ID` |
| `cpu_budget_scope` | Pre-model-load search entry through stopping poll; tail reported separately |
| `cpu_used_at_stop_ns` | cs-c0 |
| `initialization_cpu_ns` | First poll minus c0, including required root setup |
| `max_completed_quantum_cpu_ns` | Maximum CPU difference between consecutive simulation-boundary polls; excludes initialization |
| `final_completed_quantum_cpu_ns` | Last such difference, or0 if no simulation ran |
| `cpu_threshold_overrun_ns` | max(0,cs-c0-B) |
| `cpu_exhausted_before_simulation` | First boundary crossed the CPU threshold |
| `post_stop_cpu_ns` | CPU from cs to a clearly documented receipt checkpoint after engine/observer cleanup |
| `retirement_cpu_ns` | Timed retirement; nested inside post-stop CPU |
| `tree_drop_cpu_ns` | Timed arena/TT drop; nested inside post-stop CPU |
| `cpu_condition_met`, `physical_condition_met`, `logical_condition_met` | Simultaneous condition flags at the stopping boundary |
| `physical_cap`, `physical_budget_used` | Root-inclusive safety cap and actual evaluator calls |
| `logical_limit`, `iterations`, `work_tokens_used`, `root_visits` | Finite logical limit; the last three are identical fresh simulation counts |

Keep `evaluator_calls = root_evaluator_calls + iteration_evaluator_calls = physical_budget_used`, and `revalidation_forwards=0`. New model bytes require a fresh current forward through ordinary evaluation, not a stale return followed by a hidden revalidation charge.

Terminal receipt: `native_terminal`, chosen null, policy and action-score arrays empty, calls/visits/iterations0, no model access. CPU dispatch/receipt cost is still nonzero and must not be relabeled zero total CPU. Mark controller-specific polling/tail fields as zero/not-applicable according to the frozen schema while retaining the existing outer operation clock.

### Complete-cost measurement and comparability

Current `state152::search` starts its process timer before model loading. Current `serve` starts its outer timer before JSON parsing and samples `operation_process_cpu_ns` after request return, but before JSON serialization/stdout flush. Neither field alone is the complete native process lifetime.

The existing153 cost harness uses per-process `wait4` user+system CPU after native close plus Python `process_time_ns` for client CPU. That whole-cell method includes native startup, all requests, retirement, serialization and final shutdown. Continue it for primary complete-cost accounting, with gate inference inside the client interval. Do not sum nested native operation/search/lookup/journal times into that lifetime total.

Equal native thresholds do not establish equal complete CPU: initialization, overshoot, cleanup, client inference, and session startup differ. Report actual all-in CPU and quality together. If a matched-CPU claim is desired, predeclare a calibration-only budget mapping or a common measured-cost curve comparison and a matching tolerance; do not retroactively call equal thresholds equal CPU. Charging gate inference in the total is mandatory, but by itself does not make the native threshold an all-in budget.

## 5. Root action-score export and verified sign

`backup.rs::backprop` first negates the leaf/child value at each reverse edge, then calls `e.add_w(value)` and adds the same value to `parent.w_total`. Root edge W/N is already in the queried root player's perspective. Do not negate it again. `node.rs::MctsEdgeSnapshot` provides `n:u32` and `w:f64`. Native selection uses a f32-converted mean; the selected154 export is explicitly the f64 statistic `w / f64::from(n)`.

When requested, export one row for each complete typed legal action in native legal order:

```json
{
  "move_id": 17,
  "policy_idx": 17,
  "visits": 6,
  "q": 0.125,
  "q_source": "fresh_edge_w_over_n",
  "materialized": true
}
```

For an unvisited action use `visits:0`, `q:null`, `q_source:"unvisited"`; preserve whether its edge was materialized. An absent materialized edge is not evidence of a zero action value. Current154 config inherits `pw=None`, so ordinary root expansion materializes the full legal support, but the schema should not confuse support with materialized edges.

Top-level score metadata:

- `root_action_scores_perspective: "current_player_at_queried_state"`
- `root_action_scores_precision: "f64_sum_over_integer_visits"`
- `root_action_scores_source: "fresh_native_root_edge_statistics"`
- `root_action_scores_unvisited_imputation: "none_native"`
- legal-action count and visited-action count, allowing direct coverage calculation.

Typed move identity is primary; `policy_idx` can alias, notably in Chess960. Keep separate typed rows and let the explicitly frozen Python class/alias rule operate on them. This export uses only existing root statistics and generates no additional evaluator calls. Perform extraction before the arena is dropped and include its CPU in the post-stop cost.

Python may create a finite-search proxy using visited Q and an explicitly declared root-value fill for unvisited actions. Record reference model identity, budget, realized work/CPU, imputed fraction, and alias rule. Native scores and the filled proxy are not certified true action values or confidence bounds. The gap-hinge theorem applies to its declared qhat; translating it to true game regret needs additional error assumptions.

## 6. Minimum meaningful validation after R10

No tests listed here have been run for154. These are implementation acceptance tests, not present PASS claims.

1. Preserve the existing153 fixed-logical per-iteration graph/policy/chosen/value equivalence tests and affected152/state regressions without changing their expected contracts.
2. Controlled-clock controller tests: inherited start is not reset; CPU/physical/logical precedence and simultaneous flags; finite logical stop with terminal/free simulations; threshold-crossing quantum arithmetic. Separate these deterministic tests from actual process-CPU integration evidence.
3. Actual CPU integration: tiny positive budget returns the mandatory root result with zero simulations and explicit root-minimum overrun; a larger budget records at least one completed nonpreemptible quantum; no exact nanosecond or speedup assertions. Root-inclusive physical and logical limits must hold in both cases.
4. Gate-off lifecycle: warm resident memory, snapshot exact records/IDs/capacities/tier/use metadata, run gate-off, verify zero recall/journal activity and an identical resident snapshot, then gate-on demonstrates a compatible hit. The scratch fresh path and gate-off path must have identical deterministic logical behavior under a test stop schedule.
5. Exact identity: changed model bytes and changed complete typed history/config cannot hit an old incompatible record. The old153 identity/lifecycle tests remain relevant because154 reuses the same store/observer semantics.
6. Action-score sign: a controlled one-ply leaf value and a two-ply case verify root-perspective W/N; unvisited rows remain null; full legal support and typed identities are preserved; policy-index alias fixtures retain both rows; output changes no evaluator counters.
7. Protocol terminal/zero/invalid-budget tests: no terminal model read, correct empty score arrays and zero search work, invalid nonpositive caps rejected before model loading, required fields explicit, and old153 responses unaffected.
8. Actual native smoke across the six game families, then the declared23-lane integration where needed. Real lifecycle and performance evidence must retain its exact source/binary hashes; do not reuse153 outcomes as executed154 outcomes.

## 7. Handoff and remaining decisions

Confidence is high for the source seam, clock boundary, edge-Q sign, and identified work performed by153. CPU savings from gating, quality at comparable full CPU, and generalization to new panels remain unresolved until frozen154 experiments execute.

Before implementation, R10 should freeze parser limits, exact reason/receipt names, terminal not-applicable field representation, the gate's Python transforms/training split/threshold, optional score-export behavior, and the complete-cost matching estimand. The intended next module is implementation in the new154 worktree after that freeze, followed by focused verification and root-owned publication. No further source change is needed or authorized during this design handoff.
