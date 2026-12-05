# Origin156 research frontier derived from the completed155 pilot

Status: proposed next cycle; no156 experiment, fitted model or performance increment is claimed here. The frozen155 outcomes stay unchanged. This plan is conditioned on RESULTS155.json SHA256 `8d5bdd229507c751a0b8651dfa2f21eca25eb866ebb130687659ed6bbdb85041` and CLOSING_DIAGNOSTICS155.json SHA256 `a322cb340d5a0e4d23ea7e6a5a12293290a29492b5b169b4894453eb05a7efff`.

## 1. First implementation target: amortized immutable gate binding

The actual155 paid path in `src/mcts/memory155.rs` reads and parses gate bytes on each applicable query. G/M complete-cell CPU ratios are1.0278428804 at fixed logical work and1.0223899980 under the CPU threshold. These observations justify testing gate-binding overhead; they do not prove that gate loading alone caused the differences.

Introduce an explicitly bound gate handle at session/model-context initialization. It must bind exact immutable gate bytes, feature schema, parsing/version contract, and declared inference arithmetic. A request changing that handle must perform and charge validation again. Reusing an unchanged filesystem path or mtime without content identity is not a valid binding. Preserve terminal requests that require no model/gate loading, explicit paid-bypass and forced-memory controls, controller ordinal semantics, and model/evaluator identity separation. Count binding CPU in full setup and complete-cell comparisons. Compare cold-start cells and declared long-lived sessions as different deployment units.

Acceptance: exact frozen-logical policies/values/legal decisions, no stale payload or historical visit import, actual binary/model/gate digest agreement, and no undisclosed startup cost. Promotion requires a new heldout timing panel, full measured costs and independent game evidence under the chosen resource estimand. Do not promote from155's geometric G/F ratio alone; its fixed-logical additive mean saving is negative.

## 2. Learning target: make the protected correction cheaper

P improved heldout base CE+MSE by0.002742140491803487 versus G in the small pilot, while its measured fit CPU was5.6462 times G. Its4416 extra head-gradient calls and archive/serialization work identify measurable cost categories, not an attribution proof. Preserve the current post-base comparator and serialized nonincrease guard while testing reuse of immutable hidden features, exact inactive-hinge certificates, and smaller policy-head correction schedules.

An inactive hinge certificate must cover the whole proposed segment and tied maxima; a selected zero gradient alone is insufficient. Any scheduling or approximation changes the algorithm and needs a new source-bound experiment. Report production-compute and research-instrumentation costs with an identical logging policy across compared arms; never remove logging only from P to manufacture an advantage. A direct P/G strength comparison, multiple fresh openings and new seeds are needed before turning the local training guarantee into a strength claim. The current P/D game interval includes zero.

## 3. Memory target: paid episode value and delayed revival

Preserve evaluated payloads and eligible retired prefixes as reusable memory while resetting live N/W/M2. Price the initial retention investment and future reachable reuse together, using the R04 finite-horizon model as a controlled starting point. The observed external G route had only11 eligible-prefix queries among1241 paid queries; a larger retained store alone does not establish useful demand coverage.

Test a past-only normalized fast/slow demand feature and a need-times-gain retention target. Keep controller state distinct from evaluator state. The R09 recurrence is an inexpensive mathematical reserve; it is not the coupled multiscale synaptic model or an SNN implementation. If causal off-policy cost estimation is introduced, log actual randomized propensities with both-arm positivity. The deterministic query0/16 revival rule supplies exposure, not those propensities.

A branch/merge witness must include complete rule/history/typed-action identity and evaluator identity. Recalled nodes may resume under the current root, but old visit statistics remain ineligible unless a separate theorem and implementation contract justify their use. A never-expanded pruned action has no saved neural evaluation to recall; store its identity as an unevaluated frontier item and charge its first evaluation when revived.

## 4. Neural temporal-state branch and its identity contract

CTM internal temporal computation, CMM/Plastic CTM state, LSNN neuronal adaptation and e-prop eligibility traces provide distinct design options. First compare a small controller-only recurrent or adaptive-trace model against the113-parameter static155 gate at equal measured total cost. Do not introduce a full plastic evaluator before solving exact evaluation identity.

For an evaluator whose output depends on mutable state phi_t, a valid cached result is a function of `(rule state, typed history, parameters, phi_t, numerical contract)`. A source-weight digest alone is insufficient. Either bind an immutable full evaluator-state snapshot, prove an output-equivalence relation for states, or invalidate/recompute. Controller-only adaptation that never changes the neural evaluator does not by itself invalidate a pure evaluator cache. These are correctness conditions, not a claim that storing every state is efficient.

Relevant primary sources, checked during155 closure:

- [Hay et al., Selecting Computations](https://proceedings.mlr.press/r10/hay12a.html): metalevel computation selection.
- [Sezener and Dayan, Static and Dynamic Values of Computation in MCTS](https://proceedings.mlr.press/v124/sezener20a.html): eventual action choice and value of computation.
- [Mattar and Daw, prioritized memory access](https://www.princeton.edu/~ndaw/md18.pdf): normative need/gain decomposition.
- [Sakana CTM](https://pub.sakana.ai/ctm/) and [CMM/Plastic CTM](https://pub.sakana.ai/cmm/): author architecture descriptions; no155 architecture replication.
- [Benna and Fusi, author preprint](https://arxiv.org/abs/1507.07580), published as [Computational principles of synaptic memory consolidation](https://doi.org/10.1038/nn.4401): coupled fast/slow synaptic memory. Abstract and mechanism description consulted; the paper's capacity theorem is not transferred to the155 store.
- [Bellec et al., LSNN](https://arxiv.org/abs/1803.09574): adapting spiking neurons and long/short temporal state. Abstract consulted.
- [Bellec et al., e-prop](https://igi-web.tugraz.at/PDF/248.pdf), [DOI](https://doi.org/10.1038/s41467-020-17236-y): selected mathematical sections describe gradient factorization into learning signals and eligibility traces. An approximate online learning signal is not automatically the exact gradient of a Quartz objective.

## 5. Runtime and evidence blockers to retain

Preserve both MoHex SIGSEGV prefixes as external-engine regression fixtures. Reproduce the minimal prefix under a separately versioned diagnostic/sanitizer build; classify a fix as engine/runtime work before rerunning a preregistered opponent panel. Do not turn the two failures into draws or replace only those games in155.

Keep the Japanese Go cycle-void distinct from censoring and engine failure. Preserve the C07 unchanged-source parallel policy-halt CI assertion and whole-repository Ruff failure. A clean focused155 test suite does not close full CI. Investigate the parallel halt's scheduling/visibility contract in a separate change with ancestor and current-source evidence; do not raise its threshold just to obtain green status.

Continue every new cycle with10 theory stages followed by10 coding stages, one corpus-scoped new candidate per stage, explicit inherited failure/component links, original-motivation watchdogs, context-locked evidence weights, stage publication, verified backups and deletion only of byte-verified superseded duplicates. The next cycle should prioritize the two concrete implementation targets above before widening the architecture search.
