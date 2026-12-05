# Origin156 native wire proposal for the R10 freeze

Status: design only, pending the parent's R10 implementation signal. This supplements `DESIGN156.md` without changing its reviewed bytes. Production/Git/remote mutation is still on hold.

## Arms and bindings

| Arm | Gate kind | Admission | Trace update |
|---|---|---|---|
| `cpu_fresh156` | None | False | None |
| `cpu_memory156` | None | True | None |
| `cpu_gate156` | Static155 | Learned score or revival | None |
| `cpu_gate_bypass156` | Static155 | Forced false, after paid inference | None |
| `cpu_gate_memory156` | Static155 | Forced true, after paid inference | None |
| `cpu_trace156` | Trace156 | Learned score or revival | Once on success |
| `cpu_trace_blind156` | Trace156 | Learned score or revival; trace inputs zero | Once on success |
| `cpu_trace_bypass156` | Trace156 | Forced false, after paid inference | Once on success |
| `cpu_trace_memory156` | Trace156 | Forced true, after paid inference | Once on success |

Static paid arms accept model/gate/model_gate scopes. With model scope, the gate is read per query; with gate scope, the model is read per query. Trace and trace-blind/forced modes require model_gate scope. Main F/M use model scope; main G/T/B use model_gate. Every forced paid mode retains header construction and gate inference; trace forced modes retain the trace recurrence too.

## Binding request and response

```json
{"cmd":"bind156","session_id":1,"state_version":0,
 "scope":"model_gate","model_path":"/frozen/model.bin",
 "gate_path":"/frozen/gate.json"}
```

`model_path` is required only for model/model_gate and forbidden for gate scope. `gate_path` is required only for gate/model_gate and forbidden for model scope. The current session's encoder and action dimension are validated at bind. A successful replacement is atomic and creates a new server-issued handle. Bind preserves the general query ordinal and resets binding-local trace/event state. A failed bind preserves the previous binding and all of those counters.

The response keeps the existing top-level state152 envelope, `session_id`, `state_version`, `ok`, `operation_process_cpu_ns`, `operation_wall_ns` and `cpu_clock`. It adds top-level `binding_id` and the object `binding156` with these exact fields:

```text
schema                         "quartz_binding156_v1"
status                         "bound" | "skipped_terminal"
binding_id                     unsigned integer | null
scope                          "model" | "gate" | "model_gate"
model_bound                    bool
gate_bound                     bool
model_bytes                    unsigned integer
model_digest                   string | null
model_digest_kind              "fnv1a64_noncryptographic_bytes_index" | null
model_source_path              string | null
gate_artifact_bytes            unsigned integer
gate_artifact_digest           string | null
gate_artifact_digest_kind      "fnv1a64_noncryptographic_bytes_index" | null
gate_source_path               string | null
gate_schema                    string | null
gate_feature_schema            string | null
query_index156                 unsigned integer
trace_event_index              unsigned integer
trace_state                    [number, number]
trace_reset                    bool
replaced_binding_id            unsigned integer | null
binding_process_cpu_ns         unsigned integer
binding_wall_ns                unsigned integer
bound_source_bytes             unsigned integer
bound_numeric_parameter_bytes  unsigned integer
```

The digests are precomputed display indices, not equality witnesses. Complete owned source bytes are the native identity; the campaign independently records SHA-256. `bound_numeric_parameter_bytes` counts decoded weight/bias scalar storage and excludes strings, JSON metadata, allocator capacity and Rust container overhead. Source bytes and scalar arrays coexist and both count. Actual RSS and full process cost remain separate required observations.

On a terminal bind, no files are accessed and no replacement occurs. Return `status="skipped_terminal"`, `binding_id=null`, zero newly bound bytes/timers where applicable, `trace_reset=false`; expose the preserved current trace/event/ordinal state without making a new binding. Terminal search itself requires no valid binding handle.

## Search request and response

```json
{"cmd":"search","session_id":1,"state_version":0,
 "arm":"cpu_trace156","binding_id":1,
 "iters":4096,"logical_limit":8,"cpu_budget_ns":1000000000000}
```

A path override for a bound component is rejected on a nonterminal search. For an unbound component of a valid declared scope, its per-query path is required. Requests cannot supply admission, trace, fast weights, evaluator plastic state or an alternate binding's identity.

The existing search and memory receipts are retained, including fresh live N/W/M2, physical/logical/stopping counters, root scores where requested and current evaluator compatibility. New controller output is at `response.search.controller156`. It reuses the existing155 common field names:

```text
feature_schema, raw_header,
feature_vector_before_blinding, feature_vector_used,
header_cpu_ns, gate_artifact_load_cpu_ns, gate_inference_cpu_ns,
learned_score_ms, controller_query_index, controller_next_query_index,
controller_applicable, learned_memory_admit,
revival_due, revival_selected, revival_period, revival_phase,
routing_override, memory_admit, gate_artifact_digest,
gate_artifact_digest_kind, gate_artifact_bytes,
evaluator_identity_scope, terminal_has_no_admission,
diagnostic_timers_nested_not_additive, original_clock_start_retained
```

It adds:

```text
binding_id, binding_scope, model_bound, gate_bound,
trace_before, trace_proposed, trace_after,
trace_event_index, trace_next_event_index, trace_updated
```

Static features have length12; active trace features have length14. For blind trace inference only the last two entries of `feature_vector_used` are zeroed. Raw features and actual trace state remain observable. Trace indices are binding-local, zero based. General controller query indices are session-local, zero based, and unchanged by rebind. Revival uses the general index at period16/phase0. Forced modes report the applicable forced override and do not falsely report revival as the cause of admission.

F/M/static successful queries do not change the binding's trace/event state. A successful active trace query commits exactly one provisional state and increments the event index. A terminal query increments only the general query ordinal and reports no admission. Checked counter overflow and invalid request preflight occur before file or resident-state work.

`response.search.model_load_policy` is `"bound_immutable_snapshot156"` for bound models and `"per_search_exact_bytes"` for the gate-only ablation. Bound model/gate per-query load timers are zero; they do not imply free setup. `binding156` plus the complete process cell charges the actual bind. The156 budget scope string identifies search-entry timing and the separately paid binding event, preserving the original CPU clock value used by the search rather than starting a later clock.

## Strict trace artifact schema

```text
schema               "quartz_gate156_paircorr14x7_v1"
feature_schema       "quartz_memory_header156_paircorr_v1"
base_feature_schema  "quartz_memory_header155_v1"
input_dimension      14
hidden_dimension     7
trainable_parameters 113
w1                   number[7][14]
b1                   number[7]
w2                   number[7]
b2                   number
output_units         "milliseconds"
routing_threshold_ms 0.0
revival_period       16
revival_phase        0
trace_pairs          [[4,5],[7,9]]
trace_decays         [0.5,0.9]
trace_normalization  "softsign_x_over_1_plus_abs_x"
trace_update_clock   "successful_active_trace_query"
trace_input_lag      1
metadata             optional JSON object, provenance only
```

Reject unknown top-level fields, wrong shapes/constants/units, nonfinite weights or inference intermediates. Static155 uses its unchanged parser/predictor and schema. Trace input is the previous trace; the provisional update comes from the current prequery header and commits only after successful search. No current-query result or cost enters the current decision.

The campaign's per-player dedicated processes/sessions can advance both native game states after each played move while retaining each player's own binding/trace. Rebind only for an actual model/gate change or an explicitly new episode; an alternating player's turn alone is not a reset event.
