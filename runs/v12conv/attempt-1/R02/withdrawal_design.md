# Withdrawal events that keep the wrong approval on record (R02 design)

## Problem

`v12/history.jsonl` (read-only run directory) holds two records for the first form of C14, binary
`13580c76…`: `c14` (gate against C11) and `c14_vs_v110` (gate against v1.1.0), both with
`accepted_equivalence: true`. That flag came from CPU-only checks (AutoSim, CPU decision parity, observer
checksums), which never read the Go board history. The production GPU path reads it, and the GPU-path A/B
found 26 of 64 go9_cn virtual-clock requests with a different root value (6 with a different move). The
candidate was replaced by `574ea560` (binary `c03737a4…`, "C14R"). Any consumer that reads the history as
it stands, such as a weight update that rewards accepted candidates, still sees C14 as a success.

Rewriting the two lines would erase what the gate said at the time. The design keeps them and adds events.

## Event log

`events.jsonl`, append-only, one JSON object per line:

| Field | Meaning |
|---|---|
| `event_id` | SHA-256 of the canonical JSON of all other fields (sorted keys, no spaces) |
| `prev` | `event_id` of the previous line (hash chain; the first line has `null`) |
| `ts_utc` | time of writing |
| `subject` | `{kind: candidate \| evaluation \| weights, id}`; ids are lineage ids (`opt:history:c14`, `opt:C14R`, …) |
| `type` | `PROPOSED`, `EVALUATED`, `ACCEPTED`, `WITHDRAWN`, `SUPERSEDED`, `REINSTATED` |
| `refs` | event ids this event acts on; a `WITHDRAWN` must name the `ACCEPTED` (or implicit) event it withdraws |
| `evidence` | list of `{path, sha256}`; for a historical record, the SHA-256 of its exact line in `history.jsonl` |
| `reason` | one sentence |

Each existing `history.jsonl` line counts as an implicit `EVALUATED` event, plus an implicit `ACCEPTED`
when `accepted_equivalence` is true; its id is the SHA-256 of the raw line, so the original text stays the
evidence.

## Folding rule (what every consumer must do before using a record)

`status(subject)` is the type of the last `ACCEPTED`, `WITHDRAWN`, `SUPERSEDED` or `REINSTATED` event for
that subject, in log order, after verifying the hash chain. A consumer that sees a broken chain, an unknown
`refs` target or a `WITHDRAWN` whose evidence digest does not match stops with an error. Consumers:

1. `tools/v12/evaluate_candidate.sh` (C05): `accepted_equivalence` also requires the GPU-path A/B with
   `include_visit_probs: true`, both checkpoints, and every decision field present and valid on both sides.
2. The MathHarness weight update (`tools/quartz174/mutate.py:compute_clone_normalized_mathharness_weights`,
   C05): withdrawn subjects give no success reward; the cost, correctness and learning signals are kept as
   separate inputs; confirmatory data never enter the weights.
3. Report generators: a withdrawn result is shown as withdrawn next to its original value.

## Events to append in C05

1. `WITHDRAWN` for `opt:history:c14`, refs = implicit `ACCEPTED` of that line, reason = GPU-path A/B 26/64
   go9_cn mismatches; spare-slot ring not exact under nested in-place moves.
2. `WITHDRAWN` for `opt:history:c14_vs_v110`, same reason.
3. `PROPOSED` and `EVALUATED` for `opt:C14R` (commit `574ea560`, binary `c03737a4…`), a new subject, so C14R
   never inherits C14's records.
4. `SUPERSEDED` for the GPU-path A/B results recorded without visit distributions (`opt:gpu_ab:*`), reason =
   `include_visit_probs` was never sent; they stay as evidence for the other fields only.

## Tests (C03, written before the fixes)

Reusing the old `ACCEPTED` after a `WITHDRAWN`, a tampered line (chain break), a `WITHDRAWN` without
`refs`, and a weight update that counts a withdrawn subject as a success must each be rejected.
