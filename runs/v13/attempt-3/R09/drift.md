# R09 Drift Audit (attempt-3)

- Wrote 13 bidirectional traceability entries linking formulas -> Rust/Python -> worker events -> tests -> falsifiers.
- New invariant `H-R09-DIM-CONSERVE`: strictly separates `dispatched_rows` (states), `batches` (calls), `gpu_blocks` (controller blocks), and `padded_slots` (graph capacity).
- Verdict: VERIFIED.
