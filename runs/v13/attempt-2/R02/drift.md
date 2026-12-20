# R02 Drift Audit

- Inherited 1517 historical lineage rows (Origin165–174, v1.1, opt_v12) and added 10 v1.2 audit + v1.3 literature/hypothesis rows.
- Explicitly distinguished withdrawn `C14` vs `C14R`, `M03 29e139cb` vs `a704a52a`, `S` (runtime) vs `F` (Fixed), and gap `opt_v12:C6`.
- Duplicates in historical rows: 0. Teacher-transfer rows quarantined (count=309).
- New hypothesis `H-R02-PHYS-KEY`: physical-key dedup + fixing `us` cost key + I9 teacher exclusion.
- Verdict: PASS.
