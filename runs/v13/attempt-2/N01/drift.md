# N01 Drift Audit (attempt-2)

- Recomputed v1.2 lineage (`15f3a1986` -> `7241ad0c` P1-P4 -> Origin165-174 -> `2cf67f9b`).
- v1.2 receipts scanned: 61 across {'attempt-1': 20, 'attempt-2': 2, 'attempt-3': 2, 'attempt-4': 5, 'attempt-5': 11, 'attempt-6': 2, 'attempt-7': 19}; attempt-7 raw manifest entries: 1184.
- A01 v1.2: verdict=PRODUCTION_RELEASE_APPROVED, clauses=51, P0=[], P1=[].
- Worst v1.2 C08 P8 spike recomputed from raw: i=6 gomoku15_omok rtt=1620.660ms prefetch0=1619.628ms.
- Recomputed M01 36x8 CPU scaling failure: {"cost_npz": "attempt-1/M01/raw/cost.npz", "n_total": 36, "n_train": 18, "n_val": 9, "n_test": 9, "scale": 0.8508006456009385, "val_mae_parent_us": 84.36, "val_mae_child_us": 105.02690562173385, "val_rmse_parent_us": 186.78447213146114, "val_rmse_child_us": 262.3515562962629, "val_underpred_parent_pct": 42.857142857142854, "val_underpred_child_pct": 68.25396825396825}.
- Historical v1.3 recomputed: 159 journal events, 97200 completed games across 5 strata.
- Defects verified in raw data: `k4 Gen2-174_low` ambient CPU=18.4% (>5%), `k9 Combo171_low` ambient CPU=15.66% (>5%), `k9 Combo171_shared` `gt100ms_rc=5`, `attempt-12/C08` shared CPU duties=[0.7003880812990484, 0.6933026460834258].
- Scope separation enforced: search vs request P8, CPU instructions vs P2 nn_evals_per_move, C14 vs C14R, historical DONE != release approval.
- Verdict: VERIFIED (audit baseline sealed; zero approval carried over from historical DONE).
