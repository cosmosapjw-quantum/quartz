# Origin90 execution and resource ledger

This ledger reconciles locked execution receipts. It introduces no new experiment or controller change. Exact source, input, checkpoint and shard identities are in EXECUTION90.json.

## Evaluation calls and completed terminal games

| Lane | Small-NN calls | Rapfi NNUE calls | Games | Workers |
|---|---:|---:|---:|---:|
| SMOKE | 1,032 | 0 | 19 | 1 |
| TRAIN | 51,762 | 0 | 885 | 6 |
| CAL | 22,646 | 0 | 435 | 6 |
| TEST | 44,319 | 0 | 828 | 6 |
| ARENA | 246,230 | 0 | 5,376 | 6 |
| RAPFI_ARENA | 0 | 694,540 | 384 | 2 |
| LIVE_PARITY | 148 | 0 | 0 | 1 |
| PROFILE_RECORDING | 12 | 0 | 0 | 1 |

Primary TRAIN/CAL/TEST/ARENA small-NN calls: **364,957**. Including SMOKE, live parity and original profile recording: **366,149**. Rapfi: **694,540** NNUE evaluations. Completed terminal games: **7,927**.
The arithmetic sum **1,060,689** is a heterogeneous evaluation-event count. It does not represent an equal-cost compute, FLOP, wall-time or energy budget. Execution counts include actor and opponent; policy utility separately charges own evaluations.

## Resources and frozen evaluators

R01 records 24 logical CPU threads, 31 GiB RAM, 8.4 GiB available RAM and 154 GiB free disk. Primary NN jobs used six processes, Rapfi two; OpenMP/OpenBLAS/MKL were set to one thread. Existing CPU evaluators and host infrastructure were reused. No GPU workload or newly billed infrastructure is recorded. This describes the inspected execution path and start observation, not a billing audit.

| Checkpoint | SHA256 |
|---|---|
| 101 | 887b8b9d1861857824e1aec6ca46eb8c89551c7ea3af2774becdd905d661d211 |
| 211 | 6363a1205555df223970771e63fd87846b41172e8403e1a38e3983a989839dbb |
| 41 | d058771b43e948a9dec121be72bc0aa4228b2bdd9d1b52e55ccdc36626ca471b |

Native binary: c703940728ad620ca6d94d4b7df1b5e7abda3c1540297c5c70590a9cb1e89372. Rapfi MCTS binary: c87bba4b43554c7506e83adb5a54445373f0b9b1c772dfc777860f461364d2f5. Rapfi NNUE and bridge retain their recorded hashes. Opponents were same-checkpoint B32 and same-Rapfi B128. **Pretrained neural checkpoint weights were unchanged.**

## Profiler accounting

The original matched recording made 12 actual neural calls on eight unique roots. Two Rust processes each replayed 800 roots from those recorded responses; 1,600 replay roots add zero neural inference. Full allocation calls were 602,612 and compact 301,313. The measurement includes Rust startup, proof, tree, cache and JSON; external Torch allocations are excluded.
PROFILE90.log preserves the initial .gz versus actual .zst orchestration failure. Completed traces and recorded inputs were reused. HEAP90.json records successful profiler/print results. Packed transcript hashes and decompressed transcript hashes were checked as distinct identities.

## Data and MathHarness lineage

Original MathHarness ZIP: 937ddfd13e860162e6bf454d0b3178c64d34a59de5c0d1df98dc513020f678ee. Original extracted operators: 671884ede64dfe3bc883deaba9186692e0211e84ac0f781085febad3fa0a26c1. The actual cumulative proposal update used 1,282 historical roots, 330 families, 108,066 native program labels and 100 parents, generating six native mutation children. These are controller proposal weights, not pretrained NN weights.
Fresh on-occupancy data contain **170 eligible roots**, **649 own turns** including **479 exact-zero turns**, and **240 exact integer PDL equalities with FULL_G continuation**. TRAIN72 roots fitted rescue models; CAL35 roots selected GEOM. TEST63 roots remained held out for Origin90 selection.
Old off-policy observations were not pooled as exchangeable on-policy rescue labels. A next separately authorized cycle can reuse completed data as typed historical development while preserving original split labels and frozen Origin90 conclusions; new claims require new held-out families.

## Freeze and reproduction

MODEL90 and RAPFI_PLAN90 were frozen before holdout at **922e7733c3b5a20f5ef398ba3d50ff4572b82128**. Current bytes match that commit exactly. Completed experiments were checkpointed at **135be1c788f2dfcdfaa4ddea341a528bc0ecf9fa**.
The JSON contains source hashes, commands, evaluator paths, runtime, environment and all shard identities. Every archived shard hash and summed shard counter was checked; runtime and archival lock bytes match. Current pretrained checkpoint and runtime executable hashes match their frozen identities.
Collectors refuse overwriting existing shards. Reproduction should restore frozen sources/inputs and use a separately rebound runtime. This ledger construction made no new scientific run and wrote only EXECUTION90.json and EXECUTION90.md.
