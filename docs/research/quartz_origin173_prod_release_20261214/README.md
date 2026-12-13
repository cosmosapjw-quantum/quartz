# QUARTZ Origin173 — Production Release Promotion (`v1.0.0-quartz-origin173`)

## Verdict: `PRODUCTION_RELEASE_APPROVED`

- **Branch**: `release/quartz-origin173-production-20261214`
- **Base Commit**: `db9489446a1c32cfa7453cb148183d522ffba5d8` (Origin172)
- **Production Release Tag**: `v1.0.0-quartz-origin173`
- **Frozen Gate Spec**: `docs/production/PRODUCTION_GATES_SPEC.json` (`SHA-256 = 88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c`, `8/8` gates = `51/51` clauses PASS, zero threshold loosening)
- **Reproducible Release Binary (`mcts_demo`)**: `SHA-256 = c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118` (bit-identical clean `git archive HEAD` rebuild, portable runtime AVX2/FMA dispatch, no `-C target-cpu=native`)
- **Adversarial Release Audit**: Converged in `3 / 5` iterations (`P0 = 0`, `P1 = 0`, `P2 = 0`, `12/12` deterministic vectors PASS, independent read-only subagent `99a64f61` `APPROVED`)
- **Offline CPU Replay**: `verify173.py` verifies `98 + 91 + 27 + 2 + 2 + 2 = 222` immutable evidence inputs (`PANEL173.tar.gz` SHA-256 `b21c41199f5ec2a5d4f776213acde5e258ce0348d44216c19d683d0cf059c6aa`) byte-identically for `proofs173.json`, `lineage173.json`, `frozen_controller.json`, `descendants173.jsonl`, `replication.json`, and `decision.md`.

## Key Architecture & Production Controls

- **Production Controller (`ControllerMode166::QuartzProd`)**:
  - Activated via `QUARTZ173_PROD=1` or server JSON `"controller_mode": "quartz_prod"`.
  - Explicit mathematical MCTS controller (CPU `PlasticCTM` remains strictly an observer at `0.987 us/tick`).
  - Game-agnostic action-cardinality-scaled FPU reduction (`fpu_for_cardinality173`: `0.0` for `K <= 12`, linear ramp to `0.25` for `K >= 48`), Killer-Witness root 1-ply loss sieve (`sieve_root_1ply_losses173` + `pick_puct_among_safe173`), `tactical_certificate_counted` early-exit (`Go 19x19` warm latency `0.78 ms`, down from `76.67 ms`), symmetric TT pool reuse, Tier-(1,12,48) calibration, and Block-0 tail guard (`min_sims=2`).
- **Instant Rollback Controls**:
  - `QUARTZ173_PROD=0` or `"controller_mode": "baseline"` cleanly restores baseline search (`0` config leaks).
  - `QUARTZ163_TT_REUSE=0` disables TT pool reuse (`0 B` peak pool usage).
  - Legacy Origin165 `V5_eb` mode verified at `0/60` mismatches across 5 lanes.

## Headline Verification Metrics

| Gate | Scope | Verdict | Key Metric |
| :--- | :--- | :---: | :--- |
| `G_PROD_01` | Memory Safety, Joseph-RLS PSD & Isolation | **PASS** | `0` Rust failures; Cholesky `5.29e-14`; Frob `0.5000` |
| `G_PROD_02` | PlasticCTM AVX2/FMA & Exact Regret | **PASS** | `0.987 us/tick`; TTT `0.03125` vs `0.0625`; Oth6 `0.015625` |
| `G_PROD_03` | Clean-Archive Reproducible Build | **PASS** | Bit-identical `c332c7a7...`; portable AVX2/FMA |
| `G_PROD_04` | 9-Lane Parity, Key169 & HardBudget(8ms) | **PASS** | Max p95 `7.801 ms`; `0` `>12ms`; `0` `block0`; VRAM `1034 MiB` |
| `G_PROD_05` | Server Lifecycle, TT Cap & Rollback | **PASS** | `1,200` q; TT peak `26.97 MiB`; live 4 MiB cap `3,282` evicts; spaced-JSON OK |
| `G_PROD_06` | 2,560-Game Arenas & Teacher-Free `all7` | **PASS** | BT-MLE **`+92.92 +/- 11.78 Elo`**; Rapfi `0.5864 / 0.6268`; `0/36` lane fails; Gen2 MSE `-0.2216` |
| `G_PROD_07` | External Oracles & 8 Engine Coverage | **PASS** | OpenSpiel `1,000g` `0` err; `8` engines `152` probes `0` illegal; Renju `305` boards `0` err |
| `G_PROD_08` | Full Regression, Foundry & Replay | **PASS** | Rust `930` + Foundry `971` + Pytest `969` (`0` fails); `220+2` replay OK |

## Offline Reproduction

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./venv/bin/python docs/research/quartz_origin173_prod_release_20261214/verify173.py
```
