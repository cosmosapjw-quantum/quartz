# QUARTZ Origin173 — Production-Promotion DAG (`R01–R10`, `C01–C10`)

- **Base Commit**: `db9489446a1c32cfa7453cb148183d522ffba5d8` (Origin172)
- **Branch**: `release/quartz-origin173-production-20261214`
- **Release Tag**: `v1.0.0-quartz-origin173`
- **Final Binary SHA-256**: `c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118`

## Theory & Contract Track (`R01–R10`)

| Node | Commit SHA | Status | Artifact / Proof |
| :---: | :---: | :---: | :--- |
| `R01` | `f474053ecafea411c48ea137ba0eb6c15f3eb10b` | DONE | Frozen `PRODUCTION_GATES_SPEC.json` (`88612c87...`, 8 gates / 51 clauses) & `common173.py` |
| `R02` | `30b84c3bd738b9808b6cf8a701acd45eb6c318d3` | DONE | Joseph-RLS PSD stability & PlasticCTM Frobenius clamp invariant |
| `R03` | `1b9cf7858bf3c4f34e8a142f2d956cb6ce289653` | DONE | Tier-(1,12,48) calibration & HardBudget(8ms) anytime stopping contract |
| `R04` | `7655ae9fcfe9b022ddd99032247218059b4b68a8` | DONE | 9-lane perspective / odd-ply invariance & 6-component `key169` collision bound |
| `R05` | `299f408da2f807814fc7bde03fd7e7382767eb3a` | DONE | Server TT pool atomic peak cap & instant rollback equivalence |
| `R06` | `ddb0eaae69491be14312d194abd5b320250c052e` | DONE | Same-evaluator powered arena design (2,560 paired games) & 4-ctrl BT-MLE gauge |
| `R07` | `4bd97ef8c225326bd4f3bd91675b7c9476caa9a1` | DONE | Teacher-free (`I9=0`) multi-generation `all7` co-evolution & causal intervention spec |
| `R08` | `a26421393beda9ae47d293fbe0116040ac4987c3` | DONE | External oracle parity matrix (OpenSpiel, 8 engines, Rapfi 305-board Renju) |
| `R09` | `44fa388bf86c13e9d86d0bc95527010d2479bd44` | DONE | 12-vector adversarial release audit & <=5-iteration convergent loop protocol |
| `R10` | `75fafb5e899d5aaa288747c87c9cfd2cabb4abe9` | DONE | Deterministic `theory173.py` -> `proofs173.json` (`R01..R10` all PASS) |

## Implementation, Verification & Release Track (`C01–C10`)

| Node | Commit SHA | Status | Artifact / Verification |
| :---: | :---: | :---: | :--- |
| `C01` | `7ac6a617b9bdb131fd2e15fa71422bd2e2230907` | DONE | Historical 220-input byte-identical baseline (`baseline.json`) |
| `C02` | `86988d5a385bba5d1d214bb1905988c9a2ed86fa` | DONE | `ControllerMode166::QuartzProd`, `QUARTZ173_PROD=1`, server `controller_mode` |
| `C03` | `b8c38d7e854f70d93851075f2208e3be3bc3ee02` | DONE | 1,392 -> 509 lineage quotient, PlasticCTM AVX2/FMA, exact regret (`G_PROD_01/02`) |
| `C04` | `63c3ec56fb6200755cc6bda820475cd6575ef0fd` | DONE | Clean-archive build, 9-lane parity, HardBudget(8ms) (`G_PROD_03/04`, `latency173.json`) |
| `C05` | `6b06369f87ecc9855e79df453735313bd77053e4` | DONE | Server lifecycle/TT peak/rollback + OpenSpiel/8 engines (`G_PROD_05/07`) |
| `C06` | `707b6ee97d1bec300e9ad6e3f26b0ff68eaeb000` | DONE | Teacher-free `all7` Gen0->Gen1->Gen2 (18 ckpts, 36 panels, `multigen_training173.json`) |
| `C07` | `2e0ba019e16103d5a79e054bb35a73bd2e6b0c44` | DONE | 2,560-game same-evaluator arenas & 4-ctrl BT-MLE (`arena_pairs.jsonl`, `arena_summary.json`) |
| `C08` | `d38bbcefa1182516755de132fcc1616bbbf6d4cf` | DONE | Full Rust/Foundry/Pytest regression (`c08_regression.json`) & `verify_production_gates173.py` |
| `C09` | `df9e1bc70cbd3e9540ca9e5901ad92e2836783ea` | DONE | 3-iter convergent adversarial audit (`P0=0, P1=0, P2=0`, `8/8 PASS`), `replication.json`, `decision.md` |
| `C10` | `HEAD (C10)` | DONE | `PANEL173.tar.gz` (222-input replay), release docs, `result.json`, tag `v1.0.0-quartz-origin173`, `RAW173` & `RESTORE173` |

## Next DAG State

- All 20 nodes (`R01–R10`, `C01–C10`) are **COMPLETE** and promoted to `v1.0.0-quartz-origin173`.
- Future post-1.0 research branches should fork cleanly from tag `v1.0.0-quartz-origin173` while preserving `docs/production/PRODUCTION_GATES_SPEC.json` as the release regression floor.
