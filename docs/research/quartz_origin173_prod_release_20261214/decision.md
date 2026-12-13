# QUARTZ Origin173 최종 프로덕션 승격 판정 보고서

## 1. 최종 판정: **`PRODUCTION_RELEASE_APPROVED`**

- **게이트 통과 현황**: `8 / 8` (`G_PROD_01..G_PROD_08`)
- **최종 적대적 감사 잔여 이슈**: `P0 = 0`, `P1 = 0`, `P2 = 0` (총 `3`회 수렴 루프 완료)
- **프로덕션 바이너리 SHA-256**: `c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118` (clean `git archive HEAD` 재빌드 비트 동일 검증 완료)
- **동결 게이트 계약 SHA-256**: `88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c` (`R01/C01` 동결 이후 임계값 완화 `0`건)

## 2. 8대 프로덕션 게이트 검증표 (`G_PROD_01..08`)

| 게이트 | 범위 | 판정 |
| :--- | :--- | :---: |
| `G_PROD_01` | Memory Safety, Bounds, Joseph-RLS PSD & Observer/Cache Isolation | **PASS** |
| `G_PROD_02` | CPU PlasticCTM Observer AVX2/FMA Parity, Latency & Controller Exact Regret | **PASS** |
| `G_PROD_03` | Clean-Archive Bit-Identical Reproducible Build & Portable Runtime AVX2/FMA Dispatch | **PASS** |
| `G_PROD_04` | Full 9-Lane / 7-Family Perspective, Codec, Key169, Tier-(1,12,48) Parity & HardBudget(8ms) Latency | **PASS** |
| `G_PROD_05` | Production Server Lifecycle, Memory Cap, Rollback & Legacy V5_eb Non-Interference | **PASS** |
| `G_PROD_06` | Powered Same-Evaluator Arena Dominance & Teacher-Free Multi-Generation all7 Co-Evolution | **PASS** |
| `G_PROD_07` | External Rules Oracles & Engine Coverage (OpenSpiel Othello6/8, Chess SB4, Rapfi 305-Board Renju, 8 Engines) | **PASS** |
| `G_PROD_08` | Full Rust + Python Regression Suite, Idea-Foundry Feature Gate & Clean Replay | **PASS** |

## 3. 2,560게임 동일 평가기 `HardBudget(8000 us)` 아레나 & 4-컨트롤러 BT-MLE ELO

| 스위트 | 게임 수 | 매크로/승률 | W/D/L | G6 레인 실패 |
| :--- | :---: | :---: | :---: | :---: |
| `suite1_wide169_prod_vs_fixed` | 288 | 0.6328 | 151/80/57 | 0 |
| `suite2_combo171_prod_vs_fixed` | 576 | 0.6211 | 285/165/126 | 0 |
| `suite3_combo171_prod_vs_alloc` | 576 | 0.6021 | 276/161/139 | 0 |
| `suite4_gen2_173_prod_vs_fixed` | 576 | 0.5709 | 245/196/135 | 0 |
| `suite5_rapfi_nnue_free_prod_vs_fixed` | 272 | 0.5864 | 149/21/102 | 0 |
| `suite6_rapfi_nnue_fair_prod_vs_fixed` | 272 | 0.6268 | 159/23/90 | 0 |

- **4-컨트롤러 Anchor-Free Whole-History BT-MLE (`CKPT_COMBO171`, zero-mean)**:
  - `quartz_prod`: `+77.20` Elo
  - `budget_alloc`: `-12.19` Elo
  - `fixed_v5eb`: `-15.72` Elo
  - `budget_alloc_gpu`: `-49.30` Elo
  - **`quartz_prod` vs `fixed_v5eb`**: **`+92.92 +/- 11.78` Elo** (95% CI 하한 `+69.83`)

## 4. 교사 없는(`I9=0`) 다세대 `all7` 공진화 학습 (`Gen0 -> Gen1 -> Gen2`)

- **동시 활성 종국 패밀리**: `7/7` (`tictactoe, othello, connect4, hex, chess, gomoku, go`)
- **동일 무누수 평가 세트 (`spread` 헤드)**:
  - `Gen0`: MSE `0.88024`, CE `2.28863`
  - `Gen1`: MSE `0.68538`, CE `1.91838`
  - `Gen2`: MSE `0.65861`, CE `1.84521`
- **5종 인과 개입 검증**: `verified = True` (`slot_perm_max_dv = 3.09e-07`)

## 5. 적대적 감사 및 수렴적 수정 루프 이력 (`Iter 1..3`)

| 회차 | P0 | P1 | P2 | 8게이트 통과 | 조치 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| Iter 1 | 1 | 3 | 4 | False | Cardinality-scaled FPU (fpu_for_cardinality173), Killer-Witness root 1-ply loss sieve (sieve_root_1ply_losses173 + pick_puct_among_safe173), rapfi_guard_pad=300us, tactical_certificate_counted O(L^2) early-exit (Go19 76.7->0.78ms), symmetric TT pool reuse + GC isolation + Block-0 tail guard, controller_mode/Baseline/TicTacToe leak fixes, Tier-12 2x cold-start calibration, live Rust/pytest checks & 4 MiB live TT eviction |
| Iter 2 | 0 | 1 | 1 | True | Fixed mcts_server_parsers.rs jarr() RFC 8259 whitespace after ':' + Rust unit tests + live spaced json.dumps non-empty board server tests (ttt_win->2, g15_block->114); aligned coevol166.rs doc comments to 1,200 us local cap & 90/220 us scan guards; rebuilt final binary c332c7a7... and regenerated 100% of gate artifacts on this single binary |
| Iter 3 | 0 | 0 | 0 | True | Converged (8/8 G_PROD gates = 51/51 clauses PASS, 12/12 deterministic vectors PASS, independent read-only subagent sign-off P0=0/P1=0/P2=0 APPROVED) |

## 6. 미해결/부정적 결과 및 한계 투명 보고

- 실패 게이트 조항 수: `0` (없음)
- CPU `PlasticCTM`은 순수 observer 역할로 고정되며 최종 계산 결정은 명시적 수학적 MCTS 컨트롤러(`ControllerMode166::QuartzProd`)가 담당합니다.
- 모든 아레나는 100% 동일 평가기(`SHA-256` 일치) 조건으로 제한되었으며 교사-학생 증류(`I9=0`) 및 게임별 Optuna 튜닝을 일체 사용하지 않았습니다.
