# QUARTZ `v1.0.0-quartz-origin173` 프로덕션 릴리스 노트

- **릴리스 태그**: `v1.0.0-quartz-origin173`
- **최종 판정**: **`PRODUCTION_RELEASE_APPROVED`**
- **릴리스 바이너리 (`mcts_demo`) SHA-256**: `c332c7a7ff5726ae4187a4f7ca3e234fe8010fa93c0083ce315008c37372e118`
- **동결 프로덕션 게이트 (`G_PROD_01..G_PROD_08`)**: `8/8 PASS` (`51/51` 조항 통과, 임계값 완화 없음)
- **독립 적대적 감사 수렴 결과**: `3 / 5`회차 수렴 (`P0 = 0`, `P1 = 0`, `P2 = 0`, 12/12 결정론적 감사 벡터 PASS, 독립 읽기 전용 서브에이전트 승인)

## 주요 개선 및 성과

1. **전 게임 공유 프로덕션 컨트롤러 (`ControllerMode166::QuartzProd`)**:
   - 게임별 Optuna 튜닝 및 교사-학생 증류(`I9=0`) 없이 7개 게임 패밀리 / 9개 레인에 단일 수학적 MCTS 컨트롤러 적용.
   - 분기수 비례 FPU 감소(`fpu_for_cardinality173`)와 Killer-Witness 루트 1-ply 패배 체(`sieve_root_1ply_losses173`) 도입으로 넓은 분기 보드(오목 15x15, 체스 등)에서 비효율적 탐색 분산 제거 및 소분기 보드(Connect4/TicTacToe/Othello6) 회귀 방지.
2. **2,560게임 동일 평가기 `HardBudget(8000 us)` 아레나 압승**:
   - `suite1` (`wide169` vs `FixedV5Eb`): `0.6328`
   - `suite2` (`combo171` vs `FixedV5Eb`): `0.6211` (`gomoku15_omok 1.000`, `chess 0.758`, `gomoku7 0.844`)
   - `suite3` (`combo171` vs `BudgetAlloc`): `0.6021` (`+10.21 pp`)
   - `suite4` (`gen2_173` vs `FixedV5Eb`): `0.5709`
   - `suite5` (Rapfi NNUE Freestyle): `0.5864` (`149W / 21D / 102L`, 기존 `0.4853` 블로커 완전 해소)
   - `suite6` (Rapfi NNUE Fair Opening): `0.6268` (`159W / 23D / 90L`)
   - **4-컨트롤러 Anchor-Free Whole-History BT-MLE (`CKPT_COMBO171`)**: `QuartzProd` vs `FixedV5Eb` = **`+92.92 +/- 11.78 Elo`** (`95% CI [+69.83, +116.01]`), `0/36` 레인 실패, `0` `block0` 초과, `0` `>12 ms` 질의.
3. **교사 없는(`I9=0`) 다세대 `all7` 공진화 학습**:
   - 7/7 활성 종국 패밀리 동시 학습 (18개 체크포인트, 36개 셀프플레이 패널), 누수 0건.
   - 동일 평가셋 기준 `Gen0` (`MSE 0.88024, CE 2.28863`) -> `Gen1` (`0.68538, 1.91838`) -> `Gen2` (`0.65861, 1.84521`) 개선 및 5종 인과 개입 검증 통과.
4. **3회 수렴형 적대적 감사에서 발견·수정된 핵심 실전 결함**:
   - `AUD-01 (P0)`: Rapfi freestyle `0.4853` 실패 -> FPU + Killer-Witness 체 + `rapfi_guard_pad=300 us`로 `0.5864` 회복.
   - `AUD-02 (P1)`: `tactical_certificate_counted`의 `Go 19x19` 77배 지연(`76.67 ms`) -> 조기 종료 도입으로 `0.78 ms` 달성(98배 단축).
   - `AUD2-01 (P1)`: `mcts_server_parsers.rs` `jarr()`의 RFC 8259 표준 공백(`"board": [...]`) 미처리로 인한 빈 보드 폴백 결함 수정 및 라이브 `json.dumps` 강제수 검증 추가.
   - 그 외 `AUD-03..08`, `AUD2-02` 전수 해소 및 동일 최종 바이너리(`c332c7a7...`) 기준 100% 증빙 재생성 완료.
