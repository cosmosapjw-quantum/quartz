# QUARTZ Origin171 연구 종합 보고 (`N10` 독립 재현·조합 선택 및 `N12` 최종 결정)

- **연구 브랜치**: `research/quartz-origin171-combo-20261213`
- **작업 트리**: `/home/cosmosapjw/quantum/research/quartz_origin171_combo_20261213`
- **기반 커밋 (Origin170 검증 완료)**: `9ac6bf2d8b84ca125c47c24f1c205ab42e2a2417` (Origin169 기준: `4f2432294b7d32d5e6fd49d37c9f84a053f6da8e`)
- **최종 Production 승격 상태**: **`HOLD`** (기존 production `HOLD` 유지; 미복원 `G_PROD_02/04(full)/05/06`는 `NOT_VERIFIED`)

## 1. 핵심 연구 목적과 아키텍처 불변량
1. **DAG `N10` (`replication.json`) & `N12` (`decision.md`) 완결**: Origin170(`N03/N06/N07/N08/N09`)의 모든 산출물을 봉인된 새 시드·패널에서 독립 재현하고, `N09`에서 밝혀진 수당 경성 예산(`HardBudget(8000 us)`) 조기중단 결함을 **0-잔존가치 KKT 예산 비포기 수학 컨트롤러(`ControllerMode166::BudgetAlloc`)**로 해결한 뒤, 3×3 교차 Source × Head GPU 팩토리얼(108모델)과 동일 평가기 2,144판 실시간 쌍대 대전으로 조합 선택과 최종 결정을 확정했다.
2. **엄격한 원 저장소 불변량 유지**:
   - CPU `PlasticCTM`은 **관측기(observer) 전용**으로 유지하고, 최종 계산 배분 및 수 선택(`Tie162::Eb`)은 명시적 수학 컨트롤러가 수행한다.
   - **Teacher-student distillation 완전 배제 (`I9 = 0`)**, 전 게임 공유 신경망/알고리즘 유지, 게임별 Optuna 튜닝 금지.
   - 모든 실시간 대전 쌍(2,144판)은 양 진영이 **동일 SHA-256 평가기**만 사용한다.
   - 게임 규칙 변경 없음 (`I_rule_parity`: Go9 `src/games/go.rs:1602-1631` 비패스 구조는 진단만 기록).

## 2. 주요 코드 변경 및 단위·회귀 검증 (`C02`–`C05`)
- `src/mcts/controller166.rs`: `ControllerMode166::BudgetAlloc` (`"budget_alloc"|"alloc"`) 및 `focus_done: u32` 카운터 추가. 잔여 시간 `remaining_ns > 0`인 동안 절대 `Stop`을 반환하지 않고, 성숙 하한(`blocks_done >= 4`), 광역 탐색 하한(`focus_done * 3 <= blocks_done`), 상위 2수 접전 SNR 구간(`0 < gap_12 < 1.25 * max(top1_std, 0.02)`), 한계 수익률 우위(`r1 > r0 + 0.02`) 및 컨포멀 OOD 안전 폴백 조건 하에서만 `FocusTop2Block`을 호출(단위 테스트 3건 추가).
- `src/mcts/coevol166.rs`: `exact_regret` CLI에 대칭 `"hard"` 경성 예산 플래그 추가(단위 테스트 1건 추가).
- `docs/research/quartz_origin171_combo_20261213/worker171.py`: 임의의 `fit171_*.pt` 체크포인트 로드를 지원하는 `DeployReader171` 및 `load_checkpoint_file` 구현.
- **빌드·테스트·교차 검증**:
  - `cargo build --locked --offline --release` (오류 0, 신규 경고 0; 바이너리 SHA-256 `3526763a7083f251...`).
  - `cargo test --locked --offline --release`: **907 passed / 0 failed** (89 ignored); `--features idea-foundry`: **948 passed / 0 failed** (89 ignored).
  - `G_PROD_07` OpenSpiel Othello6/8 (`0/500`, `0/500` 불일치), `SB4` Chess 500판 (`0` 불일치), 외부 8개 진단 엔진 19셀×8루트=152프로브 (`150` 합법수, `2` GNU Go 기권, 불법수 `0`, 오류 `0`).
  - 9레인 GPU Wire parity (`json_unix` vs `bin_io_fast_unix`): 최대 오차 `0.00e+00` (`<= 1e-4`), Graph vs Eager `<= 1e-4`, 거짓 캐시 히트 `0`.

## 3. 정량 결과 요약 (`N10` 3대 독립 엔드포인트)
1. **지연(`latency`) — 연구 브랜치 채택 (`PASS_ADOPT_RESEARCH_BRANCH`)**:
   - `C04` 게이트(`BudgetAlloc` vs `FixedV5Eb`): 전 7패밀리 `p95 <= 7.81 ms`, `>8ms` `1/1,136 (0.088%)`, Block-0 초과 `0`, 시뮬레이션 수 대칭 회복.
   - `C08` 2,144판 `64,858`수 전체: `>8ms` **`61/64,858 (0.0941%)`**, Block-0 초과 `2`건, **5개 스위트 전부 전 패밀리 `p95 <= 8.0 ms` 통과**.
2. **계보 압축 및 정확 후회량 회복 (`C03`)**:
   - `1,352`개 계보 규칙(`1,331` Origin170 + `21` Origin170 단계)을 행동 시그니처로 몫공간 압축 → **`505`개 고유 시그니처** (`847`개 중복 제거).
   - 대칭 `HardBudget(4000 us)` 정확 단순 후회량(64국면/레인): TicTacToe `fixed 0.0625`, `signed_switch 0.3125`, **`budget_alloc 0.0625`** (100% 회복); Othello6 `fixed 0.0938`, `signed_switch 0.3125`, **`budget_alloc 0.0938`** (100% 회복).
3. **학습 3×3 교차 GPU 팩토리얼 (`C06`–`C07`, 2,664판 봉인 패널 + 108 GPU 체크포인트)**:
   - 4개 봉인 패널×9레인×3출처 = `2,592` 본대국(`2,078` 종결) + `72` 확장 Chess(`alloc 24/24`, `fixed 23/24`, `signed 15/24`); 합집합 훈련+D4/Z2 대칭 궤도 중복 제거로 `11,784` 정확 중복 + `360` 추가 대칭 누출 제거.
   - 3×3 셀 평균 (`common5` / `common4` / `policy CE`):
     - `alloc_mean`: **`0.77236`** / **`0.70103`** / `2.65135`
     - `alloc_spread`: **`0.77573`** / **`0.70831`** / **`2.62951`** (`rot_dv=0.2427`, `dis=col=0.2795`)
     - `alloc_matched_mean`: `0.81874` / `0.73693` / `2.62747` (`rot_dv=0.0000`)
     - `fixed_spread`: `0.80362` / `0.73188` / **`2.62094`** (`rot_dv=0.3086`, 확장 Chess `1.083` 최저)
     - `fixed_mean`: `0.87682` / `0.82794` / `2.63198`
     - `fixed_matched_mean`: `0.91618` / `0.88131` / `2.65273`
     - `signed_mean` / `signed_spread` / `signed_matched_mean`: `0.86739` / `0.87491` / `0.92869` (`CE 2.734–2.756` 최악)
   - 직교 주효과 1위: Source `alloc` (`-0.0593` c5, `-0.0599` c4, `-0.0372` CE), Head `spread` (`-0.0302` c5, `-0.0380` c4, `-0.0046` CE).
   - 파레토 조합 선택(`COMBO_PARETO_ADOPT_RESEARCH_SUBADDITIVE_INTERACTION`): `alloc_spread`는 베이스라인 `fixed_mean`을 3/4 패널에서 가치·정책 모두 지배(`-0.10110`/`-0.11963`/`-0.00247`, 5/5 LOFGO 음수), 단독 `fixed_spread` 대비 3/4 패널 가치 우위(`-0.02790`/`-0.02357`, 5/5 LOFGO 음수; 정책 CE `+0.00857` 미세 절충), 파라미터 대조 `alloc_matched_mean` 대비 3/4 패널 우위(`-0.04302`), 단독 `alloc_mean` 대비 비가산적 상호작용(`+0.01697`)으로 가치 동급(`+0.00336`)·정책 CE 개선(`-0.02184`). `SignedSwitch` 출처는 기각(`+0.07129` c5, `+0.13483` CE).
4. **동일 평가기 실시간 쌍대 대전 (`C08`, 2,144판 under `HardBudget(8000 us)`)**:
   - `suite4` (`BudgetAlloc` vs `SignedSwitch`, Wide169, 288판): **`0.6875`** (`158W/71D/59L`, 95% CI `[0.6337, 0.7118]`, 검열 `[0.5848, 0.7902]`, `SUPERIOR_PASSED`).
   - `suite1` (128K, 576판): `0.4877` (95% CI `[0.4731, 0.5043]`, N09 `0.278`에서 완전 회복).
   - `suite2` (Wide169, 576판): `0.5006` (95% CI `[0.4878, 0.5148]`, N09 `0.301`에서 완전 회복).
   - `suite3` (봉인 Origin171 `alloc_spread`, 576판): **`0.5078`** (`208W/167D/201L`, 95% CI `[0.4922, 0.5208]`, 패배 레인 0개).
   - `suite5` (공유 Rapfi NNUE `gomoku15_free`, 128판): `0.4531` (`52W/12D/64L`, 95% CI `[0.4062, 0.5000]`, 경계 동급).
   - 종합 판정: **`PARITY_RECOVERED_VS_FIXED_NOT_SUPERIOR`** (`HOLD` 유지).

## 4. 오프라인 재현 및 검증 명령
```bash
./venv/bin/python -B docs/research/quartz_origin171_combo_20261213/verify171.py
```
`OBSERVATIONS(98) + PANEL169(91) + PANEL170(27) + PANEL171(2) = 218`개 입력을 임시 디렉터리에서 CPU 전용으로 재생하여 `proofs171.json`, `lineage171.json`, `frozen_controller.json`, `descendants171.jsonl`, `replication.json`, `decision.md` 6종을 바이트 단위로 동일 검증한다.
