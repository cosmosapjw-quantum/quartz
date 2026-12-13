# QUARTZ Origin170 — 대형 보드 GPU 추론·MCTS 지연 개선 및 통합 검증 (N00–N09, N11)

> **최종 승격 판정: `HOLD`** (기존 production `HOLD` 유지; 미복원 Origin167 게이트 `G_PROD_02/04(full)/05/06`는 `NOT_VERIFIED`, N09 `HardBudget(8ms)` 실시간 대전에서 `signed_switch` 조기중단 손실 확인).

## 1. 기준선 및 실행 환경
- **기준 커밋(Origin169)**: `4f2432294b7d32d5e6fd49d37c9f84a053f6da8e` (트리 `ffa1399b066c44d41ea0864f0a98ebc9eddf9859`, 기준 worktree `/home/cosmosapjw/quantum/research/quartz_origin169_option_20261212` 무변경 보존)
- **연구 브랜치**: `research/quartz-origin170-latency-20261213` (20개 순차 커밋: 이론 `R01–R10` → 구현·실험 `C01–C10`)
- **실측 하드웨어**: NVIDIA GeForce RTX 3070 (8,192 MiB VRAM, `PyTorch 2.11.0+cu128`, `ctxc cycle gpu-on/gpu-off` 단독 점유), AMD Ryzen 9 5900X (12c/24t), 64 GiB RAM
- **불변 제약 준수**:
  - CPU `PlasticCTM`은 통계 관측기(observer) 역할만 수행하며 최종 수 결정 및 계산 제어는 명시적 수학 컨트롤러(`Tie162::Eb`, `ControllerState166`)가 담당.
  - Teacher-student distillation 금지(`I9=0`), 외부 엔진은 전량 `diagnostic_only=True`.
  - 게임별 Optuna 튜닝 금지, 전 게임 공유 알고리즘·신경망 구조 유지.
  - 실시간 대전은 **동일 사전훈련 신경망**(`model_168_1_event.pt` 128K, `fit_0_1691_fixed_1.pt` 1.32M) 또는 **동일 Rapfi NNUE 평가기**(`pbrain-rapfi --quartz-eval mix9svqfreestyle_bsmix.bin.lz4`) 비교로 제한.

## 2. 핵심 성과: N03 대형 보드 GPU 추론 및 MCTS 지연 개선 (`C02–C04`)

### 2.1 근본 원인 및 변경 코드
- [`src/mcts/controller166.rs`](../../../src/mcts/controller166.rs): `StaticGpuCache166`에 O(1) 헤더 카운트 프리인덱스 `(lane_id, encoder_rev, weights_digest, player, ply, tt_hash)`, `may_contain_header()`, `clear()` 추가 (키 동치 계약 100% 보존, 거짓 히트 0).
- [`src/mcts/coevol166.rs`](../../../src/mcts/coevol166.rs):
  - `UnixStream` 직접 연결 및 길이 검증 IEEE-754 바이너리 IPC(`QZ170B01`/`QZ170R01`, 프로토콜 `json_unix:`, `bin_in_unix:`, `bin_io_unix:`, `bin_io_fast_unix:`) 구현.
  - 단일 패스 `(planes, legal)` 인코딩 및 `Q170_TRACE_LATENCY=1` 구간별 타이밍 텔레메트리 추가.
  - 대칭적 수당 경성 예산 모드 `HardBudget` (`arena170`, 게임별 `clear_cache()`, `mandatory_block0_overrun`/`deadline_miss` 정직 계측, Block 0 이후 시뮬레이션 간 데드라인 가드) 구현.
  - `bench_gpu_wire170`, `counterfactual_fork170`(동일 루트 다중 분기 CRN), `arena_rapfi170`(공유 Rapfi NNUE 평가기), `selfplay_data` 선택적 `max_plies` 인자 추가.
- [`worker170.py`](worker170.py): `CHESS_LUT`(유효 `(player, action)` 4,508개 전수 일치), 벡터화 제로카피 텐서 패킹, 제한 윈도우 다중 루트 CUDA 그래프 코얼레싱(`M ∈ {1,2,4,8}`), `QZ170B01`/`QZ170R01` 바이너리 서버 구현.
- **검증**: `cargo test --locked --offline --release` **903 passed / 0 failed**, `--features idea-foundry` **944 passed / 0 failed** (새 컴파일 경고 0건); 전 9개 레인 wire 동치 최대 오차 **`0.00e+00`**, CUDA Graph vs Eager **`<= 1e-4`**, 손상 바이너리 프레임 5/5 거부([`parity170.json`](parity170.json)).

### 2.2 요인별(OFAT) 12-상태 프론티어 지연 분해 (1.32M Wide, 50 warmup + 500 measured, [`latency.json`](latency.json))
| 레인 | `F0_json_bridge` p50 / p95 (ms) | `F1_json_unix` p50 / p95 | `F2_bin_in_unix` p50 / p95 | `F3_bin_io_unix` p50 / p95 | `F4_vec_fastcache` p50 / p95 | `F0→F4` p50 배속 | `F4` 처리량 (st/s) | `F5 (M=8)` 처리량 (st/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Chess** | 10.357 / 13.407 | 10.841 / 16.323 | 2.623 / 3.814 | 1.812 / 2.302 | **1.632 / 2.258** | **6.35×** | 3,988.8 | 7,388.4 (p95 12.25ms) |
| **Omok15** | 15.365 / 19.230 | 14.969 / 18.260 | 4.765 / 6.647 | **1.735 / 2.073** | **2.092 / 2.504** | **7.34×** (`F3` 8.86×) | 3,424.5 (`F3` 4,087.3) | 6,711.5 (p95 13.77ms) |
| **Go9** | 6.119 / 8.499 | 5.783 / 7.652 | 2.039 / 3.139 | 1.198 / 1.730 | **1.152 / 1.673** | **5.31×** | 6,477.2 | 9,432.8 (p95 7.85ms) |

*소형 128K 체크포인트 `F0 → F4` p50/p95*: Chess `8.901/10.920 → 1.404/1.822 ms`, Omok15 `15.381/18.560 → 1.232/1.702 ms`, Go9 `6.058/8.509 → 0.810/1.023 ms`.

### 2.3 종단간 MCTS 검색 수당 지연 (`F0_dynamic_bank` vs `F4_hard_budget_8ms`, 1.32M Wide)
| 레인 | `F0_dynamic_bank` A/B p95 (ms) | `F0` >8ms / Block0 초과 | `F4_hard_budget_8ms` A/B p95 (ms) | `F4_hard` >8ms / Block0 초과 |
|---|---:|---:|---:|---:|
| **Chess** | 13.26 / 12.88 | 224 / 195 | **5.12 / 7.80** | **0 / 0** |
| **Omok15** | 20.01 / 18.34 | 40 / 40 | **7.71 / 7.75** | **0 / 0** |
| **Go9** | 11.99 / 11.96 | 212 / 149 | **6.89 / 7.80** | **0 / 0** |
| **전 7개 패밀리 최대 p95** | — | — | **모두 ≤ 7.81 ms (`all_families_p95_le_8ms = True`)** | **0 / 1,082 (0.00%)** |

## 3. 병행 연구 결과 요약 (N00–N02, N04–N09, N11)
- **N00·N01·N11 ([`baseline.json`](baseline.json), [`contracts.json`](contracts.json), [`production_evidence.json`](production_evidence.json))**:
  - `verify168.py`(98입력→4파일) 및 `verify169.py`(98+91입력→3파일) 바이트 일치 확인.
  - N01 반례 실측: Go9 동일 보드 `ply+2` 변경 시 1.32M NN 가치 출력이 `0.000703` (> `1e-4`) 이동하므로 `ply` 키 삭제 불가; Othello6 강제 패스 시 `ply_discrepancy = 1` (`sum(obs)-4` 근사 오류 실증).
  - N11 게이트 포렌식 복원: `G_PROD_01/03/07/08` 및 `SB4`(Chess 500판 `3,801,832` 합법수·`20,319` 언더프로모션 오차 0, OpenSpiel Othello6/8 500+500판 오차 0) 재검증 통과. 반면 `G_PROD_02`, `G_PROD_04(전체)`, `G_PROD_05`, `G_PROD_06`은 저장소 및 아카이브 어디에도 원문 스펙이 없어 `NOT_VERIFIED` 유지 → **production `HOLD` 유지**.
- **N02·N06 ([`option_support.json`](option_support.json), [`mutation170.json`](mutation170.json), [`frozen_controller.json`](frozen_controller.json))**:
  - 동일 루트 반사실적 분기 2,304 CPU 루트: `primary - q0_stop = +0.01172` (95% CI `[-0.00056, +0.02400]`; 1차 수 불변 지연이득 `+0.01339` `[+0.00167, +0.02511]`, 비용 `+301.3 us`), 순수 조건부 VOI `primary - (q0,q2) = +0.00586` (`[-0.00894, +0.02065]`, 비용 `-249.2 us`). Block 0 생략(`direct_q2`)은 `primary` 대비 **`-0.03739`** (`[-0.06027, -0.01450]`, `+35.8 us`) 악화 → 접두 트리 시너지 필수 확인.
  - 실시간 GPU `q2_gpu` 576 루트: `live_gpu_q2 - q0_stop = +0.03013` (`[+0.00223, +0.06027]`, 검열 구간 `[-0.05022, +0.11049]`, `+2,703.3 us`).
  - 1,331개 파생 규칙(Origin169 1,311 + 20 stage)을 행동 시그니처 동치류로 몫취한 결과 **500개 고유 행동 시그니처**로 축소(**831개 중복 증거 제거**). 구성요소 개별 삭제에서 `lifetime_age` 제거 시 이득 `-0.000811`·비용 `+101.66 us` 악화 확인, 반면 `prior_switch`/`visit_gap` 제거는 선택 패널 평균 이득을 소폭 개선. 독립 1,152-루트 `challenge170` 델타 `-0.00245` (`[-0.01597, +0.01092]`, 검열 `[-0.03586, +0.03096]`) → **`activation = SHADOW_HOLD`**, `parent_requalified = False`, 4개 엔드포인트 원장 엄격 분리.
- **N04·N07·N08 ([`panel_index.json`](panel_index.json), [`source_effect.json`](source_effect.json), [`moment_ablation.json`](moment_ablation.json))**:
  - 4개 독립 패널(1,728판, 1,389판 종료) + 확장 수순 Chess(`max_plies=180`, 44/48 종료) & Go9(`max_plies=160`, 0/48 종료 — 부정적 결과). D4/Z2 보드 대칭 궤도 중복 제거로 정확 일치 7,943건 외 **230건의 대칭 누수**(TTT 152, Connect4 26 등) 추가 차단.
  - RTX 3070 96개 체크포인트 GPU 학습(최대 VRAM `1,032.0 MiB`):
    - **N07 (2×2 소스 요인설계, 48 Mean 모델)**: `signed_signed` `c5=0.85282 (sd=0.0732)` vs `fixed_fixed` `0.93993 (sd=0.1852)`, 패널별 부호 `[-0.3645, +0.1363, -0.1416, +0.0213]`(2음 2양 → **4패널 부호 비일관적**), 정책 CE는 `fixed` 우세(`2.6442` vs `2.6762`), 확장 Chess 종결 가치도 `fixed` 우세(`0.2014` vs `0.3323`).
    - **N08 (2차 모멘트 `spread` vs `mean` vs 동일 파라미터 `matched_mean`, 72 모델 + 5종 인과 개입)**: **양쪽 소스 모두에서 `spread`가 `mean`과 `matched_mean`을 압도** — fixed `0.84212 (sd=0.0562)` vs mean `0.93993 (-0.09782)` vs matched `0.89221 (-0.05010)`; signed **`0.79361 (sd=0.0253)`** vs mean `0.85282 (-0.05921)` vs matched `0.94947 (-0.15586)`. **중심 직교 회전 $C \to 1\mu^\top + (C-1\mu^\top)Q$** 시 `spread` `|Δv| = 0.3477 / 0.3461` (`rot5` `0.9110 / 0.9179`로 악화) 대 `matched_mean` `1.24e-8 / 1.34e-8`, `mean` `0.0` → R09 기저 의존 2차 모멘트 판별 정리 실증.
- **N05 ([`engine_coverage.json`](engine_coverage.json))**: 가용 8개 외부 엔진 × 19개 셀 × 8루트(152프로브) 전수 검사: 합법 150, 기권 2(GNU Go), 불법 0, 오류 0 (`diagnostic_only=True`).
- **N09 ([`arena_summary.json`](arena_summary.json), [`arena_pairs.jsonl`](arena_pairs.jsonl))**: 동일 평가기 `HardBudget(8000 us)` 실시간 608판(17,612수):
  - **지연 준수**: 128K NN `over8 = 7/8,648 (0.081%)`, 1.32M NN `over8 = 2/8,117 (0.025%)`, Rapfi NNUE `over8 = 2/847 (0.236%)` — 전 평가기·전 패밀리 p95 ≤ 7.81 ms 달성.
  - **중요 부정적 결과 (R04 실증)**: 128K 매크로 `0.2779`, 1.32M 매크로 `0.3013`(Othello6/Othello8/Omok15는 모두 `16W/16L=0.500`), Rapfi `gomoku15_free` `0.4375 (13W/2D/17L)`. 수당 `HardBudget` 모드(이월 없음)에서 `signed_switch`가 Connect4/Hex5/Gomoku7/Chess에서 `1.6–4.5 ms`에 조기 중단해 남은 예산의 50–75%를 포기한 것이 패배 원인.

## 4. 재현 명령
```bash
# 1. 오프라인 CPU 결정론적 재현 (OBSERVATIONS 98 + PANEL169 91 + PANEL170 27 = 216 입력)
./venv/bin/python -B docs/research/quartz_origin170_latency_20261213/verify170.py

# 2. Rust 테스트 (기본 + idea-foundry)
cargo test --locked --offline --release
cargo test --locked --offline --release --features idea-foundry

# 3. GPU 동치 및 바이너리 프레이밍 단위 테스트 (RTX 3070 단독 점유)
./venv/bin/python -B docs/research/quartz_origin170_latency_20261213/test170.py
```
