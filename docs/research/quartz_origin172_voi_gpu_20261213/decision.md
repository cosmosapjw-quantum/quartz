# QUARTZ Origin172 최종 결정 및 종료 기록 (`decision.md`)

> **최종 Production 승격 판정: `HOLD`** (기존 production `HOLD` 유지; 미복원 Origin167 게이트 `G_PROD_02/04(full)/05/06`는 `NOT_VERIFIED`, 그리고 동일 평가기 `HardBudget(8ms)` 실시간 대전에서 `FixedV5Eb` 대비 전 패밀리 우위 미달성).

## 1. 독립 MathHarness 엔드포인트별 최종 판정 요약 (`Origin172` Post-DAG `P1`+`P2`)

| 축 / 후보 | 판정 | 정량 근거 (`replication.json`) | 적용 범위 |
|---|---|---|---|
| **Tier-`(1, 12, 48)` 정적 CUDA 그래프 스택 (`worker172.py`)** | **연구 브랜치 채택 (ADOPT)** | Tier-1 `[root]` 지연 `0.39–0.55 ms` (Gomoku15 `0.55 ms` vs Tier-12 `2.20 ms`, 4.0× 단축), 와이어 오차 `0.00e+00`, 그래프 오차 `9.54e-07`, C08 2,560판 `80,649`수 중 >8ms `110`건 (`0.136%`), 전 6스위트 p95 ≤ 8.0 ms (`True`) | 전 9레인 GPU 추론 서버 |
| **Origin169 회수 특성 `top2_majority` 게이트 (`x[1]+x[2] >= 0.50`)** | **연구 브랜치 채택 (ADOPT)** | Origin171 Rapfi NNUE `0.4531` 열세를 완전 해소: `suite5` freestyle **`0.4922`** (`61W/4D/63L`, 95% CI `[0.4727, 0.5078]`, `-5.3 ± 8.6 Elo`), `suite6` $D_4$-유일 `freestyle_fair` **`0.4922`** (`58W/10D/60L`, 95% CI `[0.4688, 0.5156]`, `-5.3 ± 10.2 Elo`), `focusA=0`으로 광폭 보드 전술 고갈 차단 | `BudgetAlloc` / `BudgetAllocGpu` 공유 게이트 |
| **`Origin172-P2` 신경망 가이드 9레인 자가대국 + Go9 2×2 종결 증명** | **연구 브랜치 채택 (ADOPT, `all7` 해금)** | 게임 규칙 무변경 상태로 1,458판 중 1,248판(`85.6%`) 자연 종결(`chess 90/162`, `go9_cn 24/162`, 전 3패널 Go9 훈련 종결 라벨 `141/143/146`건 확보). 2×2 통제 진단으로 **신경망 가이드 + Tromp-Taylor 162수 지평선의 결합 필요성** 입증: `cpu_mp72=0/12`, `cpu_mp162=0/12`, `nn_mp72=0/12`, **`nn_mp162=3/12 (25%)`** | 전 7패밀리(`all7`) 자가대국 파이프라인 |
| **81체크포인트 `all7` 3×3 학습 팩토리얼 (`alloc_spread` vs `alloc_gpu_*`)** | **`alloc_spread` 유지 채택 / `alloc_gpu` 3ms 훈련 출처 기각** | `all7_macro` 직교 주효과: Head **`spread` 1위** (`-0.03112` vs `mean -0.00306`, `matched_mean +0.03417`), Source **`alloc` 1위** (`-0.03328` vs `fixed -0.01855`, `alloc_gpu +0.05183`). **`alloc_spread`가 전 9조합 중 1위 재현** (`all7=0.79476`, `common6_go=0.85353`, `go=0.7962`, `chess=0.4421`, `fixed_mean` 대비 `-0.06953`, 동일 파라미터 `alloc_matched_mean` 대비 **3/3 패널** `common6_go -0.10262`). 반면 3ms 자가대국 출처로서 `alloc_gpu_spread`는 `all7=0.90473` (`alloc_spread` 대비 `+0.10997`, 0/3 패널)로 열세 | 훈련 조합 `alloc_spread` 유지 (`alloc_gpu` 3ms 데이터 생성 금지) |
| **무조건 3회 GPU 호출 `BudgetAllocGpu` (`Origin172-P1`)** | **고비용 GPU 레인에서 반증·기각 (HOLD / FALSIFIED)** | `HardBudget(8ms)` NN 4개 스위트 전체 열세: `s1=0.4414` (`-44.7 Elo`), `s2=0.4548` (`-39.2 Elo`), `s3=0.4554` (`-31.3 Elo`), `s4=0.4682` (`-29.5 Elo`). 자체 완결형 Whole-History BT-MLE 3자 토너먼트(`CKPT_COMBO171`, 1,728판, `max_triad_curl=12.15 Elo`): `fixed_v5eb=0.0`, `budget_alloc=+0.20 ± 11.83`, **`budget_alloc_gpu=-35.25 ± 11.86 Elo`** | `B12 > 1.0 ms` 레인에서 무조건 3회 GPU 재호출 금지 |
| **외부 8엔진·규칙·감사·Production 승격 게이트** | **무결성 통과 / Production `HOLD` 유지** | 외부 8엔진 152프로브 불법수 0, OpenSpiel Othello6/8 500+500 오차 0, Chess SB4 500판 오차 0, 적대적 감사 스위트(Rapfi 305보드 렌주·공정 오프닝·BT-MLE ELO) **`14 passed, 1 warning in 5.11s`**; 단 `G_PROD_02/04(full)/05/06` 미복원 및 대전 우위 미달로 `HOLD` 유지 | Production 승격 차단 (`HOLD`) |

## 2. 반증 결과의 정확한 인과 메커니즘 (투명한 부정적 결과 보고)

1. **왜 `BudgetAllocGpu`가 저비용 GPU 레인에서는 선전하고 고비용 GPU 레인에서 대패했는가? (시뮬레이션 기회비용 법칙)**:
   - **저비용 GPU 6레인 (`B12 ≤ 0.90 ms`: `tictactoe, othello6, othello8, connect4, hex5, gomoku7`)** 평균 승률: `s1=0.4961`, `s2=0.5091`, `s3=0.5130`, `s4=0.4922` (특히 `gomoku7`은 **4개 스위트 전체에서 `0.516–0.578` 우세**, `othello8`은 `s3`에서 **`0.625` (38W-22L)** 우세). 이 레인들은 3회 GPU 호출이 8ms 예산의 ~25%만 소모해 시뮬레이션 수가 `fixed`의 ~90%(`841–971` sims)로 유지된다.
   - **고비용 GPU 3레인 (`B12 = 1.22–2.20 ms`: `chess, gomoku15_omok, go9_cn`)** 평균 승률: `s1=0.3151`, `s2=0.3125`, `s3=0.3385`, `s4=0.3880` (`gomoku15_omok` `0.047–0.203`, `chess` `0.250–0.492`). `C04` 실측에서 확인되었듯 `gomoku15_omok`은 3회 GPU 호출에 `4.4 ms`(예산의 55%)를 소모해 시뮬레이션이 `121 → 46` sims로 **2.6× 급감**하고, `chess`는 `206 → 103` sims로 **2.0× 급감**했다. 소형 연구용 신경망(`1.32M`)의 1회 평가 이득이 **75–100회 전술 MCTS 탐색 기회비용**을 보상하지 못함을 정량적으로 반증했다.
   - **핵심 결론**: `R03`의 단순 비용 조건 `rem_ns > gpu_cost`는 불충분하다. 보편적(게임 비특화) GPU 재호출 VOI 기준은 반드시 **시뮬레이션 기회비용 비율 $\eta = T_{\text{gpu}} / B_{\text{move}}$** 및 **신경망 가치-탐색 정합도(calibration)**를 명시적으로 포함해야 한다.
2. **왜 `alloc_gpu`가 3ms 자가대국 훈련 출처로 열세(`+0.110` MSE)였는가?**:
   - `C06` 자가대국은 수당 `3000 us` 예산으로 실행되어, `alloc_gpu`의 2단계 Stage-0 GPU 호출(`~2.2 ms`)이 `fixed`/`alloc` 대비 탐색 시뮬레이션을 대폭 축소시켰고, 이로 인해 정책/가치 학습 타깃의 분산이 커졌다. 반면 `BudgetAlloc` + `spread` (`alloc_spread`)는 Origin171(`common5`)에 이어 Origin172(`all7` — Go9·Chess 포함)에서도 **2회 연속 전 9조합 1위**를 재현했다.
3. **`p0 chess alloc_gpu` 0/12 종결 및 `suite3` transient Block-0 초과 37건**:
   - `C06 p0`에서 `chess alloc_gpu`가 12판 모두 140수 내에 비종결(`tr_k=0`)되어 동시 7패밀리(`all7`)는 `p1, p2`에서 달성되었고 전 3패널 공통 집합은 `common6_go`(`common5 + go`)였다.
   - `C08 suite3`(`gomoku15_omok`)에서 일시적 CPU 지터로 Block-0 초과 37건(`over8=57/18432`)이 발생했으나 `p95=7.92 ms ≤ 8.0 ms` 게이트는 유지되었다.

## 3. 다음 Post-DAG 연구 우선순위 (`Origin173`)
1. **Opportunity-Cost-Aware BudgetAlloc (`BudgetAllocV2`, `Origin173-P1`)**:
   - Origin172에서 검증된 **승자 구성요소만 통합**: (a) Tier-`(1, 12, 48)` CUDA 그래프, (b) `top2_majority` 게이트(`x[1]+x[2] >= 0.50`, Rapfi 동급 회복 입증), (c) **시뮬레이션 기회비용 게이트** — `T_gpu / B_move <= 0.125`일 때만 2-ply VOI `GpuEval`을 허용(게임별 하드코딩 없이 순수 실측 `last_call_ns / budget_ns` 기반!)하여 `gomoku7`/`othello8`의 이득(`+5..+12%`)은 보존하고 `gomoku15_omok`/`chess`의 시뮬레이션 고갈(`2.6×` 손실)을 원천 차단.
2. **단일-호출 Hybrid-Prior Stage-0 Prefetch**:
   - `B12 > 1.0 ms` 레인에서 2회 Stage-0 호출(`Tier-1 + Tier-12 = 2.75 ms`) 대신, 직전 수에서 이미 캐시된 PV 자식(트리 재사용/트랜스포지션 캐시 히트)으로 `root`를 0 ms에 처리하고 단 1회 `Tier-12` 호출로 상위 12개 prior 자식을 프리페치하는 **Cross-Move Tree-Reuse Prior Prefetch** 검증.
3. **고품질 다세대 자기학습 (`alloc_spread` 기반 Iterative Self-Play)으로 Go9·Chess 신경망 가치 정확도 강화**:
   - `C07`에서 2연속 1위로 입증된 `alloc_spread`를 이용해 3세대 반복 NN-가이드 자가대국(`go9_cn max_plies=162`, `chess max_plies=160`)을 수행하고, 신경망 자체가 강해졌을 때 `GpuEval` 기회비용 손익분기점이 어떻게 이동하는지 정량 검증.
