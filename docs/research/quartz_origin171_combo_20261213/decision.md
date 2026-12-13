# QUARTZ N12 최종 결정 및 종료 기록 (`decision.md`)

> **최종 Production 승격 판정: `HOLD`** (기존 production `HOLD` 유지; 미복원 Origin167 게이트 `G_PROD_02/04(full)/05/06`는 `NOT_VERIFIED`).

## 1. 독립 엔드포인트별 최종 판정 요약 (`N10` 봉인 재현 기준)

| 축 / 후보 | 판정 | 정량 근거 (`replication.json`) | 적용 범위 |
|---|---|---|---|
| **N03→N10 지연 최적화 스택** (`QZ170B01`/`QZ170R01` + `CHESS_LUT` + 2단 캐시 + `HardBudget`) | **연구 브랜치 채택 (ADOPT)** | Wire 최대 오차 `0.00e+00` (`<= 1e-4`), 2,144판 `64,858`수 중 >8ms `61`건 (`0.094%`), 전 스위트·전 7패밀리 p95 ≤ 8.0 ms (`True`), Block-0 초과 `2`건 | 9개 레인 전체 (연구 브랜치) |
| **N08→N10 2차 모멘트 캡슐 분산 헤드 (`spread`)** | **연구 브랜치 채택 (조건부·파라미터 대조 3/4 우세)** | 3×3 직교 Head 주효과 **1위** (`c5=-0.03018`, `c4=-0.03797`, `CE=-0.00455`); 동일 파라미터 대조 `matched_mean` 대비 `fixed` `-0.11255` (`3/4` 패널, `CE -0.03179`), `alloc` `-0.04302` (`3/4` 패널); 단 `fixed_spread vs fixed_mean`은 매크로 `-0.07320` (`CE -0.01104`, 확장 Chess `1.083` 최저)이나 패널 우세는 `2/4`로 혼합. 직교 회전 `|Δv|=0.3086` vs `matched_mean 1.29e-08` | 전 게임 공유 신경망 가치 헤드 |
| **N07→N10 자가대국 출처 및 조합 선택 (`alloc_spread` vs `alloc_mean` / `fixed_spread` / `signed_spread`)** | **연구 브랜치 파레토 조합 채택 (`alloc_spread`, 비가산적 상호작용 명시)** | 3×3 직교 Source 주효과 `alloc` **1위** (`c5=-0.05933`, `c4=-0.05991`, `CE=-0.03719`). `alloc_spread`는 9개 조합 중 **유일하게** 베이스라인 `fixed_mean`을 `3/4` 봉인 패널에서 `c5(-0.10110)`, `c4(-0.11963)`, `CE(-0.00247)` 모두 동시 개선(5/5 LOFGO 음수). 단독 `fixed_spread` 대비 가치 `-0.02790`/`-0.02357` (`3/4`, 5/5 LOFGO 음수)이나 정책 CE는 `+0.00857` (`+0.33%`) 미세 열세(`strict_zero_ce=False`). 단독 `alloc_mean` (`c5=0.77236`)과는 비가산적 상호작용(`+0.01697`)으로 가치 동급(`+0.00336`, `2/4`)이면서 정책 CE(`-0.02184`)와 확장 Chess(`1.229` vs `1.253`) 개선 | `alloc_spread` (`COMBO_PARETO_ADOPT_RESEARCH_SUBADDITIVE_INTERACTION`) |
| **구 `SignedSwitch` 자가대국 출처 (`signed_*`)** | **기각 (REJECT)** | `combo_signed_spread vs fixed_spread`: `c5=+0.07129`, `c4=+0.04003`, `CE=+0.13483` (`1/4`), 확장 Chess `CE=3.558` 최악, `p2 go9_cn` eval 클린 샘플 0건 붕괴 | 훈련 출처로 사용 금지 |
| **N09→N10 예산 비포기 컨트롤러 (`BudgetAlloc` vs `SignedSwitch` / `FixedV5Eb`)** | **SignedSwitch 대비 회복 채택 / Fixed 대비 `PARITY_RECOVERED_VS_FIXED_NOT_SUPERIOR`** | 동일 평가기 `HardBudget(8ms)` 2,144판: vs `SignedSwitch` (`s4`, 288판) **`0.6875`** (95% CI `[0.6337, 0.7118]`); vs `FixedV5Eb`: 128K `s1=0.4877` (95% `[0.4731, 0.5043]`, 검열 `[0.3884, 0.5871]`), Wide169 `s2=0.5006` (95% `[0.4878, 0.5148]`), Combo171 `s3=0.5078` (95% `[0.4922, 0.5208]`), Rapfi `s5=0.4531` (`52W/12D/64L`, 95% `[0.4062, 0.5000]`) | 수당 `HardBudget(8ms)` 실시간 탐색 |
| **구 `SignedSwitch` 수당 경성 예산 조기중단** | **기각 (REJECT under HardBudget)** | N09에서 예산 50–75% 포기로 대패(`0.278`/`0.301`), N10 `s4`에서 `BudgetAlloc`에 패배(`0.6875`), `HardBudget(4ms)` 정확 후회량 3.3–5.0× 악화 (`0.3125` vs `0.0625`/`0.0938`) | `HardBudget` 모드에서 사용 금지 |
| **N02/N06 2블록 조건부 계속 규칙** | **보류 (`SHADOW_HOLD`)** | 1,352 계보 → 505 고유 시그니처(847 중복 제거), challenge 델타 `-0.00271` (검열 `[-0.0359, +0.0305]`) | Shadow 관측만 유지 |
| **N11→N12 Production 승격 게이트** | **보류 (`HOLD`)** | `G_PROD_01/03/07/08` + `SB4` Origin171 바이너리 재검증 완료(Othello6/8 500+500 오차 0, Chess 500판 오차 0, 외부 8엔진 152프로브 불법수 0); 단 `G_PROD_02`, `G_PROD_04(전체)`, `G_PROD_05`, `G_PROD_06` 원문 스펙 부재로 `NOT_VERIFIED` 유지 | Production 승격 차단 (`HOLD`) |

## 2. 오컴 절약 원리(`R06`) 및 부정적·혼합 결과 투명 보고
1. **조합(`alloc_spread`)의 비가산적 상호작용 및 CE 미세 절충**: `alloc_spread`는 베이스라인 `fixed_mean`을 3/4 봉인 패널에서 `common5`/`common4`/`policy CE` 모두 지배(`-0.10110`/`-0.11963`/`-0.00247`)하고, 단독 `fixed_spread`를 3/4 패널에서 가치(`-0.02790`/`-0.02357`, 5/5 LOFGO 음수)로 앞서지만, `fixed_spread` 대비 정책 CE는 `+0.00857` (`+0.33%`) 소폭 높아 엄격한 0-오차 CE 조건(`strict_zero_ce_vs_fixed_spread`)은 미충족이다. 또한 단독 `alloc_mean` (`c5=0.77236`) 대비 양의 상호작용(`+0.01697`)으로 가치 MSE는 동급(`+0.00336`, 2/4 패널)이나 정책 CE(`-0.02184`)와 확장 Chess(`1.229` vs `1.253`)를 개선하고 파라미터 대조 `alloc_matched_mean`을 3/4 패널(`-0.04302`)에서 이긴다.
2. **단독 `fixed_spread`의 패널 간 분산**: `fixed_spread`는 3×3 직교 Head 주효과 1위이자 파라미터 대조 `fixed_matched_mean`을 3/4 패널(`-0.11255`, CE `-0.03179`)에서 이기지만, `fixed_mean` 대비 패널별 우세는 2/4 (`p0 -0.1414`, `p1 +0.0729`, `p2 -0.2652`, `p3 +0.0409`)로 단일 시드·패널 분산이 존재한다.
3. **Go9 CPU-롤아웃 비종결 및 `p2 go9_cn tsign` 평가 0건**: `src/games/go.rs:1602-1631`의 `random_legal_move` 비패스 구조로 CPU 롤아웃 자가대국이 0% 종결되며, 결정적 `SignedSwitch` 조기중단으로 `p2 go9_cn`에서 `tsign` 클린 평가 행이 0건 발생해 비어 있지 않은 분할(`tfix`+`talloc`)로 균형 평가했다.

## 3. Production `HOLD` 재개를 위한 최소 조건
1. **거버넌스 게이트 복원**: 사용자 승인을 통해 미복원 `G_PROD_02`, `G_PROD_04(전체)`, `G_PROD_05`, `G_PROD_06`의 공식 수용 기준·대상 명령·수치 문턱을 저장소에 명시 커밋하고 독립 통과 검증.
2. **실시간 대전 우위 입증**: 동일 평가기 `HardBudget(8ms)`에서 Quartz 메타 컨트롤러가 `FixedV5Eb` 대비 95% 신뢰구간 하한 > `0.50` 및 검열 하한 > `0.50`을 달성.
3. **Go9 종결 문제 진단 후속**: 게임 규칙 변경 없이 신경망 가이드 자가대국(NN-guided selfplay)으로 Go9 이중 패스 종결 및 장기 전술 학습 가능성을 별도 사전 가설로 검증.

## 4. 사후 DAG(Post-DAG) 다음 연구 우선순위
- 본 연구로 Origin169 DAG **`N00–N12` 전체 13개 노드**가 종결되었다.
- 차기 후속 회차(Origin172)는 새 실패 원인을 겨냥하는 사전 명시 가설 하에:
  1. **Calibrated Live-GPU Re-Prefetch (`GpuEval`) inside `BudgetAlloc`**: N03의 `1.15–2.09 ms` 바이너리 GPU 호출을 활용해, 8 ms 수당 예산 내에서 `CpuFastBlock` 대신 **2차 GPU 프론티어 재호출**을 수학적 VOI로 제어.
  2. **NN-Guided Self-Play (Go9·Chess 종결률 개선)**: CPU `ShortRollout` 대신 `F4` 바이너리 `spread` 체크포인트로 자가대국을 생성해 Go9 이중 패스 종결과 장기 전술 신호를 확보.
