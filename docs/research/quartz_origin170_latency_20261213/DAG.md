# QUARTZ Origin170 연구 DAG 및 다음 실행 노드

기준 커밋 `4f2432294b7d32d5e6fd49d37c9f84a053f6da8e` (Origin169)로부터 Origin170(`research/quartz-origin170-latency-20261213`)에서 실행한 전체 DAG 상태와 다음 실행 노드를 기록한다.

```mermaid
flowchart TD
    N00["N00 기준선·원동기 복원 (DONE)"] --> N01["N01 관측·캐시 동치 계약 (DONE)"]
    N00 --> N11["N11 Production 게이트 감사 (DONE / HOLD)"]
    N01 --> N03["N03 대형보드 GPU·MCTS 지연 개선 (DONE / p95<=7.81ms)"]
    N01 --> N05["N05 8개 외부엔진 교차검증 (DONE)"]
    N03 --> N02["N02 미래 계산가치 반사실 분기 (DONE / SHADOW_HOLD)"]
    N02 --> N06["N06 1,331 계보 중복제거·고정컨트롤러 (DONE / SHADOW_HOLD)"]
    N03 --> N04["N04 4-패널 자가대국·D4/Z2 누수감사 (DONE)"]
    N04 --> N07["N07 2x2 소스 요인설계 GPU 학습 (DONE / 비일관)"]
    N04 --> N08["N08 2차 모멘트·직교회전 인과개입 (DONE / spread 우세)"]
    N03 --> N09["N09 동일평가기 HardBudget(8ms) 대전 (DONE / 조기중단 손실 확인)"]
    N06 --> N09
    N05 --> N09
    N07 --> N10["N10 독립 재현 및 조합 선택 (NEXT)"]
    N08 --> N10
    N09 --> N10
    N11 --> N12["N12 Production 승격 심사 (BLOCKED / HOLD)"]
    N10 --> N12
```

## 노드별 완료 상태 및 판정
| 노드 | 단계 | 상태 | 핵심 결과 및 산출물 |
|---|---|---|---|
| **N00** | R01, C01 | **DONE** | `verify168`·`verify169` 바이트 일치, 원동기·역사 앵커(`15f3a198..4f243229`) 확인 ([`baseline.json`](baseline.json)) |
| **N01** | R02, C01 | **DONE** | Go9 `ply+2` 드리프트 `0.000703`, Othello6 패스 `ply` 괴리 `1`, 2단 헤더 프리인덱스 동형성 증명 ([`contracts.json`](contracts.json)) |
| **N02** | R05–R06, C06 | **DONE (`SHADOW_HOLD`)** | 2,304 CPU + 576 live GPU 동일 루트 분기; `skip_q0` `-0.03739` 악화, 순수 VOI 미지지 ([`option_support.json`](option_support.json)) |
| **N03** | R03–R04, C02–C04 | **DONE (목표 달성)** | Chess 6.35×, Omok15 7.34–8.86×, Go9 5.31×; 전 7패밀리 `HardBudget(8ms)` p95 ≤ 7.81ms, 0/1,082 초과 ([`latency.json`](latency.json)) |
| **N04** | R08, C07 | **DONE** | 4패널 1,728판 + D4/Z2 대칭 누수 230건 차단 + 확장 Chess 44/48 종료 / Go9 0/48 ([`panel_index.json`](panel_index.json)) |
| **N05** | C05 | **DONE** | 8개 외부엔진 19셀×8루트 152프로브 불법수 0·오류 0, OpenSpiel Othello6/8 500+500 오차 0 (`diagnostic_only`) ([`engine_coverage.json`](engine_coverage.json)) |
| **N06** | R07, C06 | **DONE (`SHADOW_HOLD`)** | 1,331 규칙 → 500 고유 시그니처(831 중복 제거), `lifetime_age` 부하 확인, challenge `-0.00245` ([`mutation170.json`](mutation170.json)) |
| **N07** | R08, C08 | **DONE (부정적)** | 48 Mean 모델 2×2 요인설계: 4패널 `signed-fixed` 부호 2음 2양 비일관, 확장 Chess·CE는 `fixed` 우세 ([`source_effect.json`](source_effect.json)) |
| **N08** | R09, C08 | **DONE (긍정적)** | 72 모델 + 5종 인과개입: `spread`가 양쪽 소스에서 `mean`/`matched_mean` 압도, 직교 회전 `|Δv|=0.347` vs `1.2e-8` ([`moment_ablation.json`](moment_ablation.json)) |
| **N09** | R10, C09 | **DONE (지연 달성 / 승률 부정적)** | 608판 17,612수 `over8=0.062%`; 단 `HardBudget` 하 `signed_switch` 조기중단 예산 포기로 128K `0.278`·1.32M `0.301`·Rapfi `0.438` ([`arena_summary.json`](arena_summary.json)) |
| **N11** | R01, C01 | **DONE (`HOLD`)** | `G_PROD_01/03/07/08` 재검증 완료; `G_PROD_02/04(full)/05/06` 원문 스펙 부재로 `NOT_VERIFIED` 유지 ([`production_evidence.json`](production_evidence.json)) |
| **N10** | **다음 회차 (Origin171)** | **NEXT** | **예산 비포기형(budget-conserving) 계산 분배 컨트롤러 설계** + `spread` 2차 모멘트 체크포인트 직접 투입 + MDE 검정력(Δ=0.05 기준 ~230쌍) 독립 대전 |
| **N12** | **차후** | **BLOCKED (`HOLD`)** | N10 통과 및 미복원 `G_PROD_02/04/05/06` 공식 재정의·통과 전까지 production 승격 금지 |

## 다음 실행 노드 (Origin171 진입점)
1. **1차 목표 — `N10` (독립 재현 및 조합 선택)**:
   - N09에서 발견된 핵심 실패 모드(`HardBudget`에서 조기 중단으로 남은 수당 예산 50–75% 포기)를 제거한 **예산 비포기형 컨트롤러**(잔여 예산이 충분할 때 중단하지 않고 `CpuFastBlock` vs `FocusTop2` vs `GpuFrontier` 간 계산 배분만 최적화)를 설계·구현.
   - N08에서 강하게 입증된 **`spread` (2차 모멘트) 체크포인트**를 동일 평가기 실시간 대전(`N09` 프레임워크)에 투입하고, N09 실측 분산 기반 검정력(`Δ=0.10`당 ~60쌍, `Δ=0.05`당 ~230쌍)으로 독립 재현.
   - Go9 자가대국 미종결(160수 0/48)의 구조적 원인(단기 롤아웃의 패스 탐색 부재)을 규칙 불변 하에 진단.
2. **2차 목표 — `N12` (승격 게이트 심사)**:
   - `N10`의 동일 평가기 대전이 95% 신뢰구간 하한 > 0.50 및 검열 하한 > 0.50을 만족하고, 미복원 `G_PROD_02/04/05/06`의 명시적 승격 계약이 사람(사용자)에 의해 승인·재정의된 경우에만 `HOLD` 재검토.
