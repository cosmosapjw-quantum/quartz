# QUARTZ Origin169→Origin171 연구 DAG 종결 현황 (`N00–N12`)

> **상태**: Origin169에서 정의된 **`N00–N12` 전체 13개 노드 완료** (`Production HOLD` 유지).

| 노드 | 명칭 | 담당 회차 | 상태 | 핵심 산출물 및 판정 |
|---|---|---|---|---|
| `N00` | 기준 검증 및 환경 대조 | Origin169 → 170 → 171 | **DONE** | 218개 입력 바이트 동일 재생 (`verify168`/`169`/`170`/`171`), `RESTORE170`·`RESTORE171` 검증 |
| `N01` | CPU/GPU 지연 프로파일링 및 병목 분해 | Origin170 | **DONE** | `profile170.json` — 전 레인 JSON/복사/캐시 병목 정량화 |
| `N02` | 미래 계산가치(VOI) 및 2블록 이론 | Origin169 → 170 → 171 | **DONE** | `proofs170.json`, `proofs171.json` (`R02` 0-잔존가치 KKT 지배 정리, `R03` 3-arm 기아 반례); 2블록 계속 규칙은 `SHADOW_HOLD` |
| `N03` | 추론·MCTS 검색 지연 최적화 (`HardBudget 8ms`) | Origin170 → 171 | **DONE (ADOPT research)** | `QZ170B01`/`QZ170R01` + `CHESS_LUT` + 2단 캐시 + `HardBudget`; 2,144판 64,858수 중 `>8ms` `0.094%`, 전 스위트·전 7패밀리 `p95 <= 8.0 ms`, Wire 오차 `0.00e+00` |
| `N04` | 독립 대국 생성 및 대칭 누출 차단 | Origin170 → 171 | **DONE** | `panel_index.json` — 봉인 4패널×9레인×3출처 = 2,592본대국 + 72확장 Chess, D4/Z2 궤도 중복 제거 (`11,784` 정확 + `360` 대칭) |
| `N05` | 가용 외부 8개 게임 엔진 교차 검증 | Origin170 → 171 | **DONE** | `engine_coverage.json` — 8엔진 19셀×8루트=152프로브 (`150` 합법, `2` GNU Go 기권, 불법 `0`, `diagnostic_only=True`) + OpenSpiel/SB4 오차 `0` |
| `N06` | 계보 회수·중복 증거 제거 및 구성요소 분해 | Origin170 → 171 | **DONE** | `lineage171.json` — 1,352규칙 → 505 고유 시그니처 (847 중복 제거); `lifetime_age` 성숙 하한 회수 + `prior_switch` 제거 → `BudgetAlloc` 정확 후회량 100% 회복 |
| `N07` | 자가대국 출처 비교 (`fixed` vs `signed` vs `alloc`) | Origin170 → 171 | **DONE** | `factorial_training171.json` — 3×3 직교 Source 주효과 `alloc (-0.0593)` 1위, `fixed (+0.0173)`, `signed (+0.0421, CE +0.0753)` 기각 |
| `N08` | 2차 모멘트 캡슐 분산 헤드(`spread`) 및 인과 개입 | Origin170 → 171 | **DONE (ADOPT research)** | `factorial_training171.json` — 108모델 5대 인과 개입 전수 통과 (`rot_abs_dv 0.24–0.36` vs `0.0000`), 직교 Head 주효과 `spread (-0.0302)` 1위, `matched_mean` 대비 `3/4` 패널 우위 |
| `N09` | 동일 평가기 실시간 쌍대 대전 (`HardBudget 8ms`) | Origin170 → 171 | **DONE** | Origin170 `SignedSwitch` 조기중단 실패(`0.278`/`0.301`) 규명 → Origin171 `BudgetAlloc` 2,144판으로 `SignedSwitch` 대비 `0.6875`(`SUPERIOR_PASSED`) 및 `FixedV5Eb` 대비 동급 회복(`0.488`/`0.501`/`0.508`/`0.453`) |
| `N10` | 독립 봉인 재현과 오컴 절약 조합 선택 | **Origin171** | **DONE** | `replication.json` — 108 GPU 체크포인트 + 2,144판 봉인 재현; `alloc_spread` 파레토 조합 선택 (`COMBO_PARETO_ADOPT_RESEARCH_SUBADDITIVE_INTERACTION`), `SignedSwitch` 기각 |
| `N11` | 기존 Production 승격 조건 복원 | Origin170 → 171 | **DONE (PARTIAL → HOLD)** | `production_evidence.json` — `G_PROD_01/03/07/08` + `SB4` 재검증 PASS; `G_PROD_02/04(full)/05/06` 원문 스펙 부재로 `NOT_VERIFIED` |
| `N12` | 최종 결정 및 종료 (`decision.md`) | **Origin171** | **DONE (`HOLD`)** | `decision.md`, `result.json` — 연구 브랜치 채택·기각·보류 분리 확정, **Production 승격 `HOLD` 유지** |

## 사후 DAG (Origin172 권장 진입점)
- **P1**: `BudgetAlloc` 내부의 **보정된 실시간 2차 GPU 프론티어 재호출(`GpuEval`) VOI 제어** (현재 `CpuFastBlock` vs `FocusTop2Block`이 `FixedV5Eb` 대비 동급 수준에서 포화된 한계를 돌파하여 실시간 대전 순우위 `>0.50` 달성 시도).
- **P2**: 게임 규칙 변경 없이 **`F4` 바이너리 `spread` 체크포인트 기반 NN-guided self-play** 도입으로 Go9 CPU-롤아웃 비종결(`0/48`) 해소 및 Chess 장기 전술 학습 신호 확장.
- **P3**: 사용자 승인 하에 미복원 `G_PROD_02`, `G_PROD_04(full)`, `G_PROD_05`, `G_PROD_06` 원문 수용 기준을 저장소에 명시 커밋.
