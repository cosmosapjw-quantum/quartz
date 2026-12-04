# QUARTZ: 중간 벤치마크 이후 개발 방향

기준일: 2026-12-04 (KST)
평가한 엔진 소스: 7730cae3b7e15756ede88cab3986d4306997f013 (Origin150)
이 문서는 기존 NEXT150의 후속 연구 우선순위를 이번 벤치마크 근거로 조정한다. 이번 작업에서는 검색기·controller·학습 목적함수·MathHarness 가중치를 바꾸지 않았다. 아래 개발 항목은 아직 구현하거나 실험하지 않았다.

## 결정

**현재 개발의 첫 순서를 상태·판정 계약, 학습 검증, 조건부 계산 제어의 순으로 조정한다.** C3LI의 실측 계산 절약은 보존하고, 게임과 평가기에 따른 적용 범위를 명시한다. S5를 모든 게임에 일괄 전이하는 계획은 보류한다. 새로운 직접 결정 목적·자동 계산 구매·학습 gate의 확장은 아래 기반 검증 이후에 진행한다.

이번에 확인된 긍정적인 근거와 불충분한 근거를 함께 유지한다.

- 기존 세 NN7 checkpoint에서 C3LI가 원 A1 및 plain PUCT보다 강했고 실제 NN 호출도 적었다. X1의 새 8개 opening에서는 같은 결론을 확정하지 못했다. 이는 원래 600-game 연구의 삭제·반증이 아니라, 별도 작은 패널에서 드러난 조건 의존성이다.
- 새 NN7 네 모델에서도 같은 checkpoint를 쓰면 C3LI의 검색 이득이 관측됐다. 그러나 같은 A1 검색기 안에서 C3LI teacher로 학습한 NN은 A1 teacher로 학습한 NN보다 우세하지 않았다. 검색 이득과 학습 이득을 별도 개발 목표로 관리한다.
- S5의 고정 패널 전이 실패는 특히 현재 프로젝트 Go 규칙에서 컸다. Gomoku family는 거의 중립이었다. 학습 후보 전체가 불가능하다는 결론으로 확장하지 않는다.
- 수순 이력을 유지한 기존 session API는 archive와 입력 특징을 byte 단위로 일치시켰다. 이 경로를 후속 통합의 기준으로 삼는다.
- Go 대국의 프로젝트 점수와 GNU Go 판정이 어긋났다. 이 상태에서 외부 엔진 대비 기력 개선을 승인할 수 없다.

- OpenSpiel TTT의 두 opening은 모두 X 필승 상태였다. 조건부 승리와 필승 기회 전환을 구분하며, 두 arm 모두 필승 기회 2건 중 1건만 승리로 전환했다. 종료 응답 검사 오류 8건과 referee-adjudicated 결과는 별도 보존한다.

근거: [OPENSPIEL_ANALYSIS.md](OPENSPIEL_ANALYSIS.md), [RESULTS.json](RESULTS.json), [NN7_ANALYSIS.json](NN7_ANALYSIS.json), [EXTERNAL_AUDIT.md](EXTERNAL_AUDIT.md), [TRANSPORT_FINDING.json](TRANSPORT_FINDING.json).

## 우선순위와 완료 조건

| 순서 | 다음 개발 단위 | 이번 관측이 요구하는 변화 | 다음 완료 조건 |
|---|---|---|---|
| 1 | 상태와 평가기 입력의 공통 계약 | board/FEN만 재구성하면 recent moves, board history, Go history가 사라졌다. 기존 상태 session으로 benchmark를 복구했다. | 학습·reference·대국의 같은 의미 상태에서 native feature identity를 확인하고, native state/history를 보존하는 경로를 명시한다. Chess typed-action alias와 Chess960 castling도 별도 계약으로 다룬다. |
| 2 | Go 종료 판정·외부 엔진 규칙 일치 | 완료된 Go 18판의 점수차가 GNU Go와 달랐고 두 판은 승패 부호까지 뒤집혔다. | 저장된 두 반례의 수순을 보존하여 scoring/adjudication 단계의 의미를 맞춘다. 실제 dead-stone 처리와 분쟁 해결 규칙을 명시하고 양쪽 판정이 일치하는 독립 패널을 통과한다. |
| 3 | 훈련·검증 분리와 실제 학습 효용 | 기존 NN7 trainer는 D4 증강 뒤 validation을 나누어 symmetry leakage가 있었다. 196개 학습 행은 teacher마다 고유 상태 98개였다. | 원상태/게임 family를 먼저 분할한 뒤 증강한다. 같은 초기화·고유 예제 수·optimizer update 수를 유지하고, 독립 opening에서 같은 검색기로 모델 간 대국을 비교한다. |
| 4 | C3LI의 evaluator 조건부 적용 | NN 호출 절약은 관측됐지만 X1의 새 병렬 패널은 6승 10패였다. | evaluator별로 quality와 physical NN/CPU 비용을 함께 검정한다. 원 P2의 비열등 마진과 비용 정의를 재사용하고, 새 paired opening 패널을 사전 동결한다. 약한 evaluator에서의 이득을 범용 우월성으로 합산하지 않는다. |
| 5 | S5 전이의 범위 축소와 요소 분해 | Go의 S5 비동일 모델 비교는 3승 93패 16미종료였다. Gomoku family는 65승 63패였다. | S5 전 게임 배포를 보류한다. 새 데이터에서 동일 상태의 정책 보정과 가치 보정을 구분해 검증하고, 게임별 실제 대국 gate를 통과한 구성만 후보로 남긴다. |
| 6 | 종료 가능한 이질적 벤치마크 | 큰 Go, Chess의 미종료가 많았고 19×19 Go의 일부 비교는 모델 자체가 같았다. C4/Hex 외부 대국 API도 없었다. | 미종료를 draw로 처리하지 않는 기록 형식을 유지한다. 충분한 종료 horizon 또는 사전에 정한 후기 상태 패널을 확보하고, 알려진 opening 가치를 결과 해석에 반영하며, Pons/MoHex를 연결할 arbitrary-history native 인터페이스를 준비한다. |
| 7 | 직접 결정 학습·계산 구매의 후속 연구 | Origin150의 직접 목적/PR는 아직 범용 대국 승격 근거가 없다. | 위 계약과 학습 gate를 먼저 안정화한 뒤 L151/A151을 재개한다. 기존 실패 후보의 유용한 gradient, entropy tilt, exact proof 요소는 보존하되 새 평가 데이터를 사전 동결한다. |

## 유지할 대조군

검색 효과에는 같은 checkpoint의 원 A1, plain PUCT, C3LI를 유지한다. 같은 요청 cap과 같은 실제 소비는 구별하고, 원 병렬 경로의 65–67 iteration 초과 및 실제 물리 NN rows를 그대로 기록한다. 더 적은 cap의 A1도 비용 절약이 단순 예산 삭감의 효과인지 확인하는 대조군으로 유지한다.

학습 효과에는 같은 검색기 아래 B/S5, EA/XA 및 teacher를 바꾼 NN7을 유지한다. 새 teacher의 데이터 분포가 달라질 때는 이를 end-to-end 학습 파이프라인 효과로 해석한다. 같은 상태에서 target만 바꾼 인과 비교와 혼동하지 않는다.

LE는 결과 기록·소비 비용 개선 후보로 보존한다. 기력 개선 후보로 재분류하지 않는다. TTT의 PR 및 proof 구매 후보도 root-level 범위와 실제 추가 계산 비용을 유지하여 추후 별도 평가한다.

## MathHarness 반영 원칙

이번 벤치마크에서는 후보·임계값·제안 가중치를 동결했다. 후속 연구 재개 시 이번 결과를 다음 기준으로 반영한다.

1. 같은 opening, 같은 rule family, 같은 checkpoint alias 및 재현 실행에 중복 credit을 주지 않는다.
2. completed WDL, censored, score disagreement, runtime failure, protocol limitation을 서로 다른 증거 유형으로 유지한다.
3. S5의 Go 결과, C3LI의 evaluator별 결과, XA/EA의 결과를 각 범위에 귀속한다. 전 게임 합계 하나로 proposal mass를 갱신하지 않는다.
4. 이력 유실 v1 패널은 transport sensitivity 기록으로만 사용한다. 보정된 상태 경로의 결과와 독립 승률 표본처럼 합치지 않는다.
5. 가중치는 탐색 예산의 제안량이다. 승리 확률이나 성능 보증으로 해석하지 않는다.

## 원래 기획과의 연결

게임마스터의 메타인지에 해당하는 controller와 내부 MCTS의 역할 구분을 유지한다. governing objective는 실제 결정 손실 감소와 전체 계산 비용의 관계다. 정보이론·제어이론·비평형 틀에서 사용하는 상태, 관측, 기억, 비용을 실제 엔진 기록과 일치시키는 작업을 우선한다. 인간 GM의 통계적 signature는 계속 예측·해석 대상이며 임의의 성능 목표로 추가하지 않는다.

이번 실패는 이 기획에 대한 no-go가 아니다. 현재 구현과 측정의 어디에 간격이 있는지 보여 준 유한한 실험 결과다. 다음 작업은 위 표의 1–3번을 먼저 완결한 뒤, 확보된 정확한 관측량으로 controller와 학습 목적의 후속 연구를 재개하는 것이다.
