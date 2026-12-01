# 감사에 따른 다음 Quartz 연구계획

## 연구 질문의 변경

기존 질문을 ‘다음 변형은 평균 성적을 조금 더 올리는가’에서 **‘어떤 정보·행동·추정의 제약을 풀면, 동일한 무료 선택 기준보다 좋은 결정을 비용 이내에 만들 수 있는가’**로 바꾼다. 원 GM의 별도 metacontroller와 MCTS 상호작용, 같은 evaluator 비교, 통계물리·정보이론적 자원 배분 관점은 유지한다.

PAID_PRIOR가 현재 incumbent다. SEQ의 정확한 completion certificate는 parent 선정과 분리한 비용 절약 연산자로 보존한다. 실패한 15개 gene도 보존한다. 현 first-return만 유지한 threshold 하향이나 같은 대국의 무조건 반복은 우선 연구에서 내린다.

NEXT103에 이미 있던 opponent-reply 방향은 이번 감사에서도 유지된다. 바뀌는 부분은 곧바로 대규모 대국으로 가는 대신, 최대 96개 개발 root에서 관측·추정·후보 축을 구분하고 유망한 축만 확인 연구로 확장한다는 점이다.

## 1. 공통 기준과 열린 P2 계약

다음 실험에는 대표 평가 population과 전술 diagnostic population을 별도로 동결한다. 과거 sentinel 재실행은 회귀·추세 비교에는 쓸 수 있지만 새 독립 strength credit은 아니다. 동일 comparator, 모델 SHA, 역할, 효용, physical-call 규칙으로 비교한다.

원 P2의 핵심은 Gomoku7 short-budget에서 A1_legacy_base/legacy_quartz 대비 30% 이상 nn_evals_per_move 감소와 play-quality 비열등성이다. 지금 확인된 원 문서는 NI margin의 숫자를 지정하지 않았다. 실효 예산 matching도 root-visit telemetry 이상으로 완결되어 있지 않다. 이 두 항목 및 실용적 개선 threshold는 `RESEARCH_ALLOCATION104.json`에서 null로 보존했다. 이는 **후속 확인 연구의 outcome을 보기 전에 정해야 할 설계값**이며, 감사 완료의 blocker는 아니다.

A1의 executable authority는 `scripts/controller_sweep.py::build_anchor_candidates`다. override는 penalty_mode=GatedRefreshLegacy, root_only_shaping=False, prior_refresh_rate=0.0이며 나머지는 resolved base configuration을 상속한다. 오래된 Legacy라는 이름으로 바꾸지 않는다. 현재 catalog의 iters=200은 원래 short-budget의 고정값이 아니다. 다음 계약은 실제 상속값과 runtime override를 모두 출력·동결해야 한다.

물리 호출을 맞추는 비교는 선언 cap과 실제 평가량을 따로 보고한다. 개발 panel에서 baseline budget mapping을 정한 뒤 확인 panel에서는 mapping을 변경하지 않는다. burst와 cache/proof bypass를 모두 포함한다. `summarize_budget_fairness`의 5% root-visit spread는 telemetry flag로 유지하고, strength margin이나 physical-call matching의 대용으로 쓰지 않는다.

## 2. 첫 코드 단위: 동일 b/r의 opponent-reply 관측

원래 b/r를 유지하여 관측 축만 먼저 바꾼다. 같은 NN 모델과 같은 parent k0 정지를 사용한다. 최대 96개 역사적 개발 root를 canonical family당 하나 이하로 선택하고, seed/ply를 pre-query feature로 층화한다. 기존 260쌍의 parent-policy continuation label을 재사용하며 새 관측의 성능 확인용 데이터로 주장하지 않는다.

새 opt-in native endpoint는 각 b/r 뒤에 하나의 legal·proof-safe 상대 응수를 둔다. 응수는 같은 child evaluator의 동결 prior로 결정하고 ID로 tie를 깬다. 전술 solver를 별도로 호출한다면 그 비용도 cap에 들어가야 한다. full B32 응수 검색을 숨은 무료 계산으로 사용하지 않는다.

세 채널을 비교한다.

- O1: 기존 first-return.
- O2: 상대 응수까지의 직접 root-player return과 선택된 응수 identity.
- O12: 둘의 결합.

한 번의 결합 관측에서 두 ablation을 만들 수 있다. b/r child 두 개와 그 reply child 두 개를 합쳐 root당 추가 physical call 상한 4, 공통 parent root 상한 1이다. 96 root면 추가 384 + 공통 96 = **최대 480회**다. 이것은 다음 개발 관측의 설계 상한이며 이번 감사에서 실행한 호출 수가 아니다. O2를 얻는 데 필요한 O1 node 비용을 기록하고, 공유 prefix 비용을 두 번 더하지 않는다. 새 endpoint가 아직 없으므로 cap·부호·direct return·legal/proof/cache receipt·no-buy parent 동등성을 먼저 구현·검증한다.

무료 b, 무료 r, 고정 구매, gated 구매를 분리한다. 가격을 낮춰 구매 횟수만 만들지 않는다. 고정 구매 개발 arm은 gate가 거절하는 상태도 관측하여 selection bias를 줄이는 데 쓰고, 실제 deployed arm의 비용과 혼동하지 않는다.

## 3. 관측과 estimator의 구분

동일한 b/r, same evaluator, 같은 free baseline에서 채널별 conditional decision regret와 순효용을 비교한다. 기존 선형/global-covariance 모형, train-family 안에서만 scale을 정한 shrinkage 모형, 미리 지정한 작은 interaction 모형 하나를 대조한다. 기준 free decision을 공유한 채 channel effect를 측정해야 prior readout의 변경이 새 정보의 이득으로 섞이지 않는다.

Canonical family를 바깥 fold로 나누고, scale·regularization·모형 선택은 그 안에서 한다. Global MSE, conditional MI, resolved variance는 보조 지표다. 주 지표는 best-free 대비 net utility, 의사결정 regret, 경계 부근 calibration, 실제 추가 비용이다.

FEP의 precision 직관은 예측 분포의 보정 여부로 검사한다. 통합 정보의 직관은 두 채널의 조건부 의사결정 기여 및 interaction으로 검사한다. 이 수치를 생물학적 IIT Phi로 부르지 않으며, EVSI에 근거 없는 MI 보상을 다시 더하지 않는다.

## 4. 후보 집합과 다중 계산의 구분

관측/estimator 비교가 끝난 뒤 채택한 채널을 고정하고 highest-prior rival와 deterministic tactical rival를 비교한다. 처음부터 rival와 채널을 함께 바꾸지 않는다. Joint query가 individual query보다 나은지 별도 대조를 유지한다. 상호작용이 없으면 그 조합을 접고, 단순 관측에서 이득이 있으면 불필요한 복잡성을 도입하지 않는다.

다음 작은 실험의 결과에 따른 분기는 다음과 같다.

| 결과 | 해석 | 후속 행동 |
|---|---|---|
| 같은 모형/후보에서 O2 또는 O12가 개선 | 관측 제약을 푼 효과 | 새 family에서 해당 채널을 확인 |
| O1 그대로 estimator 변경만 개선 | 추정·표현 병목 | 복잡도를 제한한 estimator 확인 |
| 채널/모형 그대로 rival만 개선 | 후보 coverage 병목 | 후보 선택을 GM controller의 명시적 행동으로 확장 |
| 모두 불확실 | 검출력 부족 또는 미해결 기전 | 별도 informative family를 늘리고 unresolved 유지 |
| 선언한 모든 개입의 상한이 실용 threshold 아래 | 해당 클래스의 운영상 수렴 | 그 클래스의 추가 튜닝을 종료하고 더 넓은 문제로 이동 |

‘평균이 유의하지 않음’을 수렴으로 번역하지 않는다. 선언한 유한 intervention 집합에 대한 동시 불확실성 상한과 practical threshold가 필요하다. 단일 family에만 의존하는 긍정 신호는 개발 후보로 남기되 일반 성능 승격 근거로 삼지 않는다.

## 5. 다중 게임의 역할 재배치

Rapfi, Go9, Hex7/MoHex를 우선 진단 lane으로 둔다. 이는 다양한 게임을 포기하는 결정이 아니라, 이미 기록된 비용·신호에 따라 첫 판별 비용을 제한하는 설계다. 나머지 체스·Go5·Hex 및 rollout lane은 통제된 확인 단계에 유지한다. 서로 다른 Hex evaluator를 같은 독립 game family처럼 합산하지 않는다.

SEQ100/SEQ50는 game-specific parent 뒤에 붙이는 정확한 연산자다. D100/H50 선택과 completion 절약을 분리하고 equal-cap과 실제 평가량 matching을 모두 제시한다. 체스의 미종료 결과는 draw로 바꾸지 않는다. 시간 비교는 동일 host scheduling과 CPU/wall 반복을 동결한 별도 비용 지표로 남긴다.

## 6. MathHarness를 다음 실행 입력에 연결

현재 15개 strength mass와 기존 evidence ID는 byte 단위로 동결했다. 이번 재분석을 다시 곱해서 ‘새 posterior’를 만들지 않는다.

`replan104.py`는 실제 `MATHHARNESS103_FROZEN.json`과 `RESEARCH_ALLOCATION104.json`을 읽어 `NEXT_PLAN104.json`을 생성한다. 역사 mass는 **64개 mutation 제안 슬롯**에 사용한다. 각 gene을 최소 1개 보존한 뒤 남은 슬롯을 largest-remainder 방식으로 배분한다. 64는 향후 제안 예산의 설계값이지 경기 수·신경망 학습 가중치·새 성능 표본 수가 아니다. 새 관측을 검사하는 필수 대조는 이 순위에 밀려나지 않는다.

계획 생성기의 입력 가중치를 메모리 안에서 크게 바꾸면 해당 gene의 슬롯 수가 실제 바뀌는지 검산하고, 원 파일은 그대로인지 확인한다. 따라서 가중치 장부→실제 차기 proposal 생성의 연결은 코드로 검증할 수 있다. 이후 각 슬롯을 물리 실험으로 승격하려면 해당 parent·관측·비용 계약과 one-component mutation mapping이 있어야 한다. 아직 실행하지 않은 mutation을 성과로 집계하지 않는다.

## 재개 명령과 경계

감사 재현:

```bash
python3 /home/cosmosapjw/quantum/research/quartz_audit104_20261201/docs/research/quartz_audit104_20261201/verify104.py
```

실제 가중치를 소비하는 계획 재생성:

```bash
python3 /home/cosmosapjw/quantum/research/quartz_audit104_20261201/docs/research/quartz_audit104_20261201/replan104.py
```

이 명령들은 새 대국을 시작하지 않는다. 후속 연구를 재개할 때의 첫 구현 대상은 위의 최대 4-call reply-probe endpoint다. 확인 대국 전에 NI margin, effective-budget mapping, practical threshold를 별도 동결한다. 이 감사는 판정·계획·재현코드·백업·게시까지 완결하며 다음 전체 연구 사이클을 자동 시작하지 않는다.
