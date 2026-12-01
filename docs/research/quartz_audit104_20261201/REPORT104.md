# Quartz Audit104 — 수렴인가, 병목인가

## 판정

**현재 자료로 Quartz 전체의 성능 수렴이나 수렴률은 식별되지 않는다. 현재의 first-return·두 후보·parent k=0 정지 구조에서는 추가 구매의 수익이 낮고, 기존 수순의 평가 호출을 더 줄이는 여지도 작다. 다음 연구는 이 국소적 포화를 인정하면서 관측, 추정, 후보 집합, 평가 노출의 병목을 각각 분리해야 한다.**

이는 병목의 원인이 이미 하나로 확정되었다는 뜻은 아니다. 평가·추정량의 불일치와 낮은 노출은 직접 확인했다. 상대 응수라는 새 관측이 성능을 회복할지는 아직 실험하지 않았다. 이번 작업은 Origin103 자료의 재분석과 연구계획 재정식화이며 신규 대국과 신규 strength credit은 0이다.

기준 커밋은 `b5ee773ab90f71bdb8c023a5384a186d46048143`이다. 통계, 기전, 연구과정의 세 native reviewer가 서로 다른 질문을 담당했고, 부모가 원자료 재실행과 계산을 통합했다. 이들은 공유된 상위 대화 맥락을 가진 보완적 검토자다. 맹검 심사나 서로 다른 모델의 합의로 포장하지 않는다.

## 1. 먼저 ‘증가율 감소’라는 관측을 교정해야 한다

| 주기 | 대조 | 추가 승리 | 후보 경기 수 | 승점 차이 |
|---|---|---:|---:|---:|
| Origin100 | PAID_PRIOR − COMPACT_GEOM | 1 | 72 | +1.3889%p |
| Origin101 | PAID_PRIOR − COMPACT_GEOM | 1 | 96 | +1.0417%p |
| Origin103 | ANCH_PRIOR − PAID_PRIOR | 1 | 120 | +0.8333%p |

이 감소는 같은 추가 1승을 증가한 분모로 나누어도 생긴다. Origin103에서는 비교 정책까지 바뀌었다. 체크포인트 세 개와 가격 0.01은 같지만 primary family 수는 12→16→20→20이고, 층화와 opening 집합, Origin102→103 continuation target도 달라졌다. 따라서 이 점들을 하나의 learning curve에 적합해 한계개선량의 감소나 포화 상수를 추정할 근거가 없다.

외부 SEQ 절약의 410→236 호출도 IFULL100→IFULL50, opening, parent 선택이 달라진 비교다. 동일 개입의 동일 모집단에서의 수렴률이 아니다. Rapfi만 보면 절약은 44→53으로 늘었다. 문헌에서 평가 protocol 불일치와 소수 반복의 불확실성을 강조하는 이유가 이 상황에도 해당한다.[1]

근거: `STATISTICAL_AUDIT104.json`의 `historical_comparability`, `STATISTICAL_REVIEW104.md`, `META_AUDIT104.md`.

## 2. 긍정 효과보다 유료 관측의 비용 손실이 더 넓게 지지된다

Origin103의 primary NN 20 family, 체크포인트 3개, 양 역할을 재집계했다. 정책당 120경기다. U=Y−0.01C에서 Y는 −1/0/+1, C는 자기 physical evaluator 호출이다.

| 대조 | 평균 ΔY | 평균 추가 호출 | 평균 ΔU | 비영 효과의 분포 |
|---|---:|---:|---:|---|
| ANCH_PRIOR − PAID_PRIOR | +0.01666667 | 0 | +0.01666667 | 한 family의 한 경기만 패→승 |
| KG_FULL − ANCH_PRIOR | 0 | +0.01666667 | −0.00016667 | 같은 수순에 총 2호출 추가 |
| FIXED_FULL − ANCH_PRIOR | 0 | +1.14166667 | −0.01141667 | 12/20 family에서 비용 손실 |
| FIXED_DIFF − ANCH_PRIOR | 0 | +1.11666667 | −0.01116667 | 12/20 family에서 비용 손실 |

ANCH의 효과는 `[0,1,14,17]` family를 제거하면 정확히 0이다. KG_FULL과 ANCH는 120/120 대응 경기에서 전체 수순이 같다. FIXED_FULL의 손실은 어느 family 하나를 빼도 남으며, leave-one-family-out ΔU 범위는 [−0.01201754, −0.01052632]이다. 따라서 유료 first-return이 무료 선택을 개선했다는 해석은 현재 자료에 맞지 않는다. 기존 PAID_PRIOR incumbent를 유지한다.

### Bayesian bootstrap의 의미

ANCH의 family effect는 (1/3,0,…,0)이다. Bayesian bootstrap은 양의 Dirichlet 가중치를 부여하므로 평균이 거의 확실하게 양수다. 정확한 95% 구간은 [0.0004438763,0.0588223039]이며, 기존 8192회 Monte Carlo 구간의 차이는 표본오차 범위다. 이 계산이 미관측 negative family를 배제해 주지는 않는다.

일반 family bootstrap은 유일한 양의 family를 뽑지 않을 확률이 (19/20)^20=0.3584859224다. K~Binomial(20,0.05)일 때 평균은 K/60이므로 exact empirical 95% percentile 구간은 [0,0.05]다. 한 비영 family의 부호 교환 진단은 one-sided p=.5다. 둘 다 관측 support에 조건부인 진단이며, 고정 benchmark의 모집단 대표성을 증명하지 않는다. Wolfram Language와 Python으로 수치를 교차 확인했다.

근거: `CAS104.json`, `VERIFICATION104.json`, `STATISTICAL_AUDIT104.json`.

## 3. 어디까지는 포화라고 말할 수 있는가

### 수순 보존 비용 절약의 남은 상한 — derived / numerically checked

PAID_PRIOR의 primary 120경기 자기 호출 합계는 73회다. 같은 수순·승패를 보존하면서 이 호출을 전부 없애도 순효용 이득은

\[
\Delta U_{\rm cost}\le 0.01\frac{73}{120}=0.00608333
\]

이다. 이는 현재 realized trajectory의 비용 감소 상한이다. 더 강한 의사결정, 다른 분포, 다른 action set에 대한 상한으로 확장하지 않는다.

### 현재 b/r의 항상 구매 방식 — numerically checked

260개 역사적 parent-aligned 쌍, 126 family에서 실제 continuation 결과를 모두 알고 b/r 중 최선을 선택하는 사후 oracle의 평균 개선은 E[D₊]=0.02113851이다. 모든 context에 고정 가격 .02를 지불하면 .00113851만 남는다. 이 값은 동일 표본의 무조건 구매 방식에 대한 진단이다. 선택구매, 다른 rival, 다른 방문분포, 실제 cache 비용을 포함한 전역 상한은 아니다.

### 평가 노출 부족 — implementation/data verified

Primary PAID 120경기 중 59경기는 자기 evaluator 호출이 0이고, 20 family 중 8개는 세 체크포인트와 양 역할의 여섯 조건에서 모두 0이다. Early는 72경기 중 14개, mid는 48경기 중 45개가 zero-call이다. 이 표본은 현재 정보 구매의 차이를 많이 발생시키지 않는다. 기존 표본을 사후 제거하지 않고, 다음에는 대표 평가와 unresolved tactical diagnostic panel을 별도로 사전 정의해야 한다.

## 4. 관측 부족과 모델 부족을 구분한 결과

등록된 MODEL103을 원자료에서 독립 재구성한 최대 오차는 1.10×10⁻¹⁵다. 구현식의 재현은 확인됐다. 그러나 DIFF 관측 covariance 분모의 97.5328%가 .01 prior에서 나온다. 따라서 작은 fitted MI를 실제 채널의 정보가 거의 없다는 측정값으로 해석할 수 없다.

같은 3개 family fold에서 그 prior를 1, .1, .01, 0배로 줄였다. DIFF의 threeway 순가치는 모두 −.000449735, FULL은 모두 −.000489418이었다. DIFF 구매는 항상 0, FULL 가중 구매율은 .00264550이다. **floor만 없애면 성능이 회복된다는 단순 설명은 지지되지 않는다.** 더 좋은 estimator나 관측이 없다는 결론까지는 가지 않는다. 이 sensitivity는 사후 개발자료 분석이고 estimator 선택의 새 검증 표본이 아니다.

현 controller가 탐색한 클래스는 parent k=0 정지, parent b와 최고 prior rival r, 첫 반환 두 개, 12-feature 선형 평균과 전역 covariance다. 상대 응수, k>0의 다른 결정을 포함한 방문분포, 다른 rival, 조건부 상호작용은 충분히 검사되지 않았다. 정보집합과 정책집합 확대가 주는 잠재 이득은 `THEORY_AUDIT104.md`에 직접 유도했다.

정확산술 반례에서는 두 계산 각각의 EVSI가 0이어도 두 계산을 함께 하면 EVSI=1/2, 총 비용 .2를 뺀 이득 .3이 된다. 이는 Quartz에 그런 synergy가 존재한다는 증거가 아니다. 현재 한 단계 gate의 정지를 전체 metacontrol 수렴으로 확대하는 추론을 반박한다. Hay et al.의 myopic/optimal 구분과도 일치한다.[2]

## 5. 메타인지 감사: 연구 장부의 최적화와 실제 연구의 최적화를 연결한다

MATHHARNESS103은 21개 evidence ID 모두 고유하며 20단계 중 raw mass가 변한 것은 C07 한 번이다. 단계별 snapshot을 새 경기로 중복 적립하는 오류는 발견하지 않았다.

다만 HURDLE의 +.01125는 KG_FULL−FIXED_FULL이다. 이는 무익한 고정 구매를 피한 이득이며, 무료 ANCH 대비 정보 구매 이득은 −.00016667이다. 네 NN credit vector의 rank는 3, HURDLE와 INFO_PAIR의 상관은 −.997477이다. 원 기록이 상관된 비교임을 이미 명시하므로 새로운 독립 likelihood 오류로 판정하지 않는다.

현재 MathHarness bank는 MODEL103의 loss, acquisition, 동결 arm의 대국 배분을 직접 바꾸지 않는다. 차기 탐색 proposal 장부라는 문서상 scope와는 일치하지만, 누적 데이터→실제 다음 실험이라는 연결은 약하다. 이번에는 strength mass를 동결하고, 별도 연구배분 정책과 이를 읽는 계획 생성기를 산출한다. 설계자의 실험 우선순위를 Bayesian 성능 posterior처럼 표시하지 않는다.

원 Git의 GM 분리 controller, P1 decision quality/compute, P2 30% 물리 호출 절감과 비열등성, P3 skill double-pattern을 보존한다. 원 P2는 B32 pilot의 순효용과 같지 않다. 추가 source resolution에서는 원 SSOT의 비열등성 margin 수치와 실효 예산 matching의 완결된 계약을 찾지 못했다. root-visit 평균의 5% spread 진단은 그 margin이 아니다. 이 의무는 후속 확인 연구 시작 전에 고정해야 하며 이번 감사에서는 임의 수치로 대체하지 않는다.

## 6. 판정표와 후속 방향

| 설명 | 현재 판정 | 방향 |
|---|---|---|
| 전체 Quartz가 수렴했다 | unresolved | 보편적 no-go/프로젝트 종료를 선언하지 않음 |
| 동일 수순의 추가 호출 절감 여지가 작다 | derived, 현재 표본에 한정 | 추가 미세 절약의 우선순위를 낮춤 |
| 현재 first-return 구매가 무료 선택을 능가한다 | 관측 자료가 지지하지 않음 | 해당 형태의 대규모 반복을 중단 |
| covariance prior만 바꾸면 회복된다 | 실행한 4개 sensitivity에서 지지되지 않음 | floor 튜닝을 주 연구로 삼지 않음 |
| 관측/후보 제한이 병목이다 | 구조는 확인, 인과는 unresolved | 한 축씩 바꾸는 작은 실험 |
| 평가가 실제 정보행동 차이를 적게 노출한다 | data verified | 대표 panel과 진단 panel을 분리 |
| 연구배분과 실행 입력의 연결이 필요하다 | source verified | 별도 정책을 계획 생성기에 연결 |

다음 실행 순서는 `PLAN104.md`, `RESEARCH_ALLOCATION104.json`, `NEXT_PLAN104.json`에 고정한다. 첫 성과 기준은 대국 수의 증가가 아니라 어느 병목을 해소하면 무료 기준보다 나은 결정이 가능한지다. 실행한 유한 intervention 집합의 이득 상한이 사전 실용 기준보다 작아졌을 때만 그 집합의 운영상 수렴으로 분류한다. 정밀도가 부족하면 unresolved다.

## 검증·보존 상태

정확한 실제 실행 결과는 `VERIFICATION104.json`; source와 원 Git blob identity는 `SOURCE104.json`; 단계별 게시·백업은 `STAGES104.jsonl` 및 별도 `PUBLICATION104.jsonl`에 기록한다. 추가 production 코드 수정, 신규 NN 훈련, 신규 대국, 전체 repo CI는 이 감사의 산출물이 아니다. 이전 원자료와 가중치의 byte identity를 보존한다.

### 출처

[1] Agarwal et al. (2021), *Deep Reinforcement Learning at the Edge of the Statistical Precipice*, Section 6. https://proceedings.neurips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf

[2] Hay et al. (2012), *Selecting Computations: Theory and Applications*, Definition 6, Theorems 7/9, Section 4. https://www.auai.org/uai2012/papers/123.pdf

프로젝트 수치는 별도 표시가 없는 한 `STATISTICAL_AUDIT104.json`, `MECHANISM104.json`, `META_AUDIT104.md` 및 잠긴 Origin103 원자료에서 나온다. 문헌 주장과 직접 계산을 구분한다.
