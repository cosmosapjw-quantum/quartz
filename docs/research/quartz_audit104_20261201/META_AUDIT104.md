# Origin103 이후 연구과정·MathHarness·원동기 감사

범위: Origin100–103의 연구 보고서, Origin103의 가중치·활성 실행 경로, 원 Git blob. 저장소와 원자료는 읽기 전용으로 검사했다. 새로운 경기, 새 가중치, 정책 배포는 수행하지 않았다. 이 보고서는 독립 감사자의 한 번의 검토 결과이며 후속 전체 연구 사이클의 실행 결과가 아니다.

## 판정

**현행 관측·후보·비용 조건 안의 국소적인 개선 여지 감소는 지지된다. 연구 전체의 수렴은 식별되지 않는다. 다음 투자는 같은 first-return 채널의 재조정에서 판별 가능한 관측·행동 확장 실험으로 옮기는 것이 타당하다.**

가장 강한 수렴 측 근거는 기존 무료 선택을 보존하는 데 필요한 실제 호출이 이미 작다는 점, 유료 first-return의 추가 순효용이 음수라는 점, 대부분의 대응 경기에서 정책 수순이 같았다는 점이다. 반면 활성 정책은 parent가 k=0에서 정지한 일부 root, parent와 최고 prior rival 한 쌍, 두 개의 1차 반환, 12개 선형 feature와 전역 잔차 covariance로 제한된다. 이 제한 밖의 계산 가치를 판정한 실험은 아니다.

## 발견과 근거

### Watch / 높은 확신 — 증가율의 시계열이 고정된 estimand가 아니다

Origin100은 PAID_PRIOR/PC_ADD/PC_JOINT 대 COMPACT_GEOM, Origin101은 동일 모델의 native 이식과 H50 대 D50/D100, Origin102는 CAL_PRIOR 및 Gaussian 정보구매, Origin103은 실제 parent continuation에 맞춘 ANCH_PRIOR와 유료 관측이다. 새 opening 집단과 primary 층화도 바뀌었다. 예를 들어 primary NN family 수는 100의 12, 101의 16, 102/103의 20이고, 101의 immediate-win proof 8개와 103의 proof 4개는 strength 표본에서 분리했다.

Rapfi H50−D100의 평균 순효용은 101에서 +0.2346875, 102에서 +0.014875, 103에서 −0.1781875다. 이는 서로 다른 opening 집단에서 같은 후보 효과가 흔들린다는 신호이며, 새 알고리즘의 연속적인 한계개선량으로 해석할 수 없다. NN의 단일-family 개선도 100, 101, 103에서 반복되지만 각 기준과 표본이 다르다.

영향: 현재 결과만으로 학습곡선의 1차·2차 도함수나 일반 수렴률을 추정하면 표본 구성, 비교대상, 비용 및 정책 변화가 섞인다. 최소 교정: 다음 연구계획에서 같은 evaluator·opening 분포·baseline·효용·실효 예산을 갖춘 기준 panel과, 새 가설 판별을 위한 별도 개발 panel을 명시한다. 과거 panel의 재분석은 새 독립 성능 credit이 아니다. 다음 모듈: context-survey / task-creation.

### Watch / 높은 확신 — 구매 절제의 이득을 정보 구매 성공으로 읽을 위험

WEIGHT_UPDATE103.json의 HURDLE signal은 KG_FULL−FIXED_FULL = +0.01125다. 그러나 KG_FULL−ANCH_PRIOR = −0.0001666667이며, ANCH_PRIOR는 같은 prior에서 무료로 수를 바꾸는 arm이다. 따라서 HURDLE의 양의 갱신은 대부분 무익한 고정 구매를 피한 비용 성과다. 정보가 새로운 좋은 선택을 열었다는 증거가 아니다.

20-family credit vector를 직접 계산하면 INFO_PAIR−PREDCODING−INTERACTION = 0이 모든 family에서 정확히 성립한다. 네 NN credit의 행렬 rank는 3이며 HURDLE와 INFO_PAIR의 상관은 −0.9974772675다. HURDLE+INFO_PAIR의 비영점 family는 1개, 평균은 −0.0001666667다. 원 weight 코드와 문서는 이미 같은 자료의 상관된 투영임을 명시하므로 이를 실제 likelihood 중복 오류로 판정하지 않는다.

최소 교정: 다음 연구 결과표에서 무료 선택 가치, 조건부 관측 가치, 불필요한 계산 회피 가치를 별도 열로 고정한다. 모든 paid arm의 primary 비교대상은 동일 정보에서 가능한 최선의 무료 행동이다. 다음 모듈: task-creation / implementation.

### Info / 높은 확신 — 단계 반복에 의한 가중치 중복 적립은 발견되지 않음

MATHHARNESS103.json의 evidence ID는 21개이고 고유 ID도 21개다. Origin103 R01–C06에서는 evidence_count가 17, C07에서 20, C08에서 cost-only를 포함해 21이 된다. Origin103의 raw mass 변화는 C06→C07 한 번뿐이다. 20단계의 snapshot이 20개의 독립 실험으로 계산되지는 않는다. 현 코드의 hash 검증과 이미 존재하는 ID 거부도 확인했다.

15개 gene의 양의 질량은 보존된다. Origin103에서 5개만 새 비교 신호로 갱신되었고 나머지 10개의 원시 질량은 그대로다. 정규화 bank의 작은 변화는 독립 실험 효과가 아니다. 현재 감사는 같은 원자료 재분석이므로 성능 evidence mass를 또 변경할 근거가 없다. 다음 모듈: none.

### Watch / 높은 확신 — MathHarness의 연구 우선순위와 실제 실행 사이 연결이 약함

활성 소비 경로를 확인했다. anchor103.py는 PRICE=.01, 6개 ARMS, 12개 feature, alpha=2를 고정한다. 새 MODEL103은 260개 parent-aligned continuation pair를 family 가중 1로 적합하며 이 계산에 MATHHARNESS103 bank는 입력되지 않는다. arena103.py는 동결된 모든 arm을 균등 실행한다. native103.py→native101.py는 frozen NN_MODELS100을 읽는다. src에서 MATHHARNESS103, nn103_proposal, INFO_PAIR, SEQ_CERT 직접 참조는 없다.

즉 Origin103의 bank 및 phenotype proposal은 차기 탐색 제안 장부이며, 이번 적합·acquisition·arena 배분을 자동 조절하는 훈련 가중치가 아니다. 이것은 현재 문서의 명시적 scope와는 일치한다. 다만 사용자가 기대하는 ‘누적 자료에서 다음 실제 알고리즘으로 이어지는 적응’에는 별도 연결 계약이 필요하다. 사람의 설계 판단에 간접 사용되었을 가능성까지 배제하는 주장은 아니다.

최소 교정: 원 gene mass와 별개로 다음 연구가 선택하는 실험, 비용 상한, 예상 판별 대상, source evidence IDs, 중단/진행 조건을 담은 research-allocation policy를 만든다. 이 정책을 다음 plan generator가 소비해야 한다. Weight 수치가 바뀌었다는 사실만으로 적응형 연구가 실행되었다고 하지 않는다. 다음 모듈: implementation.

### Watch / 높은 확신 — 원래 목표와 현재 pilot 비교의 간극은 열린 의무

원 Git THESIS.md(7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab) P2는 Gomoku7×7 short-budget에서 A1_legacy_base/legacy_quartz 대비 nn_evals_per_move가 30% 이상 줄고, 사전 비열등성 margin을 만족하며, effective-budget-normalized 비교를 요구한다. 최근 B32/B128 상대 대국과 U=Y−λC의 개선은 이 조건과 동일하지 않다. 원 P3는 macro 구조가 checkpoint skill에 대해 불변이면서 VOC-tightness는 증가하는 double pattern이며, VOC는 offline oracle로 측정하고 runtime 입력으로 쓰지 않는다.

Origin103 DRIFT는 이를 이미 open으로 적고 있다. 따라서 목표를 몰래 바꾼 것으로 판정하지 않는다. 다만 반복 pilot가 원 P2와 연결되는 실험을 계속 뒤로 미루면 연구과정의 실질적 drift가 될 수 있다. 최소 교정: 새 정보채널 개발을 소규모 진단으로 먼저 판별한 뒤, 유망 후보에만 원래 A1 기준과 예산 정규화를 포함한 확인 연구를 배정한다. 다음 모듈: task-creation.

## 수렴 측의 가장 강한 경우와 그 경계

Origin103 primary PAID_PRIOR는 120경기에 자기 평가 73회, 대국당 0.6083333회, 자기 수당 0.26449275회다. 현재의 경기와 행동을 보존하며 오직 이 호출만 없애는 최상의 비용 절감이라도 λ=.01에서 대국당 순효용 +0.00608333이 상한이다. 이는 해당 realized trajectory의 산술적 headroom이며 새 정책의 기력 또는 다른 분포에 대한 상한이 아니다.

고정 정보구매는 무료 prior보다 순효용을 떨어뜨렸고 KG의 유일한 추가 승리는 무료 prior도 선택한 수였다. 그러므로 현 first-return 구매 채널을 그대로 둔 추가 threshold 조정의 기대 기여는 낮다. 그 결론은 parent k0 stop, 선택된 b/r, 현재 가격과 모델에 국한된다. 상대 응수, 더 넓은 후보 집합, 다른 중간 검색 상태의 정보가 무가치하다는 결론은 나오지 않는다.

## 재정식화 제안

1. 목표를 ‘계속 새 후보를 만들어 전향 대국을 늘린다’에서 ‘개선 여지가 어디서 사라지는지 적은 비용으로 구별하고 유망 경로만 확장한다’로 바꾼다. 이것은 원래 decision-loss reduction / compute 원리를 연구과정 자체에 적용하는 것이다.
2. 성능 장부는 보존한다. 현재 감사와 중복 계산의 strength credit은 0이다. 별도 연구배분 정책에는 특정 후보의 예상 승률이 아니라 falsifiable bottleneck, 구별할 결과, 필요한 최소 관측, 총 비용 상한을 기록한다.
3. 첫 실험은 같은 root와 parent-relative targets에서 기존 first-return과 opponent-reply 채널의 결정 관련 예측을 비교한다. global observation MSE가 아니라 무료 선택 대비 OOF decision regret, net value, 비용 및 calibration을 평가한다. 기존 labels를 정답 oracle처럼 사용하지 말고 finite deterministic continuation target의 범위로 유지한다.
4. candidate-set 병목은 별도로 검사한다. 현 highest-prior rival를 유지한 관측 확장과, 동일한 관측을 유지한 rival 확장을 분리한다. 두 축을 한 번에 바꾸면 실패 원인을 다시 식별하지 못한다.
5. 학습/모형 병목은 개발 자료에서 baseline feature와 확장 feature의 nested family-disjoint 예측, decision-boundary 주변 calibration으로 확인한다. 표현력 확장이 정보를 새로 생성하지 못한다는 점을 명시한다.
6. 유망한 개발 차이가 있으면 새 family에서 확인한다. 단일 family 제거 후 효과 소실, 무료 arm보다 낮은 net, 위험한 censor 처리, 원래 예산 기준 미충족이면 승격하지 않는다. 한 개의 유효한 개선 가족만 존재할 때 단순 BB의 양수 확률을 일반화 증거로 사용하지 않는다.
7. 동일 관측/후보 클래스 안의 상한과 비용 비교로 실질적 futility를 주장하려면 calibrated upper uncertainty까지 포함해야 한다. fitted variance가 작은 것만으로 전체 metacontrol의 no-go를 선언하지 않는다.

## 원본 identity

- MATHHARNESS103.json: eb7e2fcc28302f2e26c7dec86ea2f42ba088f7d071711b12d9f595ff3f70f059
- WEIGHT_UPDATE103.json: b962fc2d37f385cb3cb7c231c0c478e45a328478f138ca1aefad8adea045f345
- anchor103.py: 57faf5209fd1ded5b5f443c467d48327243e7085e9df29ae04a7e7554a5111f1
- arena103.py: 90234beed4120675f0a63753578e512839ed6f3b89511087e528b849c7239098
- native103.py: ec7279103d8e4f486dad2c036a1af2f908504f1d96ab31d2166291c7d3d542f2
- NN_ANALYSIS103.json: 74d9273969d9cc257db24059a15b5885e9e916328cc731e9c5886450ad5ba245
- 원 THESIS blob SHA256: 02ffa31af60ecbb1fa46f8bfebe4590caa365aca22f3c3d17817017a8ef5cb8f
- 원 QUARTZ_THEORY blob SHA256: f0e69d54e2e947b6be70f05babc5a58e00f09ce8e377364a6c1c6b272c3cfed3

실제 검사: remote read-only Python와 git show, 원자료가 기록된 family credit의 NumPy rank/correlation 계산, current source 소비 경로 검색. 실행환경과 전체 CI에 대한 새 검증은 이 감사 범위에서 수행하지 않았다.
