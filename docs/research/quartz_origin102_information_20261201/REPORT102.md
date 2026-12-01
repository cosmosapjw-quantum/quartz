# Quartz Origin102 — 실제 정보구매와 추천 보존 조기 종료

## 결론

Origin102는 이론 R01–R10에서 유도한 두 구성, 실제 분기 관측을 구매하는 NN controller와 외부 엔진의 인증 조기 종료를 구현했다. 고정한 전향 대국 1,584국을 모두 실행하고 원시 기록을 검산했다. NN 936국, Rapfi 144국, 체스·바둑·Hex 504국이며 총 16,096수와 물리 평가 437,473회다. 모두 종국까지 진행됐다.

외부 엔진의 SEQ100은 IFULL100과 비교한 144개 시작 국면·역할 조합에서 수순과 승패를 보존하면서 강제 방문 452회, 물리 평가 410회를 줄였다. 이 결과의 새 성능 이득은 호출 절감이다. 별도 직렬 실험의 CPU·경과 시간 차이는 게임 설정마다 부호가 달랐다.

NN에서는 고정 정보구매가 점수를 높이지 못했고 비용만 늘었다. KG controller는 가격 0.02에서 모든 구매를 거절해 그 낭비를 피했지만, 기존 PAID_PRIOR보다 강한 NN 정책을 만들지는 못했다. 기존 정지 정책을 보존하면서 정보행동을 붙이는 것이 다음 구현의 우선순위다.

근거 상태는 구분한다. Gaussian 정보이득과 bounded-return 인증 명제는 명시한 전제에서 derived, CAS·유한 계산은 numerically checked, 새 프로토콜과 실제 대국은 implementation-verified다. 일반 게임에서의 승률 향상, IIT의 Phi, 원래 P2 전체 달성은 주장하지 않는다.

## 1. 데이터, 평가기와 비교 단위

누적 MQFT Q02/Q03 자료와 Origin97/99 등의 기록에서 의미상 중복을 합친 4,078개 context, 1,141개 root를 재사용했다. 두 행동의 첫 backup과 이후 효용 라벨이 함께 있는 192개 root에서 238개 unordered pair, 115개 canonical family를 구성했다. 반환값과 라벨의 충돌은 0이었다. 원본과 변환 결과의 해시는 DATA_AVAILABILITY102.json과 REUSE102.json에 기록했다.

NN은 기존 체크포인트 41·101·211을 양쪽에 동일하게 사용했다. 규칙은 7×7, 4목 승리이며 baseline은 B32다. 새 24개 family 중 early12와 mid8을 주 분석에, 즉승을 갖도록 구성한 proof4를 구조 검증에 사용했다. 각 family와 체크포인트에서 후보 여섯 개의 두 역할 대국 및 baseline 물리 selfmirror 하나를 실행해 936국이 됐다. 과거 4,269개 첫 네 수 family와 6,833개 전체 board family를 제외했다.

Rapfi는 15×15 freestyle, B128 baseline과 동일 평가기를 사용하는 후보 네 개를 새16family에서 비교했다. 나머지 게임은 Stockfish를 연결한 체스, GNU Go를 연결한 Go5/Go9, rollout 또는 MoHex를 연결한 Hex5/Hex7이다. 각 경로에서 새8family, 후보 네 개의 두 역할, B32 물리 selfmirror 하나를 사용했다. 같은 크기의 Hex 두 평가기는 시작 family를 공유하므로 독립 게임 집단으로 합치지 않았다.

주 분석 효용은 U=Y-lambda*C_own이다. Y는 자기 관점의 승리+1·무승부0·패배−1, C_own은 실제 자기 평가 호출이다. lambda는 NN/일반게임0.01, Rapfi0.002로 사전 고정했다. 자기 역할을 먼저 평균하고 NN 체크포인트를 family 안에서 평균했다. 8,192개의 공통 Dirichlet family 가중치로 paired Bayesian bootstrap을 계산했다. 이 구간은 관측 family의 경험적 지지에 조건부이며 모집단 보증이나 독립 체크포인트 3배 표본을 뜻하지 않는다.

체스96ply, Go5 100ply, Go9 160ply 등의 종료 한계는 경기 전에 고정했다. 미종국은 검열 구간으로 취급하도록 구현했으며 이번 표본에서는 검열이 발생하지 않았다. 체스 후보 대국은 모두 무승부여서 이번 표본의 체스 승률 구분력은 없다.

사용 가능한 신경망 환경은 CPU 전용이었다. NN3·Rapfi2·일반게임6 worker를 사용하고 내부 수치 라이브러리를 단일 스레드로 제한했다. 두 native 실행파일은 직렬 release build로 만들었다. 평가기 바이너리, checkpoint, rules, plan, 분석 코드의 exact hash를 세 freeze manifest에 고정했다.

## 2. 명제에서 실행 코드까지

### 2.1 공동모형과 관측의 결정 가치

행동 b,r에 대해 Z=(R_b,U_b,R_r,U_r)를 정의한다. R은 첫 번째 실제 root-backed return, U는 현재 정보행동 이후의 payoff와 미래 자기 호출 비용이다. 학습 라벨의 연속 정책은 기존 GEOM 대 B32다. 이 U를 새 controller가 반복 적용되는 정책의 효용과 동일시하지 않는다.

각 행동의 기존 raw feature24개를 연결한 x∈R^48을 사용한다. 두 행동을 교환한 표현을 반가중치로 추가하고 family별 총 가중치를1로 둔다. alpha=2에서

P=(alpha I+X^T W X)^(-1),
M=P X^T W Z,
S=(I_4+E^T W E+alpha M^T M)/(2+sum_i w_i),
Sigma(x)=(1+x^T P x)S

를 사용한다. 이는 명시한 regularized Gaussian working model이며 정확히 주변화한 Student-t posterior라는 주장은 아니다. 3-fold 분할은 family로 고정하고 역할·체크포인트·swap을 같은 fold에 둔다.

D=U_r−U_b, O=(R_b,R_r)라 쓰면 조건부 평균은

m_plus=m+c^T V^(-1)(O−mu_O),
s^2=c^T V^(-1)c,
Var(D|O)=v−s^2

이다. 여기서 V=Cov(O), c=Cov(O,D), v=Var(D)이다. 관측 전 m_plus는 N(m,s^2)이므로 두 행동 사이 기대 결정이득은

G=s*phi(|m|/s)−|m|*Phi(−|m|/s),  s>0,
G=0, s=0

으로 적분된다. 한 쌍의 실제 추가 평가 수는 최대2이므로 G>0.02인 경우에만 구매한다. 공통 root 평가는 추가 두 관측의 비용과 구분한다. 이 식이 정당화하는 것은 해당 모형·효용·행동 집합 안의 선택이다. 실제 승률 보장이나 adaptive MCTS 반환의 IID 가정을 얻는 것은 아니다.

Sigma=tS이므로 V=tV0, c=tc0에서 slope V^(-1)c=V0^(-1)c0를 미리 계산할 수 있다. 구현은 매 root의 2×2 solve를 제거했다. 직접 4차원 조건부 계산과 compiled posterior의 역사적 real-pair 비교 최대 차이는 4.44e−16이었다.

상관 Gaussian belief의 knowledge-gradient와 계산의 terminal decision value라는 문헌적 출발점은 [Frazier–Powell–Dayanik2009](https://people.orie.cornell.edu/pfrazier/pub/CorrelatedKG.pdf), [Sezener–Dayan2020](https://proceedings.mlr.press/v124/sezener20a.html)다. 원 논문의 독립 측정 또는 MCTS 근사 조건을 새 프로토콜의 정리로 옮기지 않았다. 문헌 위치와 사용 범위는 LITERATURE102.json에 있다.

### 2.2 FEP·통합성 실험의 수학적 범위

고정 Gaussian에서 관측을 유지한 채 이차 precision-weighted prediction error를 최소화하면 위의 조건부 평균을 얻는다. 목표 변수에 대한 정보는

I(D;O)=0.5*log(v/(v−s^2)),
s^2=v*(1−exp(−2I)),
G<=s/sqrt(2*pi)

로 연결된다. 전체 관측의 정보량이 아니라 최종 효용 차이에 연결된 정보량을 사용한다. [Dao–Peter의 free-energy/MCTS 연구](https://arxiv.org/html/2501.13083v2)는 생성모형·지각·행동의 구분을 위한 문헌 맥락이며, 그 연구의 continuous-control 성과를 이번 게임 성과로 사용하지 않았다.

FULL은 공동 S를, ADD는 두 행동의 principal2×2 block만 남긴 block diagonal 공분산을 쓴다. 양의 정부호성과 공통 평균을 유지한다. 이는 통합 성분의 기여를 시험하는 구체적 covariance ablation이다. IIT의 Phi를 계산한 실험은 아니다.

새 관측 진단으로 공통 모드와 차이 모드도 분리했다. swap symmetry 때문에 V=[[a,b],[b,a]], c=(q,−q)이므로

m_plus−m=q/(a−b)*[(R_b−mu_b)−(R_r−mu_r)],
s^2=2q^2/(a−b).

공통 예측오차는 결정의 사후평균에서 소거된다. FULL 적합의 해소 분산 비율 s^2/v는1.29293e−6, 정보량은6.46464e−7nats다. 이 작은 값은 현재 fitted working model의 성질이다. 다른 모형·관측·게임의 불가능성을 뜻하지 않는다. 계산과 가정은 DECISION_MODES102.md/json에 기록했다.

### 2.3 외부 엔진의 추천 보존 종료

새 full/early 두 모드는 동일하게 b,r,b,r 순서로 방문한다. 첫 b,r 방문 뒤 현재 f64 누적합과 나머지 bounded return∈[−1,1]을 사용해 최종 readout score의 구간 [L_b,U_b], [L_r,U_r]를 계산한다. 최종 score와 같은 산술 순서·clamp·retention을 사용한다.

동점에서 b를 고르므로 L_b>=U_r이면 b, L_r>U_b이면 r를 인증한다. 둘 다 아니면 원래 두 방문을 더 수행한다. 평가 잡음의 IID 가정 없이, quiescent tree와 bounded backup·유한 산술·같은 readout이라는 전제에서 최종 추천을 보존한다. 물리 호출은 종단/캐시에 따라 생략한 방문 수보다 적게 줄 수 있다.

독립 R06 검토에서 signed relabeling과 직접 반환값 보존을 교정했다. 누적합 차분은 부동소수점 반올림으로 실제 반환과 달라질 수 있어, 새 프로토콜은 visit_path의 직접 반환을 기록한다. 정리와 반례, 유한 검산은 THEORY102.md 및 REVIEW_THEORY102.md에 남겼다.

## 3. 실제 코드 변경

생산 Rust 변경은 SOURCE_PATHS102.json의 다섯 파일이다. NN의 info102.rs와 k47_nn.rs에 같은 트리·캐시 안의 information102 요청을 추가했다. controller는 안전한 두 미해결 행동을 요청하거나 안전한 행동으로 정지하며, batch 전체를 방문 전에 검증한다. snapshots102와 batches102는 n,w, 경로, 직접 반환, logical/physical calls를 연결한다.

four_axis.rs, rapfi_k36.rs, quartz_multigame_decomp.rs에는 completion102 full/early를 추가했다. 기존 필드가 없는 요청은 원래 blocked 방문 순서를 유지한다. Python의 pair102.py는 적합·projection·구매 결정을, native102.py는 resident transport를 수행한다. NN·Rapfi·일반게임 실행기와 동결 분석기는 별도 파일로 분리했다. 사용 예와 실제 영수증 필드는 USAGE102.md에 있다.

이제 controller가 탐색을 마친 뒤 점수만 읽는 제약을 벗어나 실제 분기 관측을 구매할 수 있다. k=4는 재방문·부호·캐시 진단으로 검증했으며, 생산 통계정책은 첫 두 반환만 사용한다.

## 4. NN 결과

주 분석20family, 세 체크포인트, 두 역할이므로 각 후보120개의 물리 대국이다. 아래 비용은 후보의 자기 대국당 평균이다.

| 정책 | 승–무–패 | 점수 | 자기 평가 호출 | 평균 U |
|---|---:|---:|---:|---:|
| PAID_PRIOR | 97–0–23 | 0.80833 | 0.60833 | 0.61058 |
| CAL_PRIOR | 93–0–27 | 0.77500 | 1.01667 | 0.53983 |
| FIXED_ADD | 93–0–27 | 0.77500 | 3.10000 | 0.51900 |
| FIXED_FULL | 93–0–27 | 0.77500 | 3.05000 | 0.51950 |
| KG_ADD | 93–0–27 | 0.77500 | 1.01667 | 0.53983 |
| KG_FULL | 93–0–27 | 0.77500 | 1.01667 | 0.53983 |

B32 selfmirror는 주 분석에서60개 물리 대국이다. 두 논리 역할의 평균 payoff는 정확히0이고 비용은 전체의 절반이다. 이 기준의 평균 자기 호출은59.4다.

| 대조 | 평균 Delta U | family 95% Bayesian bootstrap |
|---|---:|---|
| FIXED_FULL−CAL_PRIOR | −0.020333 | [−0.028717,−0.012416] |
| FIXED_ADD−CAL_PRIOR | −0.020833 | [−0.029614,−0.012609] |
| FIXED_FULL−FIXED_ADD | +0.000500 | [−0.001177,+0.002311] |
| KG_FULL−CAL_PRIOR | 0 | [0,0] |
| CAL_PRIOR−PAID_PRIOR | −0.070750 | [−0.162304,−0.017883] |

FIXED_FULL은122번 구매해 사전 선택을 바꾸지 않았다. FIXED_ADD는124번 구매해6번 바꿨지만 합계 점수 향상은 없었다. 같은 checkpoint·전체 history에서 두 고정 정책이 구매한112개 root의 전체 관측 스냅샷과 직접 반환은 일치했다. 두 KG 정책은 각각 구매 가능한122개 root에서 모두 정지했다.

이 결과는 현재 가격에서 불필요한 정보구매를 피한 선택을 지지한다. 새 Gaussian 정지 정책을 기존 PAID_PRIOR 대신 채택할 근거는 아니다. 강제 관측 실패의 구체적인 부분은 보존하고, controller 연결과 직접 관측 API는 다음 mutation에서 재사용한다.

## 5. 외부 엔진 및 다중게임 결과

IFULL100과 SEQ100의 대응 대국144쌍 모두 전체 수순과 결과가 같았다. 아래 Delta calls는 SEQ−IFULL의 자기 대국당 평균, 절약 수는 대응 SEQ 대국 전체에서 합한 실제 호출이다. 효용 차이는 같은 승패에서의 비용 절감이다.

| 게임·평가기 | 대응 대국 | 실제 호출 절약 | 평균 Delta calls | 평균 Delta U | 95% 구간 |
|---|---:|---:|---:|---:|---|
| Rapfi15 | 32 | 44 | −1.3750 | +0.00275 | [0.00130,0.00454] |
| Chess/Stockfish | 16 | 61 | −3.8125 | +0.038125 | [0.02173,0.05817] |
| Go5/GNU Go | 16 | 32 | −2.0000 | +0.020000 | [0.00735,0.03714] |
| Go9/GNU Go | 16 | 152 | −9.5000 | +0.095000 | [0.05899,0.14317] |
| Hex5/rollout | 16 | 16 | −1.0000 | +0.010000 | [0.00445,0.01514] |
| Hex5/MoHex | 16 | 13 | −0.8125 | +0.008125 | [0.00247,0.01608] |
| Hex7/rollout | 16 | 47 | −2.9375 | +0.029375 | [0.01376,0.05052] |
| Hex7/MoHex | 16 | 45 | −2.8125 | +0.028125 | [0.01075,0.05583] |

Rapfi의 네 후보 D100/H50/IFULL100/SEQ100은 각각17승15패였다. 자기 호출 수는 H50 274.0625, D100/IFULL100 281.5, SEQ100 280.125였다. 이 표본은 H50의 retention 요소를 보존할 이유도 제공하지만 다른 게임의 결과와 같은 집단으로 합산하지 않는다.

순차 인증은 Rapfi23root와 다른 게임203root에서 발생했다. 총452방문을 생략했고 종단·캐시 때문에 실제 평가 절약은410회였다. 이는 전향 표본에서 추천 보존 코드가 작동한 증거다. 유효 예산을 같게 맞춘 모든 게임의 비열등성 또는 원래 P2의30% 절감을 새로 입증한 결과는 아니다.

## 6. 실패의 진단과 비용

고정 구매246건을 의미상 중복 제거한134root에서 95% 공동 관측 영역의 포함률은106/134=79.10%였다. 28개 이탈은 모두 checkpoint101의 짝수 ply였다. 역사적 적합에는 해당 조합이 없었다. 큰 오차는 두 행동에 공통이었고, 공통 잔차 RMS0.26678에 비해 두 잔차 차이의 절반 RMS는0.00116이었다.

따라서 관측 전체의 보정 실패와 결정 관련 차이 모드의 정보 부족을 구분한다. 현재 경기에는 선택하지 않은 행동의 반사실적 종단 효용이 없으므로 미래 utility-gap 보정을 새로 확인할 수 없다. INNOVATION_DIAGNOSTIC102.json은 후속 모델 설계를 위한 진단으로만 사용했고 독립 성능 증거로 다시 가중하지 않았다.

별도 NN 시간 실험은24개 역사적 family에서672요청을 수행했다. 첫 요청168개를 분리하고504개 반복을 주 분석에 썼다. 고정 selection은 checkpoint41/101을 각각12개 포함했고211은 포함하지 않았다.

| 정책 | 호출/요청 | 평균 CPU ms/요청 | 평균 wall ms/요청 |
|---|---:|---:|---:|
| B32 | 33 | 156.025 | 154.439 |
| PAID_PRIOR | 1.04167 | 6.277 | 6.158 |
| CAL_PRIOR | 1 | 6.255 | 6.252 |
| FIXED_ADD | 3 | 17.515 | 17.273 |
| FIXED_FULL | 3 | 17.777 | 17.604 |
| KG_ADD | 1 | 6.944 | 6.891 |
| KG_FULL | 1 | 7.303 | 7.196 |

KG_FULL−FIXED_FULL의 CPU 차이는 요청당−10.474ms, family bootstrap95% 구간[−13.111,−8.276]ms였다. KG_FULL−CAL_PRIOR는 같은 호출 수에서+1.048ms였고 구간[+0.223,+2.059]ms였다. 이는 이 시간표본의 실측 차이이며 분기문 자체의 인과적 비용으로 환원하지 않는다.

외부 시간 실험은18개 역사적 경로·국면에서 준비36회와 측정144회, 총180회를 직렬 실행했다. 네 경로에서 측정 호출이8회씩 줄고 다른 네 경로에서는 같았다. CPU와 wall의 부호가 섞였고, 같은 호출 수에서도 차이가 있었다. 짧은 반복·고정국면 결과를 일반적인 latency 보장으로 확장하지 않는다.

## 7. MathHarness 업데이트

매 단계의 가중치 상태와 hash는 STAGES102.jsonl에 기록된다. 독립 새 자료가 없는 단계에서 과거 결과를 다시 관측으로 더하지 않는다. R08에서 기존13유전자를 모두 보존하고 INFO_PAIR와 SEQ_CERT를 상속 사전질량으로 추가했다. 독립 관측 수는0이었다.

C07은 NN, Rapfi, 일반게임의 서로 다른 lock hash로 만든 신규 ID 세 개를 한 번씩 반영했다. 원시 질량 업데이트는

m_new=m_old*exp(clip((n/(n+8))*mean(Delta U)/0.10,−1,1))

이다. 세 NN credit은 같은 자료의 상관된 탐색 투영이며 독립 Bayes factor로 곱하지 않는다.

| 유전자 | 사전 원시질량 | 갱신 원시질량 | bank 전→후 |
|---|---:|---:|---:|
| INFO_PAIR | 1172.86673 | 1014.31433 | 979→859 |
| PREDCODING | 1006.76540 | 867.56321 | 840→734 |
| INTERACTION | 2130.90638 | 2138.53037 | 1779→1810 |
| SEQ_CERT | 1052.66595 | 1072.14282 | 879→907 |

나머지11개 원시 질량은 정확히 보존했다. 정규화 bank는15종, 합16,384다. 다른 항목의 정규화 수 변화는 새 개별 증거를 뜻하지 않는다. 게임별 phenotype proposal은 각 lane에서 따로 갱신했다. C08의 시간측정은 cost-only ID와 measured_cost102에 들어갔고 원시 질량·bank는 바꾸지 않았다. 새 대국 뒤 NN checkpoint나 공동모형을 재적합하지 않았다.

## 8. 전체 루프와 검증

| 이론 단계 | 실제 산출 |
|---|---|
| R01 | 다음 정보행동 목표·base·20단계 계약 고정 |
| R02 | 원전·repo 원동기·누적 자료·자원 확인 |
| R03 | observation/utility/현재 비용 및 주장 상태 분리 |
| R04 | Gaussian pair와 순차 인증의 유한 구성 |
| R05 | EVSI·precision update·정보량·완료 구간 유도 |
| R06 | 독립 증명 검토, 부호·직접 반환 계약 교정 |
| R07 | 정확/수치 판별 계산과 구현 의무 고정 |
| R08 | 두 mutation 선택, 기존 유전자 보존 |
| R09 | 48feature/4target, native API,1584국 설계 연결 |
| R10 | 원래 목표 drift map과 이론 종료 산출 |

| 코딩 단계 | 실제 산출 |
|---|---|
| C01 | baseline binary·평가기·생산 source identity |
| C02 | 식·자료·파일의 대응 관계 |
| C03 | 안정적 conditioning·tail·float endpoint 계약 |
| C04 | 구현 순서·자원·전향 분석 고정 |
| C05 | Rust/Python 정보행동·공동모형·조기 종료 구현 |
| C06 | 실제 평가기 tracer, 오류 거부, freeze |
| C07 | 전향1584국·독립 재생·한 번의 evidence update |
| C08 | 직렬852요청·전체 Rust test·비용 장부 |
| C09 | 독립 코드·원시 통계·가중치·수정 검토 |
| C10 | 보고·다음 구성·drift 결산·게시/백업 검증 |

실제 NN tracer는41/101/211 모두 k=0,2,4에서 물리 호출1,3,5를 확인했다. 직접 반환18개의 부호와 NN 응답 비교 최대차는5.55e−17이었다. proof 우회는 평가0회, 잘못된 설정20개는 평가 전 거부, 잘못된 callback8개는 추가 평가 전 거부했다. 실제 leaf·cache·terminal edge 사례와 전체 대국 재생도 검사했다.

release Rust 전체 테스트는 mcts_demo690통과·89ignored, quartz_multigame_decomp555통과·16ignored, 각각 실패0이었다. 이는 두 대상의 테스트 결과다. 기존 전체 repo Ruff/형식검사 문제가 해결됐다는 주장은 하지 않는다.

독립 C09 검토는 시간측정 코드가 NNLOCK102.json을 찾지만 실제 파일은 NN_LOCK102.json이라는 실행 포장 오류 하나를 발견했다. 원래 timing102.py와 선택 계획·경기 freeze를 보존하고 timing_run102.py 및 별도 execution manifest로 교정했다. 첫 실패는 평가 전 exit1로 보존했고 수정 실행은672요청 exit0이었다. 선택·질의·요약 함수의 AST는 그대로다. 수학·경기 코드·가격·표본을 결과에 맞춰 바꾸지 않았다.

## 9. 원동기 보존과 다음 단계

기존 QUARTZ_THEORY, 초기 Omok PRD, THESIS의 원 Git blob 세 개를 다시 읽고 exact identity를 남겼다. 별도 metacontroller, decision loss/compute의 균형, 원래 평가기와 MCTS의 분리, 통계물리·정보론적 구성을 유지했다. GameMaster double pattern, 유효 예산 정규화 비열등성,30% 호출 절감, zero-tunable 목표는 열린 목표로 보존한다. 기존 자료의 고예산 oracle은 런타임 정책에 들어가지 않는다.

다음 구현은 기존 PAID_PRIOR를 no-buy 분기의 기준으로 보존하는 정보 controller 연결이다. 결정 관련 차이 모드와 실제 연속 정책에 대한 상대 효용을 학습해야 한다. 외부 엔진에서는 이미 표현 가능한 H50 retention과 SEQ 인증 종료의 조합이 다음 mutation이다. 구체적인 API·수학적 수용 조건·데이터 요구는 NEXT102.md에 있다.

## 10. 게시와 백업의 재현

각 단계는 연구 branch의 commit/push와 local Dropbox 경로의 verified cumulative bundle·raw-data manifest를 만든다. 새 bundle을 검증하고 remote head를 확인한 뒤 이번 사이클의 이전 중복 bundle만 제거한다. 기반 history와 유일한 입력 ZIP은 보존한다.

최종 finalizer는20개 stage commit과 evidence hash, 그때의 MathHarness hash, remote head, 원래 frozen 파일, 수정 timing identity, 원시 대국·시간측정, 마지막 bundle과 백업 bytes를 확인한다. 최종 영수증은 RUN/FINAL_VERIFICATION102.json과 backup/FINAL_VERIFICATION102.json에 기록된다. 이는 local Dropbox 경로의 byte 검증이며 클라우드 동기화 상태에 대한 주장은 아니다. 최신 bundle은 base2188cb28e1c8f15d422b67bcc34aeef3bbedbdb3에 의존하는 누적 incremental bundle이다.

핵심 파일: THEORY102.md, REVIEW_THEORY102.md, COMPUTATIONAL_CONTRACT102.md, PAIR_MODEL102.json, NN_ANALYSIS102.json, RAPFIAUDIT102.json, MULTIAUDIT102.json, WEIGHT_UPDATE102.json, COST_LEDGER102.json, REVIEW_CODE102.md, DRIFT102.md, NEXT102.md, USAGE102.md.
