# Quartz Origin100 — 발산 탐색, 이론 정초, 구현 및 다중 게임 결과

2026-12-01 Asia/Seoul. 원래 연구를 이어서 이론 R01–R10과 코딩 C01–C10을 한 주기로 수행했다. 이 보고서의 실제 단계·근거·MathHarness snapshot은 STAGES100.jsonl, 각 단계의 출판 기록은 PUBLICATION_PREVIOUS100.jsonl 및 실행 디렉터리의 PUBLICATION100.jsonl에 대응한다. 최종 C10 commit/tree/bundle identity는 자기참조를 피하기 위해 실행/백업 디렉터리의 마지막 출판 영수증으로 확정한다.

저장소 전체 Python CI는 Ruff 형식 gate에서 중단되어 merge/release 판정은 blocked다. Rust 전체 CI와 real-loop smoke는 통과했다. 원인과 별도 Python 동작 진단은 CI_STATUS100을 따른다. 연구 단계의 실행·증거 게시와 제품 배포 적합성을 구분한다.

핵심 성과는 할인된 resident readout을 작동하는 native API로 구현하고, 기존 실패 계보에서 실제 NN readout 변형을 만들고, GNU Go의 누적 상태 오류를 고친 뒤 오목 외 게임까지 실행한 것이다. 새 NN 후보의 추가 승리와 고정 할인계수의 효과는 작거나 부정적이었으며, 일반적인 기력 향상이나 원래 P2 비열등성 달성으로 승격하지 않는다.

## 1. 첨부·원격 원자료를 실제로 사용한 범위

첨부 portable ZIP은 SHA256 831bcca86523edad52558815200f51c9293eebfdc8201e0c043341389a02abf1, 원격 RAW ZIP은6e3bbd0b676bb66d7a69c7c8206f006bcef5799e511f8ba6098d23beb40fa571이다. Portable642payload 및 RAW378payload의 manifest identity를 확인했다. 원본 ZIP과 기존 MQFT 연구 DAG는 보존했다.

Q02/Q03 continuation·root receipts를 기존 NN label bank와 의미적으로 중복 제거해227개 고유 label을 구성했다. 기존 개발·역사 자료를 합쳐4078개 고유 context/213개 canonical family에서 Bayesian working regression과 실제 NN first-return 예측기를 적합했다. 신규12opening family는 이 학습 family와 겹치지 않는다. 기존 공개 자료를 다시 읽었다는 이유로 새 독립 실험 credit을 주지 않았다.

R124의2544 raw observation은 one-step 관측 예측과 자유 재귀 예측을 구분하는 근거로 사용했다. 관측 뒤 예측을 재설정하는 설계를 채택했고, MQFT 계수를 게임 value로 그대로 전이하지 않았다. Q03 AUDIT_TARGETED fixed-four 정책은 누락4건을 낙관적으로 채워도 상계−43/50인 기존 기각을 유지한다. 이것은 특정 정책에 관한 판단이며 전체 metacontrol에 대한 no-go가 아니다.

## 2. 이론에서 코드로 연결한 명제

### 2.1 고정 할인계수에 대한 readout 불변 인증 — derived / numerically checked / implementation-verified

이전 edge 통계가(n_a,w_a), 추가 k개 bounded return의 합이 s_a∈[−k,k]일 때

q_delta(a)=(delta w_a+s_a)/(delta n_a+k), 0≤delta≤1.

따라서 raw attainable interval은

L_a=(delta w_a−k)/(delta n_a+k), U_a=(delta w_a+k)/(delta n_a+k).

readout 자체에 적용하는 actionwise proof clamp를 이 양 끝에도 적용한다. incumbent b와 rival r에 대해 L_b≥U_r이면 추가 계산 후 strict comparison으로 r을 선택할 수 없다. 구현은 k=2이고 수치 여유1e−10을 둔다. 새 resident100은 같은 tree에서 incumbent2회→rival2회 forced visit을 수행하고 typed(n,w), root visits, evaluator counter를 검증한다. 인증되면 추가 작업을 건너뛴다. 이 명제는 해당 readout의 불변성에 관한 것이며 minimax 정확성이나 일반적인 최적 수 보장이 아니다. 이후 tree를 재사용하는 시스템에는 별도 경로 보존 조건이 필요하다.

원시 guard 조건의 분자는 delta²(w_b n_r−w_r n_b)+delta k(w_b−w_r−n_b−n_r)−2k²이다. 그 다항식 및 actionwise clamp, n=0,delta=0/1 끝점을 검산했다. 두 끝점은 기존 incremental/pooled 산술 순서까지 보존한다.

### 2.2 bias와 correlation을 허용하는 기억 가중치 — derived, 조건부 추정은 empirical

old/fresh predictor 오차의 2차 moment를 A=E[e_old²],B=E[e_fresh²],C=E[e_old e_fresh]라 두면 혼합 오차는 alpha²A+(1−alpha)²B+2alpha(1−alpha)C다. D=A+B−2C>0에서 unconstrained optimum은 (B−C)/D이며 허용 alpha 구간으로 투영한다. D=0이면 목적함수는 평평하다. 공통 delta readout의 alpha=delta n/(delta n+k)와 두 action에 독립적인 alpha는 다른 모델이다.

이를 실제121resident context/20family와 비교했다. 기존 fitted cell purchase gate는 out-of-family 결과가 나빠 채택하지 않았고, delta0.5는 발산적 고정 대조군으로만 실행했다. 이번 결과가 이후 상태별 retention 모델의 calibration 자료가 된다. MCTS visit을 IID 표본으로 취급하지 않았다.

### 2.3 Gibbs controller와 정보 비용 — literature-supported / derived

유한 계산 선택 집합에서 F(p)=E_p[Uhat]−tau KL(p||pi)를 최대화하면 p*(c)∝pi(c)exp(Uhat(c)/tau)이며, tau log Z−F(p)=tau KL(p||p*)다. Utility 근사 오차가 모든 c에서 epsilon 이하이면 best true utility와 E_p*[U]의 차이에2epsilon+tau log(1/pi(c_best)) 상계를 얻는다. 양의 prior support 및tau>0 조건이 필요하다. 여기서 tau는 utility와 같은 단위이고 실제 열역학 온도가 아니다.

이 형식을 MathHarness 제안 우선순위 갱신에 사용했다. Gibbs weight는 최적 알고리즘일 확률이나 Bayes factor가 아니다. 승패 불확실성은 별도의 family Bayesian bootstrap으로 나타냈다.

### 2.4 인지과학 관측 표현과 interaction estimand — derived correction / tested

일관된 belief update 아래 VOI 비음성과 bounded utility의 정보 상계를 유도했다. Gaussian posterior-mean-gap VOI 식은 moment approximation으로만 유지했다. 유한 payoff gap을 비퇴화 Gaussian으로 정확히 표현한다는 가정은 채택하지 않는다.

R06 독립 심사에서 extra-variable predictive log-score 개선을 interaction 자체로 해석한 부분을 교정했다. 동일 변수의 additive/joint 예측기를 비교하면 E log(q_joint/q_add)=E KL(p||q_add)−E KL(p||q_joint)이며 conditional mutual information 항을 별도로 붙일 수 없다. 따라서 실제 PAID_PRIOR→PC_ADD→PC_JOINT 세 arm을 고정해 비교했다. 이는 예측 처리/정보 통합의 조작적 실험이며 IIT Phi나 의식 이론의 직접 검증이 아니다.

수학 검산에는7203개 유리수 snapshot,3000개 action-clamp snapshot,500개 error-moment panel,5000개 Gibbs panel,2000개 유한 정보 모델 등이 포함된다. 수식 잔차와 각 검사의 범위는 THEORY_CHECKS100.json 및 별도 독립 검산에 있다. 유한 검산을 보편적 증명 대신 사용하지 않았다.

## 3. 실제 구현과 failure mutation

native 변경은 src/mcts/four_axis.rs,src/mcts_server/rapfi_k36.rs,src/bin/quartz_multigame_decomp.rs 세 파일이다. resident100의 delta/guard/audit/mask/cell_deltas를 opt-in API로 추가했다. Compact 경로에서 전체 JSON snapshot과 전 edge 탐색을 제거하고, audit=true에서는 상세 불변량 검사를 유지한다. 기존 기본값은 유지했다.

NN은 실패 후보 MUT0의 DIAG_LCB를 유지하고, 누적 MathHarness 가중치와 과거153개 공통 family의 계보 선택으로 다른 특징 구성을 만들었다. 단순한 후보 이름 변경으로 처리하지 않았다. PAID_PRIOR는 이미 비용을 지불한 전체 safe root prior, PC_ADD는 실제 NN mark로 학습한 first-return·오차 표현, PC_JOINT는 같은 변수의 상호작용을 사용한다. n=0은 empirical return 결측으로 명시하고 policy prior와 혼동하지 않는다. 모두 기존 GEOM의 continue/stop을 보존한다.

GNU Go는 per-leaf clear_board를 boardsize N으로 교체해 내부 move-reason 누적 상태까지 초기화했다. 기존 seed 명령 순서는 보존했다. 과거5475회째 발생한 next_lunch assertion을 진단하고, 기존4대국120수의 결과·호출을 보존하면서5952회 재현 sequence를 완료했다. 신규Go9에서는28184회 평가를 오류 없이 완료했다.

## 4. 신규 대국과 해석

총770개 고정 대국을 실행했다.759개는 실제 terminal,11개는 chess horizon censor다. 총9734수와326446회 physical evaluator calls를 원자료에서 재구성했다. 각 대국의 두 측은 동일한 NN checkpoint 또는 외부 evaluator를 사용한다. 외부 엔진을 leaf evaluator로 둔 MCTS 비교이며, Stockfish/MoHex의 임의 full-strength native search를 이겼다는 주장은 아니다.

NN396대국은12opening×3frozen checkpoint, Rapfi132대국은12opening이다. 통계 단위는 각각12family이며 체크포인트/양색을 family 안에서 평균한다. Other-game242대국은 chess,Go5/9,Hex5/7의 rollout/MoHex7lane에 배분했다. 상세 W/D/L·calls·CPU·모든 arm 결과는 RESULTS100 및 MAIN_ANALYSIS100/MULTIAUDIT100에 있다.

|NN arm|승–패|승률|자기 평가호출/대국|CPU ms/대국|
|---|---:|---:|---:|---:|
|COMPACT_GEOM|58–14|80.56%|1.2222|5.6922|
|SAFE_PRIOR0|49–23|68.06%|1.6250|8.2392|
|PAID_PRIOR|59–13|81.94%|1.1944|8.2772|
|PC_ADD|59–13|81.94%|1.1528|8.5585|
|PC_JOINT|59–13|81.94%|1.1667|10.1212|

추가1승은 세 후보 모두 같은 단일 opening family/checkpoint211에서 발생했다. 따라서 독립된 세 성공으로 세지 않는다. 동일 history 추가 NN 호출은0이지만 Python controller CPU는 증가했다. PC_JOINT−PC_ADD의 평균 signed net 차이는−0.000138889, empirical-support95% 구간은[−0.000868564,+0.000349843]이다. Interaction의 추가 이득은 이번 결과에서 확인되지 않았다.

Rapfi에서 Q64와D100/기존GUARD99는 모두11승13패,delta0.5는10승14패,BROAD4는12승12패였다. D100/기존guard의24개 대국459root는 경로·calls가 정확히 동일했다. delta0.5의guard 대비 net 차이는−0.254167로 나빴다. D100의Q64 대비 평균 호출 절감37.625/대국은 관측됐으나 family 불확실성 구간은0을 포함한다.

Go9에서는22게임 모두 종국까지 진행했다. BROAD4의cost-adjusted 성과가−1.9925인 반면 일부Hex에서는 양수여서 game별 분리가 필요하다. 다른 게임의2/4family는 pilot이다. Chess11censor는 unknown payoff 구간으로 남겼고 baseline selfmirror의 zero-sum 상쇄만 정확히 사용했다. Go5의3무승부는 고정OpenSpiel2.0.2의 superko terminal-draw 규칙에 따른 결과로, 다른 superko 규칙으로의 전이는 별도다.

이번 NN 비교에서 family score 차이는 한 family에서1/6이고 나머지11개는0이다. Empirical-support Bayesian bootstrap에서는 DeltaScore=W/6,W~Beta(1,11)이므로 양의 확률이1인 것은 관측 support와 가중치 정의의 결과다. 미관측 family에서 손실이 있을 가능성을 제거하는 증거가 아니다.

주분석은5000회, 사전 별도 동결된 multigame 분석은8192회 Dirichlet family bootstrap이다. 초기 공통 문서의5000 표현은 ANALYSIS_PROTOCOL100에서 바로잡았다. 관측 support 밖의 모집단 위험이나 다중비교 보정,원래P2의 비열등성을 이 구간이 보장하지 않는다.

## 5. 실제 성능 측정과 가중치

19개 고정 상태에서 같은 바이너리의 기존/full과새/compact 경로를114회 직렬 무작위 순서로 비교했다.57쌍 모두 선택·root·physical calls가 동일했다. 총CPU13.422955→13.225394초, native CPU0.590714→0.530905초, response bytes3625263→3284615였다. 이 mixed-lane totals는 기술통계다.11active Rapfi 상태의 native CPU paired median은−0.462245ms였지만 totalCPU interval은0을 포함한다. 일반적인 end-to-end 속도 향상으로 확대하지 않는다.

MathHarness는 매 단계 snapshot을 기록하고, 신규 empirical lock은 한 번만 반영했다. PAID_ALL/PREDCODING을 추가한12operator bank는 합16384이며 이전 모든 operator를 보존했다. 현재bank는 ALL1087,CORE1017,DIAG_LCB809,ENTROPIC1696,FISH2044,HURDLE1386,INTERACTION2160,MEAN1617,NET_LCB1005,PAID_ALL1204,PREDCODING1020,SHORT1339다. 새 token 추가로 기존 정규화 multiplicity가 줄어든 부분을 음의 실험 증거로 오해하면 안 된다. Native timing은 cost ledger만 갱신하고 승패 evidence를 다시 적립하지 않았다.

## 6. 검증, 독립 심사, drift

실제 Rust build exit0,focused170검사와 기존 회귀1236pass/105ignored를 기록했다. 두 바이너리의 공유 test가 포함되므로1236개 고유 정리라는 뜻이 아니다. NN180root query, multigame91preflight native query, 전체 대국의 합법성·종료·호출·model/binary identity를 검증했다. Compiler warnings와 첫 실패 로그도 보존했다.

GitHub C08 CI는 Rust 전체 및 real-loop smoke 성공, Python Ruff gate 실패로 pytest가 생략됐다. 형식 대상1624개는 기존1600개와 신규Origin10024개다. 두 기존 Ruff parse 오류는 BASE와 byte-identical하며 CPython AST에서는 유효하다. 별도 직접 Python suite는1147pass/6환경fail/20skip 및15subtests, 같은6개는 BASE에서도 재현됐고 환경교정 targeted rerun은6pass였다. 이 실행들을 단일 전체pytest/CI PASS로 합산하지 않는다. 원문·명령·환경·분류는 CI_STATUS100에 있다.

독립 C09 심사의 구체적 결과는 REVIEW_CODE100 및 REVIEW_RESPONSE100을 따른다. Family JSON list를 가중치 dict key로 사용한 오류는 실제 첫 실행에서 실패해 상태를 쓰기 전에 중단됐고, canonical JSON key로 수정 후 적용했다. Scalar verifier가cell_deltas를 거부하는 호환성 문제는 원래 frozen verifier를 보존한 새verify_api100 sidecar로 보완했다.8개 실제root/394calls,저장scalar63개,변조31종으로 확인했으며 대국 evidence에는 더하지 않았다.

원 Git history의15f3a198,3bcaa435,7241ad0c 문서를 직접 읽고 hash/text를 보존했다. 별도 metacontroller,동일 evaluator,계산비용 대비 의사결정 품질,통계물리/정보이론 구도는 유지한다. 반면 초기zero-tunable 및 인간 game-master 인지 타당성은 달성되지 않았다고 명시했다. 원래P2/A1과기존기각정책을 pilot결과로 덮어쓰지 않았다.

## 7. 출판·복구와 다음 단계

각 R/C stage는 Git commit/push,remote head 확인,cumulative incremental bundle 검증,data hash-copy를 수행한다. 새 bundle과remote ref가 확인된 뒤 hash와 ancestor가 맞는 이전 같은-cycle bundle만 정리한다. 오래된 고유 연구 archive나 입력 ZIP은 삭제하지 않는다. 백업bundle은 BASE119a0347bcfb96dbf6f814d38ab9e4fa91cfe790를 전제로 하는 증분이며 원base/history가 있는 repo에서 복구한다. Dropbox 경로의 실제 파일 byte/hash를 검증한 것이고 별도의 cloud sync 완료를 추정하지 않는다.

다음 우선순위는 frozen PAID_PRIOR/PC_ADD inference의 native 이식이다. 현재 행동·모델을 보존하면서 측정된 controller overhead를 줄이는 가장 직접적인 구현 과제다. 그 뒤 새로운 family에서 추가 NN 이득을 분리하고, discount가 readout과guard구매에 주는 효과를 나눠 상태별 retention을 학습한다. Multi-game lane은 유지하고 새표본을 늘린다. 구체적인 입력·출력·acceptance·실패 보존 조건은 NEXT100.md에 있다. 이 주기는 C10에서 닫으며 Origin101은 여기서 자동 시작하지 않는다.

문헌 맥락: Hay et al.,Selecting Computations(2012), https://proceedings.mlr.press/r10/hay12a.html ; Sezener &Dayan,Static and Dynamic Values of Computation in MCTS(2020), https://arxiv.org/abs/2002.04335 ; Ortega et al.,Information-Theoretic Bounded Rationality(2015), https://arxiv.org/abs/1512.06789 ; Dam et al.,MCTS with Uncertainty Propagation via Optimal Transport(2025), https://proceedings.mlr.press/v267/dam25c.html . 각 논문의 정리를 현재 deterministic adversarial setting에 가정 확인 없이 이식하지 않았다. 문헌검색·원문·Wolfram 계산 영수증은 LITERATURE_RECEIPT100에 보존했다.
