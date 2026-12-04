# Origin152 실행 계획 초안

작성일: 2026-12-04 (Asia/Seoul).
상태: 다음 연구 주기를 위한 계획. 이 문서 작성 중 새로운 실험·학습·대국·원본 코드 변경을 수행하지 않았다. Origin151의 raw receipt와 판정을 보존한다.

## 다음 주기의 결정

기본 학습 대조군 B를 유지한다. LC151은 S5R 손상을 줄인 후보로 남기되, root guard와 signed correction을 분리하기 전 전체 승격하지 않는다. NN7 C3LI의 동일 모델 탐색 이득은 별도 후보로 유지한다. 탐색 이득, teacher-data 이득, 비용 절감, 외부 엔진 전이를 서로 다른 estimand로 고정한다. 우선순위는 아래 네 가지이며 이번 Origin151을 자동 연장하지 않는다. [S1–S5]

| 완료 자료에서 직접 관측한 사실 | 허용되는 결론 | 다음 조치 |
|---|---|---|
| Native LC151/B: 56W 4D 57L, 43 unresolved, 비별칭 160국. 유한 패널 점수 범위 [0.3625, 0.63125]. | B 대비 개선 미확립. 이 범위는 신뢰구간이 아니다. | B / guard-only / LC 대조. |
| LC151/S5R: 93W 4D 42L, 21 unresolved, 범위 [0.59375, 0.725]. S5R/B는 45W 4D 82L, 29 unresolved. | 고정 패널에서 S5R 손상 완화가 관측됐다. B보다 우수하다는 뜻은 아니다. | 손상된 대조군을 이기는 것을 최종 승격 근거로 삼지 않는다. |
| LC151 훈련 CPU 11.3519초, B 2.3874초: 약 4.75배. Correction 채택 1,393회, root backtracking 474회, finite guard 위반 0회. | 구현 계약은 지켜졌지만 채택 횟수로 correction의 인과적 기여를 식별할 수 없다. | Trial 전체 비용을 지불하는 guard-only 대조군. |
| Retained auxiliary 324개: +1 319개, −1 5개. 원래 475개 certificate row의 기존 지원 action 545개는 모두 검증됐고 지원 action 1,424개가 추가됐다. | 선택된 자료가 승리 표적에 강하게 치우쳐 있다. 기존 label이 전부 잘못됐다는 설명은 맞지 않는다. | Loss/uncertain 상태 수집, 같은 상태의 label 차이와 support 확장 분리. |
| NN7 동일 tensor의 C3LI/A1 탐색 60W4L/64: opening component 8개, distinct tensor 4개. Teacher-data 학습 14W18L/32. | 탐색 이득과 학습 이득은 별개다. | CPU-matched 탐색과 common-input teacher 학습을 분리. |
| NN7 row/balanced는 seed별 tensor 동일. 두 teacher의 훈련 orbit 194개는 모두 multiplicity 1. Validation은 서로 다른 trajectory에서 얻은 61/59개 state row와 target. | Balancing 변화는 0이다. Cross-teacher loss가 공통 시험치는 아니다. | 공통 validation target; 실제 질량 차이가 없으면 balancing 재실행하지 않음. |
| Full meta transfer의 큰 Go heldout CPU 중앙비 약 59–148배. Route 23개 전부 baseline. | 현재 계산 구매 단위가 비싸다. Route 대국 46개는 strength component 0인 별칭이다. | 저렴한 관측과 제한된 계산 구매부터 구현. |
| 외부 네 승리 모두 opponent search 0. MoHex 세 cell SIGSEGV. | 초기 조건의 즉시 변환과 실행 실패다. 일반 경쟁력 또는 알고리즘 패배가 아니다. | 중립 opening, 실제 상대 계산, 규칙·CPU 정합성 확보. |

### 보존할 이론적 틀

게임마스터의 메타인지 controller는 MCTS와 별도 상태·목표·비용 장부를 가진다. Controller는 계산 구매, 계속 탐색, 중단, 우회를 결정하고 내부 MCTS의 선택·backup 목적은 명시적으로 분리한다. 정책 엔트로피·gap·탐색 불일치·증명 가능성은 관측 또는 제어 입력이며 “게임마스터다운 signature” 자체를 최적화하지 않는다. [S8]

비평형 틀은 이력·남은 예산을 포함한 유효 상태 z, 제어 u, 전이 K_u(z'|z), 실제 계산비용 C의 확률과정으로 유지한다. 보드만을 Markov 상태로 취급하지 않는다. 이것은 현재의 유효 모형 확장이며, literal thermodynamic claims를 배제했던 원 legacy 문서의 입장을 반대로 서술하지 않는다. 물리적 에너지·열역학적 엔트로피·fluctuation theorem과의 동일성은 주장하지 않는다. [S8]

## 우선순위 1 — Root guard와 signed correction의 인과적 분리

### 관측 → 원인 가설

가설 H1: LC151의 S5R 손상 완화 대부분은 root step의 finite guard에서 왔다. 대립 가설 H2: 같은 guard 아래에서도 same-state signed correction이 공통 holdout와 실제 대국에 추가 이득을 준다. 둘 다 unresolved다. [S1,S4]

### 고정 비교군

세 arm은 같은 retained 151 훈련 자료, root/aux weights, initialization bytes, pointwise 256→32 모델, encoder, legal mask, optimizer seed, 48 update slot을 사용한다. 이 단계에서는 새 aux 자료나 class reweighting을 함께 넣지 않는다.

| Arm | Root update | Auxiliary | 대조의 의미 |
|---|---|---|---|
| B152 | 기존 B의 고정 root step | 없음 | 공통 기준 |
| G152 | LC와 같은 finite root trial grid와 rollback | a=0; aux backward와 correction trial 없음 | G−B: guard 효과 |
| LC152 | G와 같은 root guard | 151 signed correction + projection + norm cap + finite correction guard | LC−G: guard 조건부 correction 효과 |

a=∇[L_exact(s)−L_empirical(s)]의 두 label은 같은 native 상태·입력·mask에 속해야 한다. Projection과 root guard는 기존 방법의 재사용이다. 이 세 arm으로 guard 없는 correction이나 모든 상호작용까지 식별한다고 하지 않는다. 게임 강도는 비추이적일 수 있으므로 LC/B 직접 대국도 둔다.

### 실제 코드 변경 범위

새 Origin152 경로의 train152.py에서 root_guard와 signed_aux를 독립 switch로 노출하고, guard/trial 함수를 공유한다. 모델 형식, native 규칙, MCTS, train151.py와 기존 결과는 변경하지 않는다. 모든 trial은 같은 원 parameter snapshot에서 출발한다. 같은 step의 root-only 비교값 재사용은 input/tensor identity를 기록하고 수치 경로를 보존하는 경우에만 허용한다.

각 slot의 root/correction backward, 모든 trial forward, 채택 scale, fallback, process CPU, wall, serialization을 기록한다. 동일 48 slot 비교와 동일 CPU에서 도달한 checkpoint 비교는 별도다. CPU 때문에 중단된 모델을 “동일 48 update”라고 표시하지 않는다. 공통 CPU checkpoint 임계값은 훈련용 사전 timing에서 고정하며 heldout 결과로 조정하지 않는다.

### 최소 실행 패널

학습 lane은 chess, go9_cn, go19_cn, gomoku7, gomoku15_renju, gravity_connect4, hex5, tictactoe의 8개다. 여섯 family, 큰 Go empty-aux control, 추가 규칙 복잡도로 구조적으로 선택했으며 151 승자 lane만 고르지 않았다. 다른 15개 lane도 typed-state/encoder/terminal 계약 smoke로 유지하되 강도 표본으로 부풀리지 않는다.

- Seed 1525101/1525103/1525107 × 8 lane × 3 arm = 72 fit.
- 우선순위 2의 계약으로 공통 heldout history component 16개/lane을 훈련 전에 고정한다. 이 단계 훈련 자료는 151 자료 그대로다.
- G152와 LC152 모두 auxiliary 부재 시 기존 B fallback 계약을 보존한다. Go19 empty-aux는 이 명시적 identity/fallback control이다. 알려진 같은 tensor 대국을 실행해서 표본을 늘리지 않는다.
- 나머지 7 lane × 새 opening 4개 × 2색 × 3 seed × G/B·LC/G·LC/B = 최대 504국. 양쪽 baseline_PUCT cap16, 동일 evaluator 형식. 사전 readback에서 tensor alias가 나오면 해당 cell을 제외하고 대체 opening은 넣지 않는다.
- Cap은 Chess 320 plies, Go9 200, Gomoku7 49, Gomoku15 225, C4 42, Hex5 25, TTT 9; wall 120초/game. 미종국은 unresolved다. 결과를 보고 cap을 연장하지 않는다.

### 중단·승격 조건

비유한 gradient, finite guard 위반, target/initialization 불일치, 상태 replay 실패는 구현 실패로 중단한다. 정상 실행됐어도 LC/G 차이가 없거나 공통 heldout이 악화되면 signed correction은 승격하지 않는다. G가 같은 개선을 더 싸게 제공하면 G를 다음 제한 평가의 기준으로 삼는다.

확대 평가 후보로 올리려면 LC/G와 LC/B의 component-equal 유한 패널 점수 하한이 모두 0.5를 넘고, 공통 heldout family-macro root loss가 G와 B보다 악화되지 않아야 한다. 추가로 LC 훈련 CPU가 G의 2배 이하라는 사전 공학적 조건을 둔다. 2배는 허용 비용이지 통계적 임계값이 아니다. 미충족은 효과 없음의 증명이 아니라 이번 패널에서 승격 근거가 부족하다는 결정이다. Production default는 자동으로 바꾸지 않는다.

## 우선순위 2 — 불균형 상태의 실제 수집과 공통 입력의 teacher 학습

### 관측 → 원인 가설

H3: +1로 치우친 certificate 선택과 teacher별 다른 self-play 경로가 “좋은 탐색”을 “좋은 supervised 자료”로 옮기는 것을 방해한다. 319/5는 선택된 자료의 분포이며 전체 상태의 승패 사전분포가 아니다. Support 확장과 값 보정 역시 서로 다르다. [S2,S4,S5]

### 실제 코드 변경 범위와 비교군

data152.py에 typed history, physical state, encoder input, valid orbit, opening family, behavior source, sampling propensity를 구별한 공통 pool을 만든다. 같은 입력에 두 teacher label을 나란히 저장한다. Bounded search label은 empirical, 완료된 증명은 certified, 미완성 증명은 unknown이다. Nonterminal root의 rollout 결과를 exact value로 바꾸지 않는다.

Native 신규 수집은 위 8 lane에 train 후보 32개+공통 heldout 16개/lane, 총 384개 distinct history component를 상한으로 둔다. 최대 128개 후보 history/lane까지만 생성·검사한 뒤 종료한다. 실제 negative/uncertain 확보 여부를 기록하며 없는 class를 복제로 만들지 않는다. Train에는 층화 수집을 허용하지만 heldout은 사전 behavior mixture에서 뽑고 outcome으로 재선택하지 않는다. 양 teacher 요청은 상태당 각 1회여서 root-label query 상한 768이다. Proof work cap에서 끝나면 unknown으로 남긴다. 이 새 native train pool은 우선순위 1의 causal ablation에 섞지 않는다.

NN7은 공통 64 train+16 validation+16 locked test component를 먼저 고정하고, 같은 상태를 A1과 C3LI가 모두 label한다. 합계 192 teacher root-query이며 동일 frozen teacher tensor와 cap64를 사용한다. 실제 CPU·NN 비용을 별도로 낸다. Nominal cap 일치는 realized CPU 일치가 아니다.

공통 평가 target은 두 teacher target의 고정 1/2 mixture로 하며, 각 teacher reference에 대한 loss 행렬도 함께 낸다. 검증된 exact subset은 따로 표시한다. Mixture는 비교용 reference이고 참값 oracle이 아니므로 supervised loss만으로 strength를 주장하지 않는다.

학습은 teacher A1/C3LI × seed 1526101/1526103/1526107 = 6 fit, 같은 initialization·minibatch index·48 update·BN 규약이다. 새 post opening 16개 × 2색 × 3 seed = 96국에서 양쪽 같은 A1 search로 teacher-data 효과를 비교한다. Orbit multiplicity와 실제 weight가 동일하면 balanced arm은 null control로 판정하고 추가 fit/대국을 만들지 않는다.

### 중단·승격 조건

Common holdout가 train과 겹치거나 target provenance가 불명확하면 비교를 시작하지 않는다. Split을 사후 완화해 validation을 채우지 않는다. Negative/uncertain 상태가 부족하면 수집 부족을 그대로 남긴다. Class weight 변경은 목적함수 변경이고, 원 분포의 위험을 추정하려면 알려진 sampling probability를 반영해야 한다.

Teacher-data 후보는 공통 reference 개선과 고정 A1 search 대국의 component score 개선을 모두 충족할 때만 확대한다. 151에서 14W18L이었다는 이유로 C3LI를 제외하거나 test에서 잘 된 teacher별 상태만 합치지 않는다. 작은 패널의 유의성·검정력을 보장하지 않는다.

### N151-19의 활성화 조건

Cost-aware variance allocation은 이번 최소 패널에서 reserve다. 서로 다른 seed의 반복 가능한 stochastic teacher, 독립 component당 최소 3회 pilot, 비용 c_i, 추정 통계량의 분산 σ_i², 공통 estimand의 계수 α_i를 확보한 다음 고정 allocation plan에서만 허용한다. 독립 추정·연속 완화 아래
n_i ∝ α_i σ_i / √c_i
이며 실제 구현에는 정수 최소 배정, setup 비용, trajectory 내 공분산을 추가한다. Deterministic 동일 재실행에 정보 이득을 주거나 미관측 분산을 0으로 두어 예산을 없애지 않는다. 이번 최소 패널은 균등 component 배정으로 닫는다. [S9]

## 우선순위 3 — 저렴한 독립 GM controller와 제한된 계산 구매

### 관측 → 원인 가설과 고정 비교군

H4: 모든 root에서 full certificate transfer를 호출한 비용이 이득을 압도했다. 계산 구매의 단위·시점·재사용을 바꿀 필요가 있으며, 이 결과가 모든 메타인지 제어의 불가능성을 뜻하지는 않는다. [S6]

GM152는 별도 모듈이다. 이미 지불한 root 평가의 policy gap/entropy, legal count, 소비 CPU, 기존 certificate, 남은 예산만 관측하고 feature 구성 비용도 지불한다. Action은 baseline continue, bounded certificate purchase, 유효 proof가 있을 때 stop, bypass다. Information-gain proxy는 구매에 관한 가설이며 승리의 대체 목표가 아니다.

Arm은 B(기존 cap16), GM152(같은 MCTS+제한 구매), full_meta23_transfer(비용 원인 확인용 진단)다. GM152와 역사적 NN7 C3LI의 byte/algorithm identity를 주장하지 않는다.

### 실제 코드 변경 범위

새 gm152.py/cost152.py를 만들고 native API에는 certificate work limit, 소비 work count, 중단 이유, unknown 상태를 내보내는 최소 필드를 추가한다. MCTS의 기본 selection/backup 목표는 유지한다. 기존 baseline root forced-win 검사 결과를 재사용해 같은 검사를 중복 호출하는 구조를 피한다.

Root당 proof purchase는 최대 8 state expansion이다. 제한 안에서 완성된 witness만 exact로 반환한다. 전체 reply 확인이 필요한 Block/Lost/Win3을 부분 검사로 선언하지 않는다. 예산 종료는 unknown→baseline이다. Cache key는 완전한 typed history·rules·certificate definition digest이고, model-dependent route에는 model SHA도 포함한다.

Setup, encoding, NN, proof, controller, transport, model loading을 하나의 장부에서 계측한다. Native whole-process CPU+wrapper CPU, wall을 별도로 기록하고 handler/model CPU 같은 부분합을 다시 더하지 않는다.

### 최소 패널과 중단·승격 조건

전 23 lane에서 calibration root 4개와 prospective heldout root 4개를 고정한다. B/GM152 × 2회 timing repetition은 736개 query다. Full transfer는 lane당 사전 지정 heldout root 1개에 1회만 요청해 23개 진단을 더한다: 총 759개. Repetition은 독립 root가 아니다. Route·비용 threshold를 calibration 자료에서 동결한 뒤 heldout을 연다.

Heldout whole-pipeline CPU 증가나 불완전 proof가 있으면 해당 route를 승격하지 않는다. 결과를 보고 threshold를 완화하지 않는다. 전 lane이 baseline이면 실제 structural null로 보고하고 별칭 대국을 추가하지 않는다.

사전 고정 route가 비별칭인 lane에만 새 opening 4개 × 2색을 실행한다. 전 23 lane이 대상이면 상한 184국이다. Exclusion은 고정 규칙과 model identity를 남긴다. Calibration CPU 최소 10% 절감과 heldout CPU 비증가를 비용상의 확대 조건으로 두되 이는 heuristic이다. 선택이 달라진 경우 강도 대국의 unresolved까지 포함한 component 점수도 필요하다. NN-call 감소만으로 속도·강도 승격을 하지 않는다.

### N151-18의 활성화 조건

Family KL-ball DRO는 이미 구현된 equal-family evidence weighting과 다르며 reserve로 유지한다. 공통 차원·의미의 제어 손실, 최소 16개 독립 train component/family, 실제 공유 controller parameter가 있을 때만
min_θ max_{w∈Δ, KL(w||w0)≤ρ} Σ_g w_g L_g(θ)
를 별도 고정 plan으로 구현한다. w0는 family 균등이고 ρ·weight cap은 training-only에서 정한다. 서로 다른 게임 model parameter를 강제로 공유하거나 작은 family에 불안정한 adversarial weight를 주지 않는다. 조건이 없으면 family별 정책과 비용 장부를 유지한다. [S2,S3,S9]

## 우선순위 4 — 규칙·엔진·실제 CPU를 맞춘 전이

### 관측 → 원인 가설

외부 네 승리는 opening conversion을 보여주며 상대 엔진보다 강함을 보여주지 않는다. Go는 동일한 final board replay에서도 native/GNU winner disagreement가 남았으므로 scoring semantics를 별도 변수로 둔다. MoHex SIGSEGV는 실행환경/엔진 오류다. NN7 60W4L도 같은 nominal cap의 결과이고 real CPU 동일 조건은 아니다. [S1,S5,S7]

학습된 LC152의 전이와 frozen NN7 C3LI의 search 전이는 별도 panel로 유지한다.

### 실제 코드 변경 범위

external152 adapter에 rules, komi, initial state, Chess960 index, engine binary/model SHA, typed action mapping, adjudicator authority를 필수화한다. Go raw score 양쪽을 보존하고 한 규칙의 label을 다른 규칙의 certificate로 쓰지 않는다. Rule equivalence를 확립하지 못한 cell은 mixed-rule strength 집계에서 제외하며 별도 condition으로 남긴다.

MoHex는 기존 실패 receipt의 최소 한 조건으로 재현하고 exit code·stderr·입력·thread/limit 설정을 보존한다. 원인을 분리하지 못하면 blocked로 두고 성공할 때까지 같은 cell을 반복하지 않는다.

새 opening은 양쪽 legal move가 존재하고 첫 수 즉시 종국이 아닌 상태를 사전 규칙 검사로 고른다. 그래도 실제 opponent search가 0이면 conditional conversion으로 따로 분류한다. Preflight 제외와 사전 정렬 순서를 남기고 대국 결과를 본 후 opening을 바꾸지 않는다.

Calibration-only root에서 B cap16 whole-pipeline CPU 중앙값을 구한 후 lane별 τ=clamp(4×median, 20 ms, 100 ms)를 고정한다. 두 native arm과 상대에 같은 process-CPU ceiling을 적용하고 실제 소비·초과를 기록한다. Hard CPU ceiling이 없는 외부 프로토콜은 process watchdog을 쓰되 초과는 censored이며 시간 동등 대국으로 주장하지 않는다. Model loading/setup/wrapper까지 계측할 수 없는 cell은 CPU-matched 표에서 분리한다. 이 시간식은 다음 계획의 공학적 예산이며 기존 측정 결과가 아니다.

### 최소 패널과 중단·승격 조건

- 현재 external manifest의 17설정을 시작 roster로 고정한다. Stockfish/GNU Go/Rapfi/MoHex/Pons/OpenSpiel의 실제 규칙·설정·가용성을 확인하고 사용할 수 없는 cell은 blocked로 보존한다.
- 설정당 새 opening 4개 × 2색 × B/후보 2 arm = 최대 272국. 후보 하나는 우선순위 1 또는 3의 선행 gate를 통과한 뒤 external plan에서 고정한다. 통과한 후보가 없으면 자동 실행하지 않는다.
- NN7 탐색은 151의 distinct tensor 4개 × 새 opening 16개 × 2색에서 C3LI/A1을 비교한다: 128국. CPU ceiling은 calibration-only 원칙으로 고정한다. Teacher-data 96국과 섞지 않는다.
- Crash, adjudication disagreement, budget overrun, 미종국은 패배나 무승부로 채우지 않는다. Engine/rule/family별 표와 실제 상대 search 회수를 낸다.

확대 판단은 상대가 실제 계산한 비별칭 경기와 동일 CPU 조건에 한정한다. 하나의 엔진·opening 성과를 전 23게임으로 전이하지 않는다. 작은 고정 패널의 유의성·검정력·보편적 우수성을 보장하지 않으며 애매하면 해당 결론으로 주기를 종료한다.

## 실행 순서, 가중치와 종료 계약

Origin152 시작 시 우선순위 2의 common holdout/identity 계약부터 동결하고, 우선순위 1의 원인 분리와 우선순위 3의 비용 controller 작업은 분리한다. Native causal ablation, NN7 teacher-data, search controller, external transfer는 각기 독립 manifest를 가진다. 우선순위 4는 앞의 고정 gate가 통과한 경우에만 실행한다. 이 문서는 그 작업을 현재 Origin151에서 시작하는 지시가 아니다.

단계마다 plan/source/model/data SHA, raw receipt, 판정 파일을 저장한 뒤 checkpoint를 게시한다. 새 backup의 해시·참조 무결성을 확인한 후 같은 회차에서 새 누적 bundle이 완전히 포함하는 이전 bundle 또는 byte-identical 중복만 정리한다. 실패나 이전 상태를 유일하게 담은 파일, raw transcript는 삭제하지 않는다. 게시·backup·정리 receipt도 단계 기록에 포함한다.

MathHarness의 성능 관측, 구현 검증, 이론적 priority는 계속 별도 ledger다. WEIGHT_UPDATE151의 N151-14 priority_score 약 6.76×10^-5는 bounded allocation heuristic이지 개선 확률이 아니다. N151-15/16은 새 strength component가 0이라 empirical 성능 점수도 0이다. 같은 component·tensor alias·색 교대·timing repetition을 중복 가중하지 않으며 family 평균 전에 lane/rule 상관을 보존한다. 애매한 결과를 이유로 가중치·censor 규칙·source identity를 사후 수정하지 않는다. [S3]

종료 산출물은 원인별 효과표, 공통 heldout loss, 실제 train/inference CPU, strength-eligible component 수, unresolved의 유한 점수 범위, 승격/유지/보류 결정이다. 자동 추가 루프, 유리한 결과를 위한 재실행, 고정 scope 밖 확장은 포함하지 않는다.

## 출처와 증거 상태

아래 source는 완료된 Origin151 자료다. 관측은 measured/implementation-verified, 원인 설명은 가설, 다음 임계값과 실행 수는 proposed plan이다. 유한 패널 censor 범위는 identification bounds이고 confidence interval이 아니다. 이 문서는 새로운 문헌 주장이나 추가 실험 결과를 포함하지 않는다.

- [S1] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/SCORECARD151.json
  SHA256: 34cd345aaad64e287da6da50fabd4efdaacdff2d8cdc158283c6dbea7d1288e1

- [S2] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/C08.md
  SHA256: 94ceca67b68a29ae7274b74530872509a7fe4eaaf66dad1d60d6c2140daf445c

- [S3] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/WEIGHT_UPDATE151.json
  SHA256: 5a8c4fceafdb7ee4291eb79e5f8727546417d3d127ec199511d0fc52aa548754

- [S4] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_run_20261204/native/ANALYSIS151.json
  SHA256: d9c1b96aef16483a1f0ecaab7c83d7fb69465ee39fad047c32be83ed46676d24

- [S4a] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_run_20261204/native/TRAIN151.json
  SHA256: 3a520d0761e827174ff31d48fd3d756daafe003ff654a93c1038f83ca55b9266

- [S5] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_run_20261204/nn7/ANALYSIS151.json
  SHA256: f59484269404ef47b26f17b7d315ce27b2b01f264c539f0df88d42de24288cea

- [S6] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/COST151_AUDIT.json
  SHA256: e0d5912395be08deda4ae27486fd5a7f5ce5a510cc0053096ccd629a4584ae09

- [S7] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/GO_ADJUDICATION151.json
  SHA256: 07bcc850eb59739ffe9c84a7936c76174713321d8a626ad553001c1682a94471

- [S8] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/DRIFT151.json
  SHA256: 8bf2e618fed1b8dcac605611549830bd91199882ec13cff40ba7ed73ae338ed4

- [S9] /home/cosmosapjw/quantum/research/quartz_origin151_state_learning_20261204/docs/research/quartz_origin151_state_learning_20261204/CANDIDATES151.json
  SHA256: 8f4d13027705fc91f0a40503a73888804ccc0d6616f4f9bf16dd8393abbb038e
