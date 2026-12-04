# Quartz Origin154 — CPU 예산·정확 기억·학습 메타제어 연구 결과

날짜: 2026-12-05 KST. 기준 커밋: `e32108111b7ae665b57efe041fb937d45e7a0d47`.
연구 branch: `research/quartz-origin154-cpu-memory-20261205`.

## 결론

이번 회차는 R01–R10의 이론 연구를 먼저 수행하고, 동결한 계약에 따라 C01–C10의 구현·실험·검토·게시를 진행했다. 항상 기억을 쓰는 M은 동일 논리 탐색량에서 동결 패널의 cell 단위 측정 CPU를 소폭 줄였다. 이전 회차 데이터로 학습한 G gate는 그 M보다 더 효율적이라는 근거를 주지 못했다. 행동가치 격차 손실 D는 검증용 대리 regret를 줄였으나 기본 CE+MSE를 악화시켰다. 모든 native 기력 비교의 미완결 보정 구간이0을 포함했고, 외부 엔진 패널도 gate 우위를 지지하지 않았다.

이 결과는 구현과 연구 절차의 완료이며 보편적 성능 향상 선언이 아니다. 원래 THESIS의 신경망 평가30% 감소와 사전 등록된 비열등 기력 목표(P2)의 달성은 이번 회차에서 입증하지 못했다. 인간 전문가의 탐색 서명에 관한 P3는 직접 검증하지 않았다.

## 10단계 이론 → 10단계 코딩 기록

두 열은 순서를 나란히 요약한 것이며, 실제로는 R10 동결을 마친 뒤 C01을 시작했다. 각 단계의 원문·candidate·evidence hash·백업/게시 기록은 R01–R10.md, C01–C10.md, STAGES154.jsonl, DRIFT154.jsonl과 publication ledger에 연결된다.

| 번호 | 이론 단계의 구체적 산출 | 코딩 단계의 구체적 산출과 신규 적용 |
|---|---|---|
|01|원 동기·failure gate·CPU resource-price 경계|기준선·유료 강제-bypass Z|
|02|실패 계보·victim 기회비용을 뺀 admission|수식/데이터/코드 대응·window 평균의 목적 보존|
|03|초기화·quantum·tail을 포함한 CPU 경계|prospective numerical design·interval action target|
|04|typed action-gap hinge와 regret bound|실행 DAG·startup/대기/보유 비용을 포함한 batching|
|05|source/target resource shift와 유료 gate|native/driver 구현·controller/evaluator identity 분리|
|06|독립 이론 검토·초기 사건을 포함한 risk spending|실제 release 검증·roundoff sign enclosure 후보|
|07|유한 검산·bounded renewal 작업량 모델|실제 학습/대국·tied hinge의 directional first-event 연산자|
|08|clock-stopped common-prefix 비교|두 timing windows·once-only 가중치·전체 pipeline hull|
|09|계산 계약·smooth hinge 근사 오차|독립 raw review·gradient 재구성·typed residual 좌표|
|10|이론 동결·episode reachability와 consolidation|복원/게시·유료 causal-feature 정보가치·다음 결정|

새 후보는 검사한 기존 corpus에 없던 구체적 적용이라는 제한된 지위다. 기존 protected-gradient projection, conditional-variance decomposition, 유료 gate 자체는 재사용으로 명시했다. reserve의 유한 검산을 실제154 성능 credit으로 바꾸지 않았다.

## 무엇을 실제 구현했는가

- native opt-in arm `cpu_fresh154`, `cpu_memory154`, `cpu_gate154`와 `CLOCK_PROCESS_CPUTIME_ID`에 의한 경계 시점 CPU 중단을 구현했다. 모델 읽기부터 clock을 시작하고 초기화, 마지막 계산 quantum, 중단 후 정리 비용을 별도 기록한다.
- 이전153의 정확 demand-memory를 연결했다. history/config/model/legal-support가 맞는 이미 관측된 evaluator payload를 되살리되 현재 탐색의 N/W/M2는 새로 시작한다. gate가 꺼진 질의는 resident 상태를 바꾸지 않으므로 이후 켜진 질의가 기존 payload를 다시 읽을 수 있다.
- prior153의 실제 full-CPU paired observations로81-parameter tanh gate를512회 Adam 업데이트했다. 입력은6개 family indicator와 action dimension·nominal cap이며, gate를 거부한 질의에서도 추론 비용을 낸다. 강제 bypass Z는 그 비용을 측정하는 대조군이다.
- native root의 typed action별 W/N을 같은 root-player 관점으로 내보내고, 미방문 action은 native에서 null로 둔다. Python reference 구성에서만 root value로 대입하며 방문 coverage를 함께 기록한다.
- 실제184개 SmallNet 학습에 F/M/G teacher와 D의 별도 action-gap hinge를 연결했다. policy와 value를 모두 학습했고, 실제 native 대국으로 가중치 효과와 검색 효과를 분리했다.

기존 game rules·interior PUCT·production default는 유지했다. 새 opt-in 연구 경로를 production 성능 또는 기본 설정의 개선으로 간주하지 않는다.

## 이론에서 코드까지

비용은 ns 단위 CPU 시간, score는 무차원 게임 utility를 사용한다. native root score의 부호는 질의한 현재 player 관점이며 승/무/패는1/0/−1이다. 물리적 온도나 열역학 엔트로피와의 동치를 가정하지 않는다.

### 1. 중단 불가능한 계산 quantum의 비용 경계 — derived

B를 native CPU threshold, C0를 필수 초기화 비용, D를 시작한 한 quantum의 유효 상한, F를 마지막 정리 비용 상한이라고 하자. 완료 경계에서만 시간을 읽으면

    T <= max(B, C0) + D + F.

clock이 eta만큼 과소 읽을 수 있으면 B를 B+eta로 바꾼다. 정말로 알려진 D,F가 있고 시작 전 c+D+F<=B를 강제하며 초기화도 C0+F<=B를 만족하면 strict bound를 얻는다. 관측된 최대값이나 학습한 예측값을 미래의 결정론적 상한으로 대체할 수는 없다. 현재 구현은 boundary governor와 실제 debt를 기록하는 경로다. process startup·serialization·Python client를 포함한 all-in bound는 이 명제에서 따라오지 않는다.

adaptive risk spending의 별도 명제는 초기 사건 E0도 포함한다. 조건부 실패확률을 alpha_k로 유효하게 제어하고 alpha0+sum I_k alpha_k<=delta이면 전체 초과확률도 delta 이하이다. 이 확률 부등식은 유도했지만 실제 Quartz runtime에 대한 조건부 coverage를 추정값만으로 증명하지 않았다.

### 2. 정확 기억의 coupling — derived + implementation verified

동일 상태·모델·seed·논리 횟수에서 memory가 평가 payload 획득만 대체하고 방문 통계를 들여오지 않으면 검색이 관측하는 논리 trace가 일치한다. 이번 두 비용 창에서 모든1,472개 fixed-logical paired contrasts의 policy/chosen/root value가 일치했다. CPU 중단은 두 경로의 정지 index를 달리할 수 있다. 따라서 캐시 hit 또는 더 많은 iteration만으로 더 좋은 최종 action이라는 결론은 나오지 않는다.

이는 transposition table의 중복 방지와 양립한다. TT는 현재 탐색의 중복 상태 처리를 돕고, dormant payload store는 퇴역하거나 과거에 분기했던 관측 정보를 이후의 호환되는 demand에 제공한다. 처음부터 평가하지 않은 노드의 값을 복원하거나 과거 N/W/M2를 현재 증거로 합치는 구조가 아니다.

### 3. 유료 gate의 의사결정 regret — derived

m(x)=E[C_F-C_M|x], d*=1{m>0}, d=1{mhat>0}라 두면

    m(x)(d*(x)-d(x)) <= |m(x)-mhat(x)|.

두 선택의 부호가 같으면 좌변은0이고, 다르면 예측 오차가 |m| 이상이므로 성립한다. 그러나 gate 비용 g는 모든 질의에서 낸다. 실제 기대 절감은 E[d m-g]이며, 선택된 성공 질의에서만 절감이 양수라는 것으로 전체 이익을 주장할 수 없다.153의 fixed-logical CPU 데이터와154의 CPU-stopped deployment는 분포·estimand가 다르다. 검증하지 않은 density ratio나 target error bound를 가정하여 일반화 보장으로 바꾸지 않았다.

### 4. typed action class의 action-gap 손실 — derived

정책 index map phi:A->I와 reference qhat에 대해 v_i=min_{phi(a)=i}qhat_a, v*=max_i v_i, delta=max_a qhat_a-v*를 정의한다. 최선 class들의 집합을 J*, z*=max_{j in J*}z_j라 두고

    h=max_i(v*-v_i+z_i-z*)

를 사용한다. raw-logit argmax class 안의 어느 typed decoder에 대해서도 reference regret<=delta+h이다. 유효한 uniform true-score error epsilon이 별도로 있으면 true one-step regret<=delta+h+2 epsilon이다. h의 최소는0이며 delta는 class-only worst-member 보장의 floor다. multiple best classes에서는 h가 비볼록일 수 있다. 실제 native의 multiplicity-corrected decoder는 유효 logits에 맞춰 별도로 해석해야 한다.

현재 finite-search reference에는 알려진 epsilon이 없고 미방문 score 대입도 존재한다.1,104 reference roots에서 실제 typed alias가0이었으므로 이번 D 실험은 delta=0인 action-gap intervention이다. 양의 alias floor를 제거했다는 실증 주장은 하지 않는다.

### 5. 실패 요소를 살리는 다음 네 연산자 — derived + finite checked reserve

| 후보 | 구현 | 실험적 지위 |
|---|---|---|
| C07 tied hinge 방향미분 | active set의 최대 slope 차이와 첫 kink 시각 | affine logit 경로의 정확 모델; 현재 SGD를 교체하지 않음 |
| C08 timing hull | 전체 G/M 대 F 파이프라인의 finite-environment minimax 선택 | 두 관측 창의 plug-in 진단; 미래 coverage 없음 |
| C09 typed residual | class마다 sum r_a=0, 추가 자유도 \(\lvert A\rvert-\lvert I\rvert\) | 임의의 typed logit 표현; 실제 collision fixture·native head 통합 미실행 |
| C10 causal feature 구입 | E[(m_Y)+]-(E m_Y)+와 관측·결정 비용 비교 | 현 gate가 구별하지 못하는 resident-demand 정보를 유료로 살필 후보 |

C10에서 V_Y=(E|m_Y|-|E m_Y|)/2이고 0<=V_Y<=E|m_Y-E m_Y|/2이다. 모든 조건부 gain이 같은 부호라면 예측 크기가 달라도 routing 정보가치는0이다. 따라서 feature를 늘리는 것만으로 이득이라고 하지 않고, 정보로 바뀌는 실제 선택의 가치에서 feature와 추가 추론 비용을 뺀다. 현재 gate가 동일 family/dimension/cap에서 resident 상태 차이를 보지 못한다는 제약을 이 조건으로 다음 구현에 연결한다.

## 실제 실험

F는 fresh, M은 항상 exact memory, G는 유료 학습 gate, Z는 gate를 계산하지만 resident를 강제로 bypass하는 대조군이다. D는 G teacher와 action-gap hinge를 사용한 student다.

| 비용 조건 | 대조 | 창0 | 창1 | 합산 |
|---|---|---:|---:|---:|
| 동일 논리 횟수 | M/F | 0.976871 | 0.986566 | 0.981707 |
| 동일 논리 횟수 | G/F | 1.003226 | 1.001619 | 1.002422 |
| 동일 논리 횟수 | Z/F | 1.013594 | 1.016340 | 1.014966 |
| 동일 논리 횟수 | G/M | 1.026979 | 1.015257 | 1.021101 |
| 동일 native CPU threshold | M/F | 0.989914 | 0.977366 | 0.983620 |
| 동일 native CPU threshold | G/F | 0.989829 | 0.994380 | 0.992101 |
| 동일 native CPU threshold | Z/F | 1.015934 | 1.026313 | 1.021111 |
| 동일 native CPU threshold | G/M | 0.999914 | 1.017408 | 1.008623 |

여기서 주비용은 각 cell의 native child 전체 수명에 대한 wait4 user+system CPU와 해당 cell 내부에서 측정한 Python client CPU의 합이다. coordinator 시작, cell 밖의 준비·계약 검증, 별도 학습·복구·게시 비용은 이 비율에 포함하지 않는다.

비율은 candidate/baseline이며1보다 작으면 해당 비용 측정에서 감소했다. 각 lane의 log2 비율을 평균하고 family 안에서 lane을 동등하게,6개 family도 동등하게 가중했다. 두 창은 동일 의미 상태의 반복 측정이고 F/G baseline과 모델을 공유하므로 독립 표본 수나 신뢰구간으로 읽지 않는다. 같은 native threshold에서도 실제 all-in CPU, iteration 수, 선택 action은 다를 수 있다.

| 학습 비교 | base CE+MSE 개선 | hinge 개선 | proxy regret 개선 |
|---|---:|---:|---:|
| M/F | +0.029026 | +0.097181 | +0.015521 |
| G/F | +0.015413 | +0.087103 | +0.015921 |
| D/G | -0.030650 | +0.544709 | +0.014736 |

학습 비교는 공통 reference의 held-out CE+MSE, hinge, raw-class worst-member proxy regret를 별도로 계산한다. positive improvement는 baseline minus candidate다. D/G의 proxy 개선과 기본 손실 악화를 함께 보존했다.1,150개 panel roots는 이전153 및 현재 split 사이의 full/feature/available semantic key 중복을 배제했지만 모든 symmetry orbit·모든 가능한 trajectory prefix의 분리를 증명한 것은 아니다.

| native 비교 | W / D / L / 미완결 | raw N | eligible family-macro 구간 |
|---|---:|---:|---:|
| search M/F | 13 / 2 / 17 / 14 | 46 | [-0.179167, +0.254167] |
| search G/F | 17 / 3 / 15 / 11 | 46 | [-0.170833, +0.212500] |
| weight M/F | 30 / 5 / 39 / 18 | 92 | [-0.131250, +0.152083] |
| weight G/F | 36 / 3 / 34 / 19 | 92 | [-0.166667, +0.108333] |
| weight D/G | 42 / 2 / 33 / 15 | 92 | [-0.002083, +0.222917] |

native 대국은 총368개 중291개 terminal,77개 censor다. G/F의 byte-identical chess model 두 쌍에 해당하는4개 대국은 strength credit에서 제외한다. completion interval=[(W-L-U)/N,(W-L+U)/N]은 미완결 결과를[-1,1]에 두는 identification interval이며 통계적 신뢰구간이 아니다. 모든 family-macro 기력 대조 구간이0을 포함한다. W/D/L/미완결과 raw N은 전체 receipt 집계이고, 우측 구간은 alias를 제외한 뒤 family별 구간을 계산해 평균한 값이다. 특히 weight G/F는 raw92개 중 eligible88개라 표시된 raw counts에 식을 한 번 적용한 값과 우측 구간이 다르다.

| 외부 실행 경로 | 실제 대국 | W / D / L / 미완결 | 판정 범위 |
|---|---:|---:|---|
| GNU Go | 28 | 0 / 0 / 12 / 16 | declared engine/solver search |
| MoHex | 4 | 0 / 0 / 4 / 0 | declared engine/solver search |
| NN7_X1_policy | 4 | 0 / 0 / 4 / 0 | policy inference; tree search0 |
| OpenSpiel | 4 | 0 / 0 / 4 / 0 | declared engine/solver search |
| Pons | 4 | 0 / 0 / 4 / 0 | declared engine/solver search |
| Rapfi | 20 | 0 / 0 / 20 / 0 | declared engine/solver search |
| Rapfi_NNUE_policy | 4 | 0 / 0 / 4 / 0 | policy inference; tree search0 |
| Stockfish | 8 | 0 / 0 / 8 / 0 | declared engine/solver search |

외부8개 protocol route를 모두 실제 실행했다. 이것은8개의 독립 엔진 codebase라는 뜻이 아니다. CPU 설정과 상대 엔진 예산이 다르고 historical opening을 재사용했으므로 calibrated rating·동일 연산량 기력 비교가 아니다. Korean Go3설정, Omok/Caro는 일치하는 외부 규칙 계약이 확인되지 않아 해당 대조를 차단했다. native Gomoku7은 win4라 Rapfi win5와 직접 붙이지 않고 NN7 policy 경로를 사용했다. 모든23 native lane에는 실제 rule engine과 학습 가능한 neural evaluator 경로가 있다.

MoHex는 정확히 이전의 두 실패 prefix를 재생했다. `perform_pre_search 0`과 `use_root_data 0`으로 ordinary UCT의 합법 응답·정상 종료를 확인한 뒤 네 실제 대국을 수행했다. 네 판은 모두 패배였다. 원 SIGSEGV의 instruction-level 원인은 backtrace로 증명하지 않았으며, 이전 실패·중간 repair 실패·최종 결과를 함께 보존했다.

## MathHarness와 mutation 이력

1,031개 기존 contextual candidate records와 실패 근거를 보존했다. 각 후보의 유용한 구성 요소를 다른 자원·학습 계약으로 옮기는 reuse route를 남겼으며,1,031개 whole candidate를 전부 재실행했다고 주장하지 않는다. 초기 lineage log-priority의0.25배 전이는 명시적인 탐색 heuristic이다.

이번 점수는 사전에 동결한 비용·학습·기력 규칙으로12번만 갱신했다.3,588개 context-locked raw identity를 연결했고, 같은 의미 trial의 같은 context 중복 가산을 차단했다. 비용은 negative family-mean log2 CPU ratio, 학습은 held-out base CE+MSE 개선, 기력은 미완결 보정 구간이0의 한쪽에 있을 때의 보수적 끝점이다. 다섯 기력 증분은 모두0이다. D의 기본 손실 악화는 음의 점수로 반영했다. hinge 개선을 별도 학습 승리로 이중 가산하지 않았다.

M/F→N154-R03, G/F→N154-R05, D/G→N154-R04의 연결은 이미 선택해 구현한 복합 경로에 점수를 배정하기 위한 사후 명시적 bookkeeping이다. 점수 계산 규칙은 결과 전에 동결했지만, 이 매핑을 개별 구성요소의 인과효과나 별도로 사전 등록된 매핑으로 해석하지 않는다.

| 복합 경로에 배정한 후보 | 최종 log-priority | 최종 proposal weight |
|---|---:|---:|
| N154-R03 (M 경로) | +0.100296059 | 0.053950179 |
| N154-R05 (G 경로) | +0.023363780 | 0.050695780 |
| N154-R04 (D 학습 경로) | -0.030650151 | 0.048555952 |
| 나머지 17개 후보 합 | 각 후보 기록 유지 | 0.846798089 |

전체20개 개별 값과 검증은 FINAL_HARNESS_CHECK154.json 및 MATHHARNESS154.json에 있다. C09/C10에서 empirical ledger12건·component3,588건의 canonical SHA는 독립 검토 당시와 같고, 새 후보로 인한 normalization만 바뀌었다. 가중치 합은1이다.

20% uniform floor와80% softmax를 섞어 실패 후보도 탐색 대상에 남겼다. weight는 연구 자원 배분용이고 과학 명제가 참일 확률이나 독립 증거량은 아니다. cost/learning/strength는 다른 단위와 context를 보존한다.

## 인지·신경과학의 적용 경계

CTM의 internal time과 neuron-history/synchronization은 논리 simulation index와 실제 CPU clock을 분리하는 설계에 참고했다. CMM의 단기·장기 상태 분리는 현재 search statistics와 장기 exact payload를 분리하는 계약에 대응시켰다. Plastic CTM의 slow parameter/fast state 구분은 evaluator의 identity를 바꾸는 plasticity와 metacontrol만 바꾸는 plasticity를 구분하는 이유가 된다. SNN eligibility의 감쇠 trace는 다음 causal demand feature 후보로 남겼다.

현재 코드는81-parameter offline-trained feedforward gate와 discrete exact payload store다. CTM/CMM/SNN 신경모델 자체를 구현하거나 생물학적 등가성을 시험한 것은 아니다. evaluator fast state가 바뀌면 그 state까지 identity에 포함하거나 cache를 무효화해야 한다. 이런 조건을 생략한 plastic evaluator reuse는 현재 exact coupling을 보존하지 못한다.

주요 원전: [Sezener–Dayan, MCTS computation value](https://proceedings.mlr.press/v124/sezener20a.html), [Lazaric–Ghavamzadeh–Munos, cost-sensitive policy iteration](https://jmlr.org/papers/volume17/10-364/10-364.pdf), [Sakana CTM](https://pub.sakana.ai/ctm/), [CMM arXiv2610.07907](https://arxiv.org/abs/2610.07907), [Sakana CMM/Plastic CTM architecture account](https://pub.sakana.ai/cmm/). 문헌의 전역 최적성·생물학적 성능 명제를 Quartz neural PUCT에 그대로 옮기지 않았다. 원전 retrieval/검증 범위는 SOURCES154_AGENT.json, SURVEY154.md, COGNITIVE_MAPPING154.md에 남겼다.

## 검증·한계·복구

| 실제 검증 | 근거 범위 |
|---|---|
| native29개 검증 + release build | CPU governor·counter·terminal·gate off/on·identity·기존 semantics |
| gate18개 검증 | 실제81-parameter fit, artifact/source identity, signed cost/NumPy parity |
| driver/harness12개 검증 | 실제 gradient·hinge finite difference·typed target·context credit |
| external49 tests +8 subtests | 규칙·WDL관점·정상종료·copied assets·유료 gate |
| 독립2944cost/184model/368native/76external 재계산 | raw receipts·별도 NumPy float64 순전파·하네스12증분/3588component |
| 이론·reserve의 finite checks | exact-rational cases·반례·경계조건; 전역 정리의 대체물이 아님 |

독립 saved-model 순전파의 base-loss 차이는 최대8.09e-7, hinge 차이는5.56e-7, raw-class proxy argmax 차이는0이었다. reference의 family-balanced 방문 coverage는0.827243이었다. 전체10,304 cost queries 중1,836개는 필수 root 평가만 수행한0-simulation fallback이며, CPU threshold 최대 초과 관측은4,038,281ns였다. 이런 실제 초과를 숨기지 않았고 결정론적 all-in hard-cap 보장으로 읽지 않는다.

원 학습 receipt는 매 step loss/gradient L2 norm, backward/update counts와 initial/final weights를 저장했다. full gradient tensor를 원 실행 당시 저장했다는 주장은 하지 않는다. 사후 복구 결과는 아래 별도 지위로 기록한다.

사후 deterministic replay에서184개 fit×48step을 재구성해52,992개 named tensor를 저장했다. 원본8,832개 step 각각의 objective와 gradient-L2 norm, 총17,664개 scalar, 측정 곡선, 최종 모델 SHA·실제 바이트가 정확히 일치했고 입력 자료는 변경되지 않았다. 각 NPZ는 parameter명·shape·dtype·step순서·source hash·배열 hash를 포함하며 저장 후 다시 읽어 검사했다. 압축 합254,179,728 bytes, raw937,113,600 bytes다. 전체 child recovery cost35.063236 CPU초/35.289120587 wall초는 원 실험 비용과 별도다. 이는 남아 있는 모든 관측 및 고정 계산 경로에 일치한 재구성이며, 존재하지 않는 당시 gradient 파일과의 직접 바이트 비교는 아니다. 추가 primary fit·독립 실험·성능 credit은0이다. 원본 누락과 이 복구의 출처는 GRADIENT_REPLAY154_CONTRACT.md 및 별도 summary/process receipt에 남겼다.

GitHub CI의 C06 Rust 전체 테스트와 real-loop는 통과했다. Python 작업은 Ruff 형식 검사에서 멈춰 전체 pytest가 실행되지 않았다. 정확한 parent153도 같은 단계에서 실패했지만 두 실패의 파일 단위 원인이 같다고 판정하지 않았다. 실패 로그 retrieval은 빈 결과였고 연구 venv에는 Ruff module이 없어 exact attribution이 남아 있다. 연구 범위의 실행 검증과 전체 repository CI green을 구별한다. production merge/release는 하지 않았다.

C09 실제 backup-only rehearsal은 exit0으로 완료했다. HEAD `db588b85d6a89c797010f82a524ca353d7278438`와 tree `82de7267c84feac098f778e1ca5185d300e81361`를 빈 Git 저장소에 복원했다. 12,275개 RUN 경로를 materialize하고 과거 버전을 포함한 8,372개 고유 CAS 객체를 모두 byte-hash 검증했다. 고유 보존 데이터는 6,596,132,089 bytes다. 241개 asset source 경로와35개 runtime 경로의 바이트·크기·mode를 확인했고, 실제154 D 모델을 쓴 native6개 기계적 query와 외부8개 route의9개 합법 decision을 복사본에서 실행했다. 이 검사는 새 학습이나 새 과학 대국을 추가하지 않는다. 실제 receipt는 RESTORE_REHEARSAL154.json에 보존했다. 최종 C10 snapshot의 같은 복원은 게시 후 별도로 실행하며 외부 READBACK-C10.json과 FINAL_COMPLETION154.json이 그 실제 결과를 기록한다.

각 stage의 watchdog은 원 THESIS, CONTROLLER_NOTES, legacy proposal의 실제 과거 commit/path/hash와 보호 소스, parent의 exact HEAD·clean 상태, theory freeze를 확인한다. semantic watchdog은 CPU 이득으로 원 P2를 대체하지 않는지, family indicator를 사용하는 gate를 family-blind라고 부르지 않는지, 인간 전문가 서명을 직접 목표로 바꾸지 않는지 점검한다. 원 repo·parent153의 상태는 유지했다.

C10 commit의 실제 HEAD/tree, 원격 일치와 최종 복원 결과는 외부 publication/readback receipt가 최종 authority다. 현재 연구 branch의 보존된 default 동작과 parent153으로 되돌릴 수 있고, base bundle+최종 cumulative delta+CAS로 연구 코드와 데이터를 복원할 수 있다. 일반 OS/Python 환경 전체 이미지나 Dropbox cloud 동기화 완료를 주장하지 않는다.

## 다음 연구의 구체적 선택

1. **C10 paid causal-feature gate를 우선한다.** resident-compatible payload 수, 모델 epoch, 최근 demand trace를 질의 이전에 read-only로 관측하는 최소 native header를 만들고 관측비용을 직접 과금한다. 현재 G, F, M, Z를 대조군으로 유지하며 새로운 trajectory·새 timing block을 사전에 동결한다.
2. **D의 유익한 action-gap 요소를 유지하되 base-loss tradeoff를 다룬다.** 기존 protected-gradient machinery를 재사용하고 C07의 exact directional/first-kink 연산자를 affine final-head update에 연결한다. base loss, proxy regret, native play를 각각 평가한다. 현재154 held-out 데이터를 tuning과 validation에 동시에 재사용하지 않는다.
3. **typed residual head는 native collision witness를 먼저 요구한다.** 실제 양의 alias floor가 확인된 상태에서만 C09 좌표를 head/serialization/native decoder에 연결한다. 지금의 alias0 panel을 그 효과의 증거로 사용하지 않는다.
4. **기력은 완결률과 적정 난도를 먼저 개선한다.** 새 opening과 적절한 상대 설정을 prospectively 정하고 censored game을 줄인다. 이번 external0승 결과를 성공으로 재분류하거나 미완결을 무승부 처리하지 않는다. 원 P2를 주장할 다음 단계에는 별도의 비열등성 설계와 confidence interval이 필요하다.

각 선택은 이미 코드화한 reserve 연산자와 이번 실패·양성 구성요소를 연결한다. 미래의 비용 절감·일반화·기력 개선은 다음 독립 실험에서 판정한다.
