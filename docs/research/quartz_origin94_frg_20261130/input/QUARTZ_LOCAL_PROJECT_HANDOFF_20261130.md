# Quartz 프로젝트 전달: FRG·BO·control의 다음 적용 단위

2026-11-30 · Asia/Seoul

## 1. 전달 목적과 source identity

이 문서는 완료된 단일 이론 루프의 결과를 실제 Quartz 작업에서 소비하기 위한 명세다. 수학적 정의와 완전한 증명은 `QUARTZ_FRG_THEORY_HANDOFF_20261130.md`의 Appendix A–C에 있다. 이 문서의 제안 타입과 파일은 현재 저장소에 구현된 것으로 표기하지 않는다.

기준 저장소: `cosmosapjw-quantum/quartz`

기준 연구 브랜치: `research/quartz-origin93-retain-20261130`

기준 commit: `c49e7538703ac1f163bdd1079a38a5ec975772ef` (2026-11-30 16:16:46 KST)

읽은 최신 완료 노드는 Origin92이고 Origin93는 C04 진행 중이다. 이 전달서가 Origin93의 종료나 다음 Origin 번호를 예약하지 않는다. 적용 세션에서는 그때의 HEAD와 완료 상태를 읽어 아래 source mapping을 갱신한다. Theory package의 code는 검산 도구이며 production Quartz 변경은 없다.

### 유지할 과학적 목적

P1의 posterior decision-loss/compute-cost 목표, P2의 지정 A1 legacy 대비 최소30% NN-evaluation 절감과 경기력 비열등성, P3의 emergent GM signature, P4의 wired CPU cost를 유지한다. Positive priced utility만으로 P2를 대체하지 않는다. Same evaluator/checkpoint 비교를 유지하고 small-NN와 Rapfi의 label law를 분리한다. Runtime에서 실제 관측으로 추정한 VOC는 현재 thesis가 허용한다. Independent oracle/signature label은 runtime 입력이 아니다.

## 2. 다음 하나의 권장 작업

**고정 acquisition 아래, stage-2 readout이 변경된 stopping states의 conditional net contrast를 joint-law 형식으로 보존하고, 그 표현이 retention 선택과 다음 관측 가치를 얼마나 보존하는지 판별한다.**

기존 Origin93가 같은 목표를 진행 중이므로 해당 노드의 완료 결과를 먼저 재사용한다. 그 다음도 추가적인 넓은 controller sweep보다 다음 세 연결에 집중한다.

1. **Live state → contrast:** 현재/retained action identity, enabledness, 고정 continuation에서의 signed payoff/future-cost 차이를 함께 유지한다.
2. **Contrast → acquisition:** Prospective probe와의 common covariance/kernel을 제공할 수 있을 때만 KG 또는 finite-law information value를 계산한다.
3. **Conditional result → whole policy:** Changed-policy occupancy 또는 complete-game experiment로 실제 J(π)−J(ρ)를 평가한다.

이 셋은 같은 scientific target를 다른 단계에서 소비하는 연결이다. 추가 probe를 구매할지와 이미 관측한 후 어느 행동을 택할지는 다른 decision이다.

## 3. 실제 consumer mapping

| 현재 파일/객체 | 확인한 역할 | 전달할 결과 | 현재 구현과의 관계 |
|---|---|---|---|
| `src/mcts_server/geom89.rs`: `seq_features92` | 43→20 projection | Feature schema, q의 domain, actual previous/current identity를 포함한 carrier | 20-vector alone을 전체 state로 취급하지 않음 |
| 같은 파일: `seq_decide92` | Stage/active/prev/basego와 conditional stop/retain/buy | Enabledness/decoder/priority 계약, option-specific error, gap certificate | 현재 1e-10 guard를 semantic error bound로 교체하지 않음 |
| `src/mcts_server/k47_nn.rs` resident prefix loop | Serial7×7 PUCT, stage, cache, physical/logical receipts, native/fallback | 실제 transition과 incremental paid cost의 connection | Cache-hit zero-call과 추가 정보의 관계를 명시 |
| Origin92 `policy92.py` | Python reference callback과 state updates | Source-matched action/continuation semantics | Native/Python 동일 policy identity 비교의 기준 |
| Origin92 `fit92.py` | Family-blocked nested continuation fitting | Label target/fit split/continuation identity | Fitted residual만으로 uniform E_j 선언 금지 |
| Origin84 `kg84.py` | Joint payoff/cost Gaussian projection, correlated KG | Lost innovation E_T, singular duplicate, contrast-based acquisition diagnostic | 기존 KG 구현을 먼저 재사용 |
| `src/mcts/policy/finite_metalevel.rs` | Finite hidden-world reference | Exact Q1/Q2 finite fixture의 consumer 후보 | Native neural backup likelihood와 동일시하지 않음 |
| `scripts/controller_optuna.py` | Existing frozen-checkpoint surrogate tuning | Target/fidelity/experiment-cost를 보존한 연구 실험 선택 | BO 자체의 최초 도입으로 주장하지 않음 |

소스 일부는 대규모 파일에서 관련 영역만 읽었다. 정확한 read scope와 보존된 Git blob은 `source_work/SOURCE_PROVENANCE.json`에 있다.

### Native priority의 명시적 취급

현재 `!active` 분기에서 `basego=true`는 continuation을 우선한다. 두 가지 과제를 구분한다.

- **현행 policy의 정확 재현:** 이 priority와 fallback/teacher flags를 그대로 보존한다.
- **새 optimal-control candidate:** STOP/RETAIN/ACQUIRE의 허용 집합과 강제 priority를 연구 정의로 새로 선언한다.

Q1/Q2의 ‘항상 STOP 가능한’ 모델이 current native code의 모든 선택 규칙을 기술한다고 말하지 않는다. 이 구별 없이 quotient-optimal policy를 기존 함수에 끼워 넣으면 이론 대상 자체가 달라진다.

## 4. 제안하는 최소 데이터 계약

아래는 설계 명세이며 직렬화 코드가 배포된 것은 아니다. `QUARTZ_THEORY_CONTRACTS.json`에 동일한 필드와 출력 조건을 기록했다.

### 4.1 `ContextIdentity`

필수 식별자는 repository commit, lane, rule, evaluator/checkpoint, opponent, fixed downstream continuation, opening-family distribution, root reset/cache convention, budget policy다. 같은 이름의 model이라도 checkpoint 또는 continuation이 바뀌면 새 문맥이다. Artifact hash와 의미상의 동일성 증명은 서로 다른 필드로 둔다.

온라인 허용 정보와 offline terminal label을 분리한다. Future payoff·oracle move·미관측 rollout 결과가 online state로 유입되지 않게 입력 경계를 명시한다. 이는 이미 존재하는 Quartz 목적의 데이터 의미를 유지하는 조건이다.

### 4.2 `ControlObservationRecord`

필수 내용은 stage index와 실제 prefix, current move ID, previous safe move ID 또는 없음, active, base_go, legal/retention eligibility, 현재 policy-priority mode, feature schema, source observation IDs, cache/tree identity, physical-call receipt와 logical-visit receipt다.

20-vector는 이 record의 일부다. `prev=2`와 `prev=3`이 같은 change-indicator를 만들어도 실제 retained move는 다르다. 이것은 읽은 feature 식 수준의 판별 예이며, 특정 actual board에서 엔진 오류를 관측한 결과는 아니다.

### 4.3 `PairedContinuationLabel`

하나의 reached-state witness에 current/retained IDs, continuation-ρ ID, source family/seed/coupling, payoff 두 값, future physical-call 두 값, 이미 지불한 acquisition receipt를 함께 둔다.

\[
D=Y_b-Y_c,\quad F=C_b-C_c,\quad Z=D-\lambda F.
\]

Sunk acquisition은 이 recommendation contrast에서 상쇄되지만 whole-policy total cost에는 남는다. F<0을 유효하게 허용한다. 새 acquisition의 actual paid-call count는 비음이다. Paired payoff/cost의 covariance와 공유 family 의존성을 보존한다.

### 4.4 `JointLawWitness`

Target vector, prospective probe, observation noise와 source discrepancy가 하나의 법칙에서 정의되어야 한다. Gaussian working model이면 μ, covariance blocks C/S, support/rank, fitted/calibrated 상태와 calibration data identity를 저장한다. Exact duplicated sample ID는 independent observation ID와 구분한다. Singular covariance를 임의 jitter로 바꾸면 exact witness가 달라진다는 사실을 기록한다.

Robust retention을 계산하려면 law vertices 또는 유한 polytope를 공급한다. 각 row의 최악 conditional mean을 임의 결합한 결과가 원 model class에 실제 포함되는지 확인한다. Mean intervals만으로 joint covariance 또는 counterfactual coupling이 결정되지는 않는다.

### 4.5 `ConnectionDiagnostic`

입력에는 q 또는 T, domain, compared model pair, protected target/backward value를 둔다. 출력은 다음 중 실제로 계산 가능한 것만 채운다.

- Gaussian contrast lost-innovation matrix E_T와 PSD/support 상태.
- One-step KG full/compressed, compression loss bound, supplied e_delta/e_tau/e_cost.
- Stop error ε_j, paid-cost error, next-kernel defect η_j, E_j와2E_j.
- Option별 interval 및 strict margin certificate.

Bound가 주어지지 않았으면 숫자0을 채우지 않는다. `unresolved`와 필요한 input을 반환한다. Exact finite model, analytic supplied bound, declared high-probability event, fitted working estimate는 별도 evidence kind다. 현재 수치 guard를 error bound로 재사용하지 않는다.

### 4.6 `PolicyTransferRecord`

π/ρ identity, initial distribution, game horizon/absorbing convention, evaluation law, label continuation, candidate occupancy 또는 validated density ratio/TV bound, terminal payoff/physical cost를 기록한다.

\[
J(\pi)-J(\rho)=\sum_hE_{d_h^\pi,a\sim\pi}A_h^\rho.
\]

기존 training occupancy union이나 family weight를 candidate/reference density ratio로 간주하지 않는다. Absolute continuity가 없으면 해당 importance-weight formula를 사용하지 않는다. Acquisition 변경이 있으면 retention m만이 아니라 전체 action advantage가 필요하다. Complete-game direct comparison은 이런 nuisance estimation을 피하는 대안이며 원래 same-checkpoint 조건을 유지한다.

### 4.7 `ExperimentStream`

Frozen candidate ID, target definition, fidelity/source ID, family-block sampling protocol, deterministic range bound, bias bridge, query cost, 후보/stream 수와 alpha allocation을 보존한다.

BO는 다음 stream/family/fidelity를 선택한다. Frequentist confidence는 reveal 직전 전체 허용 정보에 대해 constant conditional mean 및 boundedness가 실제 성립하는 경우에만 사용한다. 후보 fit과 CAL에 쓴 family를 독립 최종 검증 family라고 재명명하지 않는다. Score와 NN-call components의 confidence budget을 별도로 둔다.

Bias bound b는 sampling을 반복해도 자동 축소되지 않는다. 그러나 b가 true target gap보다 크다는 이유만으로 해당 fidelity를 버리지는 않는다. 정확한 판별은 transport interval이 decision boundary를 분리하는가다. Review에서 이 점을 수정했다.

## 5. 계산 가능한 입력에서만 나오는 보장

| 공급된 입력 | 계산 결과 | 실제 판단 |
|---|---|---|
| Joint Gaussian C,S,T | E_T 및 ΔKG≤sqrt(E_T/(2π)) | 현재 contrast posterior와 one-step 정보압축 손실 |
| ε_j,η_j,enabledness 보존 | E_j 재귀와 regret≤2E_j | 선언한 finite control model의 값/정책 손실 |
| 각 option value interval | Lower(winner)>max Upper(other) | 같은 feasible domain에서 unique decision 보존 |
| Fixed population common-law vertices | Robust retention LP/dual | 그 population의 robust conditional gain |
| Candidate occupancy 또는 validated bound | J difference/TV lower bound | Local gain을 whole policy로 수송 |
| Fresh bounded paired blocks와 valid fidelity bridge | Time-uniform target interval | 적응 실험 allocation과 stopping에서 coverage |

관측 비용이0이면 자동 무가치가 아니고, 같은 관측 복제이면 자동 새 정보가 아니다. Fitted mean-only model에 covariance가 없으면 B1/B2 acquisition을 계산할 근거가 아직 없는 것이다. Gaussian working model을 쓰는 결정과 calibrated statistical certificate는 별도로 기록한다.

## 6. 적용 코드의 제안 모양

다음 이름은 **제안**이다. 현재 repository 파일이 아니다.

```python
context = ContextIdentity.from_pinned_source(...)
record = ControlObservationRecord.from_resident_state(...)
labels = PairedContinuationLabel.for_fixed_continuation(...)
law = JointLawWitness.build_from_declared_model(context, labels, probes)

projection = contrast_projection(law, observation_map)
control_bound = propagate_control_defects(stop_errors, connection_defects)
retention = robust_retention(law.region, enabled_retention)
transfer = policy_occupancy_transfer(reference, candidate, target_evidence)
next_experiment = select_experiment(declared_target, law.posterior, experiment_cost)
```

`region`과 `posterior`는 서로 다른 객체다. `law.region`이 없으면 robust LP를 임의로 생성하지 않는다. `transfer` 입력이 부족하면 conditional 결과만 내고 whole-policy lower bound는 unresolved다. 위 함수 호출은 상태를 어떻게 연결할지 보여주는 명세이며 executable API를 제공했다고 주장하지 않는다.

Research prototype은 기존 Origin84/92/93 Python source의 exact target semantics를 먼저 사용하고, 충분한 오차 입력이 생긴 계산만 runtime에 검토할 수 있다. 새 cold-path GP fitting을 매 move의 hot path에 삽입할 필요는 없다. 모델 등록/amortization은 Origin93의 immutable identity 계약을 재사용한다.

## 7. 전달된 acceptance fixture

이론을 실제 코드로 옮길 때 비교할 최소한의 판별 예는 다음이다. 본 패키지는 이미 이 예들을 exact 계산했다. Source engine integration의 결과는 별도다.

| fixture | 반드시 구별되는 결과 |
|---|---|
| Common-mode/contrast noisy probes | MI는 각각(1/2)log2, KG는0과1/sqrtπ |
| Duplicate vs independent likelihood | Innovation variance1/2와2/3 |
| Source bias L=Θ+B | Perfect L 이후 target posterior variance1/2 |
| Benefit/cost ratio vs priced net | 서로 다른 experiment winner |
| Same readout, different paid cost | Cache-hit0 vs miss3/10에서 STOP/BUY 변화 |
| Protected f,g but not max(f,g) | 개별 기대1/2 보존, max 기대1 vs1/2 |
| Common-law retention vs row enlargement | Robust gain1/10 vs0 |
| Changed occupancy | Reference surrogate+1/5, true gain−9/10 |
| Strict gap boundary | gap=2ε에서 tie 가능; strict gap만 certification |
| Adaptive sampling allocation | 전체 failure allocation 합α; coverage는 sampling assumptions 필요 |

제공된 `reproduce_exact.py`는 새 output 디렉터리에서 저자 검산91개를 재현한다. Independently written review fixture는 `review/independent_checks.py`에 별도 보존한다. Wolfram 결과는 정확한 항등식의 별도 교차 계산이며 engine build/tournament와 구분한다.

## 8. 후속 구현·실험의 완료 기준

다음 실제 프로젝트 작업은 아래 순서가 충분하다. 이를 별도의 관리 체계로 늘리지 않는다.

1. 현재 HEAD/진행 중 Origin93 결과와 위 source consumer를 대조하고 한 문맥·한 acquisition·한 continuation을 고정한다.
2. Existing paired labels에 빠진 identity/cost/coupling 필드가 있는지 확인하고, 선언한 conditional law의 input을 구성한다.
3. Exact fixture를 해당 adapter/diagnostic에 연결해 sign·cost·enabledness·duplicate 처리를 확인한다.
4. 고정 cohort에서 representation/contrast diagnostic과 conditional retention 결과를 얻는다. 보장이 없는 수치는 working estimate로 표시한다.
5. 후보를 고정한 뒤 fresh same-evaluator complete-game comparison으로 score와 physical-call components를 평가한다. 후보선택 데이터와 최종검증을 구별한다.

결과가 model comparison이었는지, code parity였는지, cost engineering이었는지, actual policy benefit이었는지를 따로 기록한다. 조건부 양의 이득이나 P1 정합성만으로 P2를 완료 처리하지 않는다. 본 문서는 이 후속 작업에 필요한 수학적 계약을 제공하며 후속 실험을 수행한 기록은 아니다.

## 9. 함께 전달하는 자료

- `QUARTZ_FRG_THEORY_HANDOFF_20261130.md`: 연구 본문과 전체 증명.
- `QUARTZ_FRG_BO_CONTROL_PRELUDE_20261130.md`: 같은 루프에 포함한 BO/control 선행 합성.
- `QUARTZ_THEORY_CONTRACTS.json`: 필드·출력·evidence status 명세.
- `reproduce_exact.py`, `README_REPRODUCE.md`: 독립 output으로 저자91개 exact 검산 재현.
- `VALIDATION_SUMMARY.md`, `R1_R10_CLOSEOUT.json`: 실행 결과와 제한.
- `review/`: 한 차례 독립 검토, 자체 fixture, 최종 reviewed hashes.
- `source_work/`, `inputs/`, `BIBLIOGRAPHY_AND_REUSE.md`: source와 선행 FRG/문헌 provenance.
