# Quartz Origin155 연구 보고서 — 인과적 기억 관측, 유료 메타제어, 보호된 신경망 보정

작성일: 2026-12-05, Asia/Seoul. **Origin155의 이론·구현·실험 결과 보고서**다. 원시 자료에 결속된 `RESULTS155.json` SHA256 `8d5bdd229507c751a0b8651dfa2f21eca25eb866ebb130687659ed6bbdb85041`, 실제 credit receipt와 독립 대조 결과를 사용한다. 본문에는 게시 전에 확정할 수 있는 과학 결과와 C09 복원 근거를 기록한다. 이 문서를 포함하는 **C10의 exact HEAD/tree, 그 HEAD의 원격 일치·CI·최종 백업 단독 복원·중복 정리**는 게시 후 생성하는 별도 `Quartz_Origin155_Restore_Receipt.json`이 기록한다. 자기 커밋의 hash나 아직 실행하지 않은 검증 결과를 본문에 미리 넣지 않는다. [final results projection][finalprojection] [detailed evidence projection][finaldetails]

근거 표시는 `[derived]` 직접 유도, `[numerically checked]` 유한 수치·유리수 검산, `[implementation-verified]` 실행된 구현 검증, `[literature-supported]` 확인한 원문에 근거한 설계 맥락, `[conjectural]` 아직 시험하지 않은 가설, `[unresolved]` 필요한 근거가 없는 주장, `[blocked]` 현재 계약을 충족하지 못한 경로로 구별한다. 아래 실험값은 지정된 유한 패널에서의 관측이며 모집단 보장으로 승격하지 않는다.

## 1. 이번 단계에서 달성한 것과 아직 달성하지 못한 것

Origin155는 부모 Origin154의 두 실패를 구체적인 코드 변경으로 이어 갔다. 첫째, 실제 resident memory의 정보를 읽기 전에 내리던 비용 판단을 **현재 질의보다 앞서 관측한 유료 native header와 하나의 native gate 호출**로 연결했다. 둘째, 보조 action-gap hinge를 함께 최적화할 때 기본 CE+MSE가 악화되던 D 경로에 대해, **일반 base SGD 직후의 모델을 기준으로 policy head만 보정하고 실제 저장 모델의 손실을 검사하는 P 경로**를 구현했다. 원래 탐색·게임 규칙·기본 동작은 보존하고 명시적 연구 경로를 추가했다. [C01][c01] [C02][c02] [C05][c05]

핵심 관측은 다음과 같다.

- **실제 학생 신경망 학습:** 23 lane × 2 seed × F/M/G/D/P = **230 fits**, 각 48회, 합계 **11,040 primary optimizer updates**를 수행했다. gate G/C의 별도 **2 fits × 512 Adam updates = 1,024 updates**와 구별한다. P의 추가 head gradient 계산·수동 보정은 이 primary 업데이트 수에 합치지 않는다.
- **P 보정:** 총 **2,208번**의 실제 시도 중 **2,080번 수락, 128번 거부**, 기록된 local nonincrease violation은 **0건**이었다. 거부 이유는 저장·재로딩한 float32 후보에서 관측 base loss가 증가한 것이며, 모두 해당 단계의 post-base 모델 바이트로 복구했다. 모든 시도에 실수 연산상의 공동 하강 구간이 있었음에도 약 **5.80%**가 거부되었다. 따라서 실제 serialization guard는 이론식의 장식이 아니라 실행 결과를 바꾼 장치였다. 수락 횟수와 실제 parameter byte가 달라진 횟수는 별도 필드다.
- **heldout 기본 손실:** equal-family descriptive macro에서 P/G 개선량은 **+0.002742140491803487**, D/G는 **−0.014001753926277161**였다. 여기서 양수는 첫 번째 arm의 common-reference CE+MSE가 낮다는 뜻이다. P의 집계 `train_cpu_ns`는 **55,392,632,724 ns**, G는 **9,810,587,740 ns**로, 이 측정 필드에서 P는 G의 약 **5.6462배**를 사용했다. 작은 일반화 지표 개선과 큰 학습 추가 비용을 함께 기록한다.
- **두 비용 window:** **3,680 cells**를 완료했다. M/F whole-cell geometric ratio는 fixed-logical **0.9721655972**, CPU-threshold **0.9875402633**였다. G/F는 각각 **0.9992334877**, **1.0096512878**이며, G/M은 두 mode 모두 1보다 컸다. G fixed-logical의 미세한 geometric 개선과 달리 같은 선언 workload의 additive 절약은 **−27,416.10 ns/cell**이었다. 이 gate의 전체 비용 우위와 setup 회수는 입증하지 못했다.
- **게임:** native **506회**는 scored terminal **406회**, censored **99회**, Japanese rule-void **1회**로 구분됐다. 사전 equal-family completion bounds는 search M/F·G/F와 weights M/F에서 양수, search C/F에서 음수였으며 나머지 weights 비교는 0을 포함했다. 이는 작은 유한 panel의 결과 범위다. 외부 **76회** 결과는 **0승·2무·72패·2미확정**이고, 두 미확정은 MoHex 상대 SIGSEGV다.
- **검증:** 강화된 첫 window 분석이 실제 **230개 original gradient archive**를 읽고, 실제 teacher/reference에서 독립적으로 재구성한 입력과 모든 stream·acceptance ledger·source/model identity를 대조했다. 이것은 원본 기록의 결속 검증이며 SGD 재실행이나 성능 보장의 증명은 아니다. [C07][c07]

**현재 결론은 보호된 학습 보정을 실행 가능한 형태로 만들었고, 좁은 패널에서 D의 기본 손실 악화를 부분적으로 완화했다는 것이다.** P/G의 decision-proxy regret는 오히려 소폭 악화됐고 P/D weight games의 completion interval은 0을 포함했다. G gate의 전체 비용 우위, P 학생의 강도 향상, 모집단 강도 보장, 원래 ≥30% neural-evaluation 감소와 비열등성, CTM/CMM/SNN 신경모델 구현은 이 결과만으로 성립하지 않는다. 실제 raw-bound **17 empirical events·5,290 context-qualified components**를 MathHarness에 한 번씩 반영했다. 과학적 결론과 게시·복원 실행 상태는 별도 근거로 관리하며, 최종 실행 상태의 기준은 위의 exact-head receipt다.

## 2. 원래 동기와 drift 경계

역사적 기준은 파일 이름만 확인하지 않고 다음 commit의 본문을 다시 읽어 고정했다.

| 원전 | 보존한 의미 |
|---|---|
| [`7241ad0…:docs/THESIS.md`][thesis] | root 의사결정 손실의 기대 감소를 실제 계산 비용으로 나눈 목적, 그리고 서로 다른 P1–P4의 반증 조건 |
| [`15f3a198…:docs/CONTROLLER_NOTES.md`][controller] | root allocation/stopping과 내부 ordinary PUCT·병렬성 제어의 구별 |
| [`3bcaa435…:thermodynamic-mcts-research-proposal_1.md`][proposal] | 정보론·물리학의 착상을 실제 overhead, 이종 게임, 실패 보존을 갖춘 계산 연구로 옮기는 초기 동기 |

**P1.** exact evaluator payload의 재사용은 이미 계산한 값을 다시 얻는 비용을 줄이는 수단이다. cache-hit 수, gate 예측 정확도 또는 CPU 감소 하나만으로 전체 root-decision 목적이 개선됐다고 판정하지 않는다. decision quality, 학습, 실제 대국 결과를 따로 남긴다.

**P2.** 원래 목표는 Gomoku7 short-budget paired self-play에서 **`nn_evals_per_move`를 30% 이상 줄이면서 사전 고정한 비열등성 margin과 confidence interval을 만족**하는 것이다. 이번 이종 게임 CPU 연구나 censoring completion interval은 그 설계와 다르다. **P2는 unpromoted로 유지한다.**

**P3.** skill에 거의 불변인 macro search signature와 skill에 따라 증가하는 offline VOC-tightness의 결합을 아직 직접 시험하지 않았다. 높은 예산의 reference를 학생 학습·분석에 사용하는 것과, 미래 query 결과를 runtime controller 입력으로 사용하는 것을 구별한다. 후자는 허용하지 않는다.

**P4.** native header, model load, gate, initialization, stopping quantum, tail cost를 실제 범위에서 지불한다. 비용을 timer 밖으로 옮기는 것을 성능 향상으로 보고하지 않는다. CPU threshold는 hard real-time deadline이 아니며, fixed logical work와 CPU-stopped work의 관측량도 분리한다. [DRIFT155][drift]

Origin154 부모 commit은 `25db97642444e38c74facf7eca6fa0ad120a681f`, tree는 `ac347f30e3d0632b56fba4260141ae0c9d446865`다. 이 부모와 원래 게임/default 경로는 보호 대상이다. 당시 Ruff formatting 실패와 pytest skipped는 원래 상태로 보존한다. [SURVEY155][survey]

**전체 CI 성공은 확인되지 않았다.** C06 [run 47455817697][ci06]의 Rust job은 `rustc` SIGILL로 **컴파일 중 실패했고 Rust 테스트는 실행되지 않았다.** 이후 C07 [run 47461196009][ci07]은 컴파일 뒤 실제 테스트에서 **867 passed, 1 failed, 89 ignored**를 기록했다. 실패는 unchanged `mod.rs`의 parallel-policy-halt assertion으로, iterations **974 ≥ 800**이었다. 두 단계의 `src` tree와 `Cargo.lock` bytes는 같지만 이 사실만으로 compiler/cache/ISA 원인이나 assertion 실패의 무해함이 입증되지는 않는다. 두 run 모두 Ruff gate가 실패해 pytest는 skipped였고 real-loop smoke는 성공했다. C07의 Ruff 결과는 723 files would reformat이다. [C06 CI 관측][ci06record]

focused native 40 tests와 아래 연구 전용 검증의 성공은 전체 CI 실패의 해소가 아니다. C10의 정확한 HEAD에 대한 job별 결과와 미실행 job은 게시 후 별도 exact-head receipt에 기록하며, 앞선 실패 이력을 유지한다.

## 3. 열 단계 이론 연구: 유도와 실행 경로

다음 열 단계는 R10 freeze `7f93833a5eeb67b49d01d0ae63e47f48f069380c`를 기준으로 구현에 넘겼다. 기존 수학이나 과거 후보를 새 이름으로 재발견했다고 주장하지 않고, 검색한 Quartz 기록에서의 구체적 추가분을 기록했다. exact-rational 예제와 float64 검산은 유도에 대한 점검이며, 유한 열거에서 일반 정리를 추론하지 않았다. [R01–R10][r10] [novelty record][novelty]

| 단계 | 새로 구체화한 명제·구성 | 이번 소비자와 상태 |
|---|---|---|
| R01 | 거친 feature로 잃는 최적 routing 기회는 `min(조건부 양의 gain 질량, 음의 gain 질량)` | resident feature를 실제로 관측해야 할 이유. `[derived]` → native header |
| R02 | 정보가치 오차 반경을 `E|m−m̂| + K·TV(p,q)`로 제한하며 계수 1의 sharpness witness 제공 | 불확실성을 포함한 outer feature purchase 계산. `[derived]`, 배포된 outer controller는 아님 |
| R03 | 전체 절약 `d·m_O − g − b_F`; 읽기 전용 관측도 이후 CPU 실행을 바꿀 수 있음 | paid forced-bypass Z와 whole-cell accounting. `[derived]` → 실제 control |
| R04 | cold acquisition의 유한 horizon gain `−s+r∑p^j` | 당장 손해인 저장도 미래 재사용으로 회수할 수 있다는 조건부 예. revival의 설계 근거 |
| R05 | ordinal period16 revival의 노출 조건과 강제 선택의 비용 debit | raw/forced/actual admission을 따로 기록. `[implementation-verified]` |
| R06 | 고정 hidden feature 위 affine policy logits의 계산 가능한 softmax 방향 곡률 | 실제 저장 target mass를 사용하는 CE step guard. `[derived]` → `fit155` |
| R07 | hinge 두 envelope의 첫 사건 이전 구간과 CE-safe 구간의 교집합 | post-base checkpoint를 기준으로 한 P 보정. `[implementation-verified]` |
| R08 | 선택된 한 arm의 관측만으로 반대 비용을 식별하려면 positivity가 필요 | deterministic revival을 propensity로 오인하지 않고 별도 paid F/M pairs 수집 |
| R09 | bounded fast/slow demand trace의 정확한 step response | cognition-inspired reserve. 이번 normalized trace를 native에 구현했다고 주장하지 않음 |
| R10 | action fiber별 log-partition 보정으로 class mass를 보존하는 typed residual | 실제 collision witness가 필요한 decoder/model reserve |

R01의 가정은 같은 pre-query 정보 `X`에서 더 정밀한 관측 `Y`가 있을 때의 조건부 기대 절약 \(m_Y=E[C_F-C_M\mid X,Y]\)다. \(A=E[(m_Y)_+\mid X]\), \(B=E[(-m_Y)_+\mid X]\)라 두면 정밀 관측의 최적 값은 \(A\), 거친 정보만 쓰는 정책의 최적 값은 \(\max(A-B,0)\)이므로 차이는 \(\min(A,B)\)다. **양·음의 gain이 같은 feature cell 안에 섞여야 양의 정보가치가 생긴다.** 정보 획득·gate 비용은 이 gross value와 별도로 뺀다. 실제 비용 우위는 그 차감을 포함한 실험으로 판단한다. [R01][r01] [R03][r03]

R04의 \(p\)는 실제 Quartz에서 추정·검증된 보존 확률이 아니라 선언한 두 상태 모형의 가정이다. R05의 “16질의 안에 노출”은 한 session의 **연속된 active-eligible G/C 질의**에만 적용된다. 다른 arm이나 terminal query가 ordinal을 소비하면 흩어진 G/C 부분열에 같은 bound를 붙일 수 없다. 이 제한은 코드 receipt와 이론 모두에 남겼다. [R04][r04] [R05][r05]

## 4. 이론에서 실제 보정 코드까지

### 4.1 모델·loss·비교 대상

각 학생은 256 입력, 32 hidden unit을 갖는 SmallNet이며 policy와 value를 학습한다. F/M/G는 각 teacher의 CE+value MSE, D는 G teacher에 \(0.25\times\) reference action-gap hinge를 더한다. P는 G teacher를 사용하되 매 단계 현재 **P 자신의 가중치**에서 ordinary base SGD를 먼저 수행한다. 그 직후 모델 \(\theta_{B,t}\)가 해당 보정의 유일한 기준이다. 독립적으로 학습되는 G trajectory와 혼동하지 않는다. [NUMERICS155][numerics]

보정은 hidden과 value head를 고정하고 policy head만 바꾼다. train state \(s\)의 legal logit 경로를 \(z_s(t)=z_s+t u_s\), 실제 저장 target을 \(p_s\ge0\), 저장 질량을 \(m_s=\sum_a p_{sa}\)라 둔다. float32로 정규화했던 target도 저장 질량이 정확히 1일 필요는 없다. legal-support CE는

\[
f(t)=\frac1n\sum_s\left[m_s\log\sum_{a\in A_s}e^{z_{sa}+tu_{sa}}-\sum_{a\in A_s}p_{sa}(z_{sa}+tu_{sa})\right]+L_V.
\]

따라서

\[
a=f'(0)=\frac1n\sum_s\left[m_s E_{\pi_s}u_s-p_s\cdot u_s\right],\qquad
f''(t)=\frac1n\sum_s m_s\operatorname{Var}_{\pi_s(t)}(u_s)\le L_u,
\]

\[
L_u=\frac1{4n}\sum_s m_s\left(\max_{a\in A_s}u_{sa}-\min_{a\in A_s}u_{sa}\right)^2.
\]

분산의 range bound를 적분하면 \(f(t)\le f(0)+at+L_ut^2/2\)다. 실제 저장 target을 certification에서만 재정규화하면 다른 loss를 증명하게 되므로 그렇게 하지 않는다. 모든 loss는 natural log의 dimensionless 평균이며 CPU 비용과 더하지 않는다. `[derived]` [R06][r06]

### 4.2 hinge와 공동 하강 구간

reference gap \(b_i=v^*-v_i\), reference-best 집합 \(J\)에 대해 \(h_s(z)=\max_i(b_i+z_i)-\max_{j\in J}z_j\)다. tie가 있으면 오른쪽 방향미분은 각각의 active set에서 \(u\)의 최댓값을 취해 빼야 한다. 임의로 선택한 subgradient와의 내적만으로 대신할 수 없다.

각 envelope의 첫 crossing 시간 중 최솟값을 \(\tau\), 평균 hinge 오른쪽 미분을 \(b\)라 하면 해당 구간에서 \(h(t)=h(0)+bt\)다. 두 envelope의 변화가 서로 상쇄될 수도 있으므로 \(\tau\)를 실제 hinge kink 시간이라고 부르지 않는다. \(a<0\), \(b<0\), \(L_u>0\)일 때 frozen rule은

\[
t=\min\{0.08,\;0.9\tau,\;-a/L_u\}
\]

를 사용한다. 이는 \(\sigma=1/2\)인 CE 감소 조건과 hinge의 affine 구간 안에 든다. 방향 후보는 \(d=-g_H-\beta g_B\), \(\beta=\max(0,0.05-g_B\cdot g_H/\|g_B\|^2)\)로 만들지만, 이 생성 규칙 자체를 공동 하강의 증명으로 삼지 않고 실제 \(a,b,L_u,\tau\)를 따로 계산한다. zero-gradient·nonfinite·invalid segment는 명시적으로 거부한다. `[derived, implementation-verified]` [R07][r07]

### 4.3 float32 실행에서 보장하는 것

원래 loss는 illegal action을 유한 sentinel로 마스킹한다. 따라서 ideal legal-support CE와 computational CE의 차이가 항상 정확한 실수 0인 것은 아니다. illegal action 수 \(k\), sentinel \(L\), legal partition \(Z\)에 대해 차이는 \(m_s\log(1+k e^{L-\log Z})\ge0\)다. underflow로 관측 0이 된 것을 exact-real 동일성으로 주장하지 않는다. [C06][c06]

실제 코드는 후보를 float32로 직렬화하고 다시 로드한 뒤, **같은 training batch의 원래 loss**로 base와 hinge가 모두 \(\theta_{B,t}\)보다 증가하지 않는지 검사한다. baseline과 후보 양쪽에서 sentinel이 legal/best maximum을 대신하지 않는지, hidden/value가 변하지 않았는지, serialization과 전체 parameter identity가 맞는지도 확인한다. 거부·예외에서는 모든 \(\theta_{B,t}\) parameter 바이트를 되돌린다. heldout data는 이 acceptance에 들어가지 않는다.

따라서 보장 범위는 **“해당 P 단계의 post-base 모델에 대한, 지정 train batch와 실제 computational loss의 비증가”**다. 이것으로 최종 P가 독립 G보다 항상 좋다거나, 일반화·게임 강도·true action regret가 개선된다는 결론은 나오지 않는다. 실제 128회의 float32 base-increase 거부는 이 구분이 실질적이라는 증거다. [implementation review][fitreview] [C07][c07]

## 5. 메타컨트롤러와 기억: 이번에 실제로 구현한 범위

native 경로는 model을 한 번 읽고, `initialize153`보다 앞서 borrowed resident metadata를 관측한다. **12개 pre-query feature → 113-parameter 12→8→1 tanh f64 gate → raw/forced/actual admission**의 연결을 구현했다. G와 C는 같은 유료 구조를 사용하지만 C는 resident feature indices 4–11을 0으로 만든 별도 학습 control이다. Z는 header와 gate를 지불한 뒤 fresh를 강제로 선택한다. F/M은 각각 bare fresh/always-memory다. [C02][c02] [native implementation][nativeimpl]

header는 payload·recency·tier·eligibility를 바꾸지 않고, 현재 query의 미래 hit/gain을 입력으로 삼지 않는다. 그럼에도 CPU cache·branch prediction·scheduler 상태는 바뀔 수 있으므로 read-only가 물리적 무영향을 뜻하지 않는다. paid Z의 전체 비용으로 이 차이를 노출하고, header/gate nested timer를 whole-process CPU에 다시 더하지 않는다.

보관된 exact evaluator payload는 완전한 history/config/evaluator/action-support identity가 맞을 때 다시 사용할 수 있다. **live search의 N/W/M2는 새로 시작한다.** controller의 query ordinal과 resident store는 별도 상태이며, period16 revival은 gate가 즉시 거절한 memory 경로에도 유료 노출 기회를 준다. 보관된 계산 결과의 재호출과 재탐색 연결은 구현했지만, 한 번도 평가하지 않은 pruned node의 값을 만들어 내거나 서로 다른 역사·evaluator epoch의 통계를 합치는 일반 graph merging을 구현한 것은 아니다. 그런 확장은 별도의 identity·admissibility 계약과 증거가 필요하다. [DRIFT155][drift] [R05][r05]

이는 transposition table의 중복 계산 감소와 모순되지 않는다. 장기적으로 보존할 수 있는 정확한 payload와 현재 탐색에서 새로 축적해야 하는 통계의 유효기간을 나누고, 필요할 때 전자를 다시 불러와 후자의 탐색을 계속하는 구조다. 어느 revival이 미래 비용을 회수했는지는 전체 lifecycle 측정으로 판단해야 한다.

## 6. 실제 학습과 비용 결과

### 6.1 패널과 계수의 의미

six families는 tictactoe, chess, go, gomoku, connect4, hex이며 native lane은 23개다. lane마다 rule-only nonterminal root 50개를 train32/calibration8/test8/play2로 분리했다. 보존된 Origin152–154의 full-history/config, encoded feature 및 사용 가능한 semantic key를 제외했다. 이 제외는 모든 symmetry orbit이나 모든 trajectory prefix의 disjointness 증명이 아니다. 공통 search evaluator는 실제 Origin154 F(seed1545101), epoch 변경 fixture는 같은 seed의 D이며 23쌍 모두 서로 다른 실제 가중치로 확인됐다. [NUMERICS155][numerics] [SURVEY155][survey]

gate는 **3,680개의 paired acquisition**을 모두 기록했고, 그중 **3,676 active pairs**를 학습 입력으로 사용했다. 나머지 4개는 nonterminal root의 첫 child가 terminal인 control로, 비용과 결과를 남기고 존재하지 않는 header/label을 만들지 않았다. G/C는 같은 초기값과 512 Adam updates를 사용했다. 두 arm의 독립 실행은 같은 논리적 warmup instruction을 공유해도 hardware/cache/CPU stopping의 완전히 동일한 잠재상태를 보장하지 않는다. label은 최종 native operation CPU 차이이며, full-process 비용 효과는 별도 cost window에서 본다. [INPUT_AMENDMENT155][amendment] [C07][c07]

학생 reference는 128 logical search target이다. true-Q 오차 bound가 없는 상태에서 이를 참값으로 부르지 않는다. unvisited action q를 reference root value로 채우는 규칙과 legal coverage를 함께 고정했다. 실제 learning-pair 기록의 reference visited fraction은 **0.14322375140431062–1**, 즉 약 **14.32%–100%**였다. 다섯 비교 모두 관측한 `alias_floor`의 최댓값은 **0**이었다. 따라서 이번 패널은 positive feature/action collision이나 R10 alias-bound의 효용을 실증하지 않았다. 실제 native game의 기록된 train/calibration/test overlap은 일곱 비교 모두 **0건**이었다. 이 검사는 저장된 matching-key 범위의 결과이며 모든 symmetry·trajectory prefix의 독립성을 뜻하지 않는다. [detailed evidence projection][finaldetails] [diagnostic projection][finaldiagnostics]

### 6.2 heldout common-reference base loss

아래 값은 lane→family→동일 six-family 가중으로 집계한 기술통계다. “A/B improvement”는 B의 CE+MSE에서 A의 CE+MSE를 뺀 값이다. 두 seed, lane별 8개 test root의 작은 유한 패널이므로 confidence interval이나 보편적인 architecture 우위로 해석하지 않는다.

| 비교 | heldout CE+MSE 개선량 | hinge 개선량 | proxy-regret 개선량 |
|---|---:|---:|---:|
| M/F | +0.012269915640354156 | +0.14709668698875855 | −0.0005304829642696575 |
| G/F | +0.013446791966756185 | +0.06302984762005508 | −0.0000890995077547767 |
| D/G | −0.014001753926277161 | +0.686076304075929 | +0.019226205524201057 |
| P/G | +0.002742140491803487 | +0.036203257770588 | −0.00012822929451019167 |
| P/D | +0.01674389441808065 | −0.649873046305341 | −0.019354434818711252 |

D는 hinge와 reference decision proxy를 낮추면서 base loss를 악화시켰다. P는 G보다 base와 hinge가 작지만 proxy는 소폭 나쁘며, D에 비해서는 base loss를 회복하는 대신 auxiliary 지표의 개선을 상당 부분 잃는다. 따라서 “모든 목적의 trade-off를 제거했다”거나 “보호 보정이 더 나은 실제 수를 학습했다”는 결론은 성립하지 않는다. reference proxy의 개선은 true-Q regret 개선도 아니다. [final results projection][finalprojection]

P/G와 P/D는 두 개의 독립 성공 실험이 아니다. 같은 모델과 baseline을 공유하며, 사전 고정 credit map은 P/G learning에만 해당 증가분을 배정한다. hinge/proxy 개선을 다시 별도 training credit으로 더하지 않는다. [C07][c07] [NUMERICS155][numerics]

| arm | 46 fits의 집계 `train_cpu_ns` | CPU s |
|---|---:|---:|
| F | 10,694,806,707 | 10.694806707 |
| M | 9,728,603,299 | 9.728603299 |
| G | 9,810,587,740 | 9.810587740 |
| D | 9,830,730,728 | 9.830730728 |
| P | 55,392,632,724 | 55.392632724 |

같은 필드의 P/G 비율은 **5.646209400702022**다. 이 값은 fit receipt가 정의한 training CPU로, `RESULTS155.json`의 `training.training_cpu_ns_by_arm`에 결속돼 있다. 실제 recording·compression·readback 범위를 포함하므로 순수 optimizer 산술 비용으로 해석하지 않는다. 전체 연구 준비·gate acquisition·추론·대국·게시·복원 비용이나 wall time으로 대체하지 않는다. 원격 재측정 없이 실제 결과 projection의 값을 사용했다. [detailed evidence projection][finaldetails]

### 6.3 두 full-cost window의 실제 결과

한 window는 23 lanes × 4 contexts × 2 caps × 2 resource modes × 5 arms = **1,840 cells**이며 두 window, **3,680 cells**를 완료했다. ordinary cell은 두 질의, repeat8은 여덟 질의이며 startup/warmup/close와 선언한 client CPU까지 포함한다. 각 window는 controlled workload를 겹치지 않고 직렬 실행하도록 사전 고정했다. 같은 root를 재사용하는 두 window는 독립 root 표본이 아니다.

| 비용 비교 | window0 fixed-logical whole-cell CPU geometric ratio | window0 CPU-threshold ratio |
|---|---:|---:|
| M/F | 0.9782157759266522 | 0.998260691535264 |
| G/F | 0.9943251010517417 | 1.0111916100637983 |
| C/F | 0.9868322374492011 | 0.9989540610200115 |

비율이 1보다 작으면 정해진 equal-family log-ratio 집계에서 첫 arm의 비용이 낮다. 첫 window의 G는 두 resource mode 모두에서 M과 C보다 낮은 비용을 확립하지 못했다. CPU-threshold에서는 실현한 탐색량도 달라질 수 있다. [C07][c07]

| 비교 | window1 fixed-logical | pooled fixed-logical | window1 CPU-threshold | pooled CPU-threshold |
|---|---:|---:|---:|---:|
| M/F | 0.9661528382 | 0.9721655972 | 0.9769349629 | 0.9875402633 |
| G/F | 1.0041661040 | 0.9992334877 | 1.0081133118 | 1.0096512878 |
| C/F | 0.9984136957 | 0.9926060756 | 1.0227448768 | 1.0107794755 |
| Z/F | 1.0113947080 | 1.0087659377 | 1.0215364161 | 1.0212303393 |
| G/M | 1.0393449818 | 1.0278428804 | 1.0319144571 | 1.0223899980 |
| G/C | 1.0057615479 | 1.0066767797 | 0.9856938272 | 0.9988838439 |

단순 M이 이번 panel의 G보다 낮은 전체 비용을 보였고, G/C의 CPU-threshold 결과는 두 window 사이에서 방향이 달랐다. G fixed-logical의 pooled ratio 0.9992334877은 약 0.07665%의 geometric 차이지만, additive 평균 절약은 **−27,416.095572916664 ns/cell**이다. 즉 같은 보고서 안에서 비율 평균과 비용 차이 평균의 부호가 다를 수 있다. relative macro score를 총 CPU 회수의 근거로 바꾸지 않는다. [final results projection][finalprojection]

| gate·resource | 선언 workload의 additive 절약 ns/cell | 관측 setup CPU s | setup 회수에 관해 말할 수 있는 것 |
|---|---:|---:|---|
| G, fixed-logical | −27,416.095572916664 | 474.825298665 | 이 plug-in 평균을 유지하는 workload에서 양의 setup을 회수하지 못함 |
| G, CPU-threshold | −436,209.4760416667 | 474.825298665 | 같은 제한 아래 회수하지 못함 |
| C, fixed-logical | +215,954.6296875 | 474.065196987 | 관측 setup만 넘기려 해도 최소 **2,195,208 cells** 필요 |
| C, CPU-threshold | −628,179.028125 | 474.065196987 | 이 plug-in 평균을 유지하는 workload에서 회수하지 못함 |

setup은 공통 acquisition을 해당 gate의 standalone 시나리오에 한 번 전부 청구한 값이다. coordinator CPU에 pair-client CPU가 이미 포함되므로 native child CPU만 따로 더하고 client를 중복 청구하지 않는다. 관측하지 못한 driver imports·초기 preparation·완전한 deployment engineering 비용은 0으로 놓지 않는다. 따라서 C의 2,195,208은 미래 절약이 이 평균대로 유지된다는 조건 아래에서도 **실제 필요 horizon의 하한**이며 충분한 상환 보장이 아니다. upper-bound gain은 C fixed-logical조차 1,000,000 cells에서 음수다. [final results projection][finalprojection]

전체 비용 비교는 **4,416 paired contrasts**이며, 그중 fixed-logical **2,208 equality checks**에서 비교한 arm의 policy/value/action이 일치했다. CPU-threshold에서는 같은 threshold를 주어도 실현된 전체 CPU가 같지 않다. 12,880 queries에서 stop reason은 CPU-exhausted 3,914, root-minimum 2,521, logical-safety-cap 6,445였고 최대 threshold overrun은 **6,179,593 ns**, 기록된 post-stop CPU 합계는 **8,167,375,389 ns**였다. hard deadline 충족이나 equal-realized-CPU strength로 해석하지 않는다. [diagnostic projection][finaldiagnostics]

기록된 nested timer 합계는 gate loading **194,522,844 ns**, header **86,568,467 ns**, inference **20,940,525 ns**다. 이미 whole-cell CPU에 포함된 값이므로 다시 더하지 않는다. 이 항목만으로 G/M 전체 차이의 원인을 분리하지도 않는다. G/C의 learned admission fraction은 각각 **0.6409161491 / 0.9782608696**였고, 별도로 revival이 376번 선택됐다. 5,152개의 nonconstant input에 대한 fixed-gate 안정 반경의 최솟값은 **8.087427703554408×10⁻⁶**이었다. 이는 고정 가중치·exact-real Lipschitz 조건 아래의 input perturbation 진단이며 prediction error나 float 반올림 bound가 아니다.

window1 실행은 exit0, wall **111.531605 s**였고 최종 전체 분석은 exit0, wall **142.268572 s**였다. wall은 위 CPU 지표의 대체값이나 추가 절약량이 아니다. 비용 표와 원시 cell digest map은 최종 RESULTS SHA에 결속됐으며, 보고 과정에서 새 측정·재학습·사후 gate 변경을 수행하지 않았다.

![Origin155 비용, 학습, 유한 패널 completion bounds](PERFORMANCE155.svg)

## 7. 이종 게임과 엔진 결과

### 7.1 native 506회와 completion interval

fixed evaluator의 search 비교 M/F·G/F·C/F는 양쪽 색으로 **138 starts**, 실제 학습 가중치의 M/F·G/F·D/G·P/D 비교는 두 seed와 양쪽 색으로 **368 starts**다. 합계 506이다. 모든 lane에서 실제 native rule engine과 trainable evaluator 경로를 사용했다. 각 lane의 frozen play[0] opening 하나를 공유하며 play[1]은 reserve다. 이는 충분한 opening 다양성을 가진 strength benchmark가 아니다.

미완료 결과는 draw로 채우지 않는다. 예정된 eligible 분모 \(n\)에 대해 terminal \(W,D,L\), 미확정 \(U\)이면

\[
\left[\frac{W-L-U}{n},\;\frac{W-L+U}{n}\right]
\]

을 completion interval로 보고한다. 이는 알려지지 않은 유한 panel 결과를 \([-1,1]\)에서 채웠을 때의 **식별 구간**이며 통계적 confidence interval이 아니다. equal-family bound도 이 의미를 유지한다. byte-identical 학생은 사전 규칙에 따라 strength credit에서 제외하는 alias null control이며, 실제 게임 결과를 임의로 0으로 만드는 근거가 아니다. [NUMERICS155][numerics]

모든 비교에서 alias null control은 **0**, eligible 분모는 예정 starts와 같았다. 다음 U는 unresolved outcome 수이며, search M/F의 U=5는 censor4+void1이고 나머지 U는 모두 censor다. scored terminal 합계는 **205W/10D/191L=406**, censor99+void1을 포함한 전체는 506이다. native error로 분류된 추가 행은 없다. [detailed evidence projection][finaldetails]

| native 비교 | eligible n | W / D / L / U | 전체 게임 수로 가중한 completion interval | 사전 equal-family completion interval |
|---|---:|---|---|---|
| search M/F | 46 | 19 / 0 / 22 / 5 | [−0.173913, +0.043478] | **[+0.012500, +0.162500]** |
| search G/F | 46 | 23 / 0 / 19 / 4 | [0, +0.173913] | **[+0.154167, +0.354167]** |
| search C/F | 46 | 22 / 0 / 19 / 5 | [−0.043478, +0.173913] | **[−0.375000, −0.225000]** |
| weights M/F | 92 | 45 / 1 / 25 / 21 | [−0.010870, +0.445652] | **[+0.175000, +0.383333]** |
| weights G/F | 92 | 35 / 2 / 35 / 20 | [−0.217391, +0.217391] | [−0.081250, +0.152083] |
| weights D/G | 92 | 33 / 3 / 34 / 22 | [−0.250000, +0.228261] | [−0.200000, +0.050000] |
| weights P/D | 92 | 28 / 4 / 37 / 23 | [−0.347826, +0.152174] | [−0.077083, +0.214583] |

각 family에 같은 비중을 주는 기준은 사전 고정했다. 따라서 game-count-weighted 범위와 macro 범위는 서로 다른 대상이며 부호가 달라도 계산 오류가 아니다. 예를 들어 search C/F는 Go와 Gomoku에서 상대적으로 좋았지만 connect4와 hex에서 모두 패해 equal-family 범위가 음수다. search M/F는 전체 count 관점에서는 음·양을 모두 허용하지만 같은 family 비중에서는 양수다. 이를 사후에 유리한 집계로 바꾼 결과로 표현하지 않는다.

| family | search 비교당 n | M/F 범위 | G/F 범위 | C/F 범위 |
|---|---:|---|---|---|
| chess | 4 | [−0.5, 0] | [0, 1] | [−0.5, 0] |
| connect4 | 2 | [1, 1] | [1, 1] | [−1, −1] |
| go | 20 | [−0.3, 0.1] | [−0.2, 0] | [0, 0.4] |
| gomoku | 16 | [−0.125, −0.125] | [0.125, 0.125] | [0.25, 0.25] |
| hex | 2 | [0, 0] | [0, 0] | [−1, −1] |
| tictactoe | 2 | [0, 0] | [0, 0] | [0, 0] |

| family | weights 비교당 n | M/F 범위 | G/F 범위 | D/G 범위 | P/D 범위 |
|---|---:|---|---|---|---|
| chess | 8 | [0.125, 0.375] | [−0.5, 0] | [−0.5, 0] | [−0.375, 0.375] |
| connect4 | 4 | [0, 0] | [0, 0] | [−0.5, −0.5] | [0.5, 0.5] |
| go | 40 | [−0.45, 0.55] | [−0.3, 0.6] | [−0.45, 0.55] | [−0.65, 0.35] |
| gomoku | 32 | [0.375, 0.375] | [−0.1875, −0.1875] | [0, 0] | [−0.1875, −0.1875] |
| hex | 4 | [0.5, 0.5] | [0.5, 0.5] | [0, 0] | [0.5, 0.5] |
| tictactoe | 4 | [0.5, 0.5] | [0, 0] | [0.25, 0.25] | [−0.25, −0.25] |

양의 macro completion lower bound는 **이 고정 패널에서 모든 unresolved score를 선언 범위 안에 채워도 해당 family-weighted 점수가 양수**라는 뜻이다. family별 opening과 게임 수가 작고 root/model을 공유하므로, 미래 opening 모집단의 우위나 statistical significance를 뜻하지 않는다. 강도 credit은 이 제한된 유한-panel 범위에 따라 적용했다. P/D의 경우 하한과 상한이 모두 부호를 허용하므로 strength credit은 0이며, 이것이 P의 열등성이나 동등성 증명도 아니다.

Japanese Go9의 1건은 최종 native step에서 `cycle_terminal=true`, `japanese_cycle_void=true`가 된 **rule-terminal void**다. protocol 요청/응답 258쌍이 모두 성공했고 native exit0, empty stderr였다. 마지막 상태는 8-action recurrence로 board와 side-to-move가 일치하지만 full history와 capture count는 달랐다. 현재 상속된 rule policy에 따른 일관성을 확인한 것이며, 공식 Japanese rules 전체의 독립 심사를 수행한 것은 아니다. raw scalar 0.0을 scored draw로 넣지 않으며, move cap 근처에서 발생했다는 이유로 censor로 바꾸지도 않는다. [native void triage][void]

### 7.2 등록된 모든 호환 외부 경로

“모든 엔진”의 실제 범위는 등록된 engine/model 디렉터리와 확인된 실행 경로다. 장치 전체의 임의 executable을 전수 조사했다는 뜻은 아니다. 15 named inputs, 230 immutable asset objects, 35 runtime files의 바이트를 재검증한 뒤, **8 routes·19 route/lane 조합·18 distinct native lanes**를 사용했다. ISA/model variant와 Rapfi 파생 경로를 독립 codebase로 세지 않는다. [SURVEY155][survey]

| route | matching lanes | starts | 사용한 계산 |
|---|---|---:|---|
| Stockfish | chess, chess960 | 8 | 512 nodes, 1 thread; Chess960 option |
| GNU Go | go5_cn, go9/13/19_cn 및 _jp | 28 | level1; 고정 rules/komi/seed |
| Rapfi search | gomoku9, gomoku15_free/std/renju, rapfi15 | 20 | 100 ms, 1 thread, 맞는 rule code |
| Pons | gravity_connect4 | 4 | 보존된 solver/book route |
| OpenSpiel | tictactoe | 4 | decision/referee route |
| MoHex | hex5 | 4 | max_games128, max_time1 s, 1 thread, pre-search/root-data off |
| NN7_X1_policy | gomoku7 | 4 | 실제 policy inference; 상대 tree searches는 0 |
| Rapfi_NNUE_policy | rapfi15 | 4 | 실제 NNUE policy inference; 상대 tree searches는 0 |

외부 합계는 **0W/2D/72L/2U**다. 상대별 budget·algorithm이 서로 다르므로 equal-compute 성능이나 Elo로 바꾸지 않는다. 외부 absolute score는 사전 credit map의 추가 성능 증가분이 아니다. 외부 경로는 공통 Origin154 evaluator를 쓰는 native F/G search를 비교하며, 새로 학습한 P 학생의 strength 평가와 구별한다. [EXTERNAL_DESIGN155][external] [C07][c07]

두 U는 MoHex GTP prefix `[5,13,16]` 이후 `genmove white`에서 발생한 **상대 SIGSEGV**다. native는 exit0였고, terminal 승패를 만들거나 Quartz의 승리로 돌리지 않았다. Origin154의 수정된 prefix probe가 통과했다는 과거 결과도 전체 MoHex 안정성의 보장이 아니었음이 드러났다. `[unresolved]` 정확한 engine 원인 규명·수정·재현 regression은 다음 별도 작업이다.

Korean Go9/13/19와 Omok/Caro는 현재 matching external rule contract가 없어 `[blocked]`다. Japanese Go나 Rapfi의 다른 규칙으로 대체하지 않는다. native Gomoku7은 win4이고 사용 가능한 Rapfi search는 win5이므로, 이 lane에는 matching NN7 route를 사용했다. 현재 external cover가 없는 다섯 lane도 native 학습·탐색 연구에서는 유지한다.

## 8. 원본 gradient와 분석 하네스의 실제 강화

모든 primary gradient는 update 직전에 원본을 저장했다. 실제 **230 archives·66,240 named primary step tensors**와 P의 base/hinge/direction stream을 lossless NPZ에 넣고, 이름·shape·dtype·steps·raw-byte SHA·source/input/optimizer/model provenance를 남겼다. 추가 head gradient 호출은 **4,416회**였고, primary optimizer updates 11,040회와 구별했다. 학습 후 다시 계산한 gradient를 원본이라고 제시하지 않는다.

검증한 raw array payload는 **1,816,943,616 bytes**다. 이는 frozen float gradient tensor 예산 **1,816,802,304 bytes**와 int64 step-index **141,312 bytes**의 합이다. index 차이는 \(8[230\times48+3\times46\times48]=141,312\)로 재계산된다. float tensor payload는 사전 예산과 일치하고, 나머지는 원본 step-index 배열이다. [detailed evidence projection][finaldetails]

독립 검토는 두 가지 실제 연결 약점을 찾아 수정했다.

1. **A1 — archive와 실행 의미:** 기존 검사는 primary의 48-step coverage만 강하게 대조했다. 새 `reconcile_fit155`는 실제 teacher/reference에서 재구성한 tensor·best/legal mask·proxy identity, 실제 archive/ledger/model file, frozen source와 연결하고 모든 P stream 및 호출 수를 대조한다. early rejection에서는 direction이 없을 수 있고, 비유한 direction을 계산한 뒤 거부한 경우에는 그 원본을 남겨야 한다. 무조건 모든 stream이 48개라고 요구하지 않는다.
2. **A2 — credit와 원시 관측:** 기존 credit builder가 신뢰하던 derived aggregate를 raw bound pair records에서 다시 계산하고 exact planned population을 확인한다. macro나 개별 log ratio 변조, learning seed 중복이 이전 코드에서는 통과하고 수정 코드에서는 거부되는 regression을 보존했다. 비용·learning·strength scoring formula나 과학 실험 조건은 바꾸지 않았다. [analysis review closure][analysisreview]

검증 근거는 native **40 scoped tests**, 비영 gate의 wire-query **7 fixtures**와 Python/Torch parity, fit **22 focused tests**, reconciler **14 tests**, independent credit regression **4 tests**다. 이는 서로 다른 검증 범위이며 추가 과학 실험 수로 더하지 않는다. fit 검토에서 발견한 candidate-side sentinel 지배, nonfinite strict-JSON 실패, byte identity와 numerical equality 구별도 실제 regression과 실패 기록을 남겼다. [C05][c05] [fit verification][fitverification] [reconciliation verification][reconcileverification]

C07의 강화된 실제 분석에 이어, 최종 `analysis_all`은 **exit0**, wall **142.268572 s**로 종료했다. 원본 230 archive의 모든 reconciliation status는 `reconciled`였고 P local nonincrease violation은 0이었다. 별도 closing diagnostics 실행은 exit0, wall **10.826718 s**였다. 이 wall times를 학습·추론 CPU 성능으로 해석하지 않으며, source review·원본 readback·최종 restored-runtime 실행은 서로 다른 근거다. [detailed evidence projection][finaldetails]

| 실제 결속 대상 | SHA256 |
|---|---|
| frozen `PLAN155.json` | `313c7eff0e29ed0f8632cfbcfa1bb9d0a2e8726364944fb4367a95e6e749825f` |
| 최종 `RESULTS155.json` | `8d5bdd229507c751a0b8651dfa2f21eca25eb866ebb130687659ed6bbdb85041` |
| `CREDIT_PLAN155.json` | `43d4d407a6a5b2158ec49f4ede933c41a15e2fab3b526542ff69c487ee0cffae` |
| `CREDIT_RECEIPT155.json` | `0e71c8ba54eaf1582ae5e7d48c58abdd219a10f1ed176aa311e9403b0bf1c08e` |
| C08 credit 이후 `MATHHARNESS155.json` | `3281f4f2b27370432970e77ca1b5e3765737ef8d7c01f995334e9bcaab1fe35b` |

C09의 추가 독립 대조는 **4,764 files·3,027,576,871 bytes**를 읽어 3,680 cost cells, 4,416 pairs, 230 fits와 230 learning contrasts, 506 native games, 17 empirical proposals와 5,290 context-qualified components를 다시 계산했다. sequential priority update·clipping·context identity·정규화도 대조했고, 그 범위에서 불일치가 없었다. 실행은 exit0, wall **26.49 s**였다. study module import, native/fit/game 재실행, credit 재적용, gradient NPZ 재독출은 하지 않았다. 외부 엔진 결과·setup amortization·CAS 복원·CI는 이 독립 검토의 범위 밖이다. [C09 독립 검토][c09review]

raw receipt별 file digest는 bound RESULTS/credit record의 원래 map을 유지한다. 위 hash는 결과 내용의 identity이며 그것만으로 과학 명제를 증명하는 것은 아니다. C09의 독립 대조와 아래 실제 backup-only 복원은 서로 다른 검증이다.

## 9. mutation, MathHarness, 인지·신경과학 대응

### 9.1 과거 실패에서 살린 구성요소

보존한 모집단은 **1,051 contextual records**다. 이는 1,051 독립 실험 또는 모든 whole algorithm의 재실행이 아니다. 원본 namespace·context·payload hash·실패 상태를 유지하고 각 context에 typed component mutation proposal을 연결했다. 791 retained payload identity도 검증했다. 이 중 numeric prior literal만 있는 기록은 실행 가능한 알고리즘으로 격상하지 않고, unresolved reference도 unresolved로 남긴다. [SURVEY155][survey] [mutation catalog][mutationcatalog]

이번에 실제 consumer를 가진 재사용은 exact identity, fresh live statistics, causal resident observation, paid bypass/blind control, ordinal revival, 그리고 D의 hinge 정보를 P의 보호 보정으로 옮긴 경로다. 다른 proof·entropy·symmetry transport·새 model·adaptive retention은 reserve다. “실패한 전체 알고리즘이 성공했다”는 표현을 피하고 **어떤 부분을 어떤 계약으로 바꾸었는지**를 기준으로 남긴다.

코딩 단계의 새 후보도 C01 resource-conditioned estimand, C02 evaluator identity/observation provenance 분리, C03 blind paid ablation, C04 gradient transaction, C05 fixed-gate sensitivity, C06 finite-mask objective discrepancy, C07 orthogonal gradient energy로 이어졌다. C08은 실제 관측 feature-pair sensitivity와 두-window 결과·credit 적용까지 실행했다. 후보의 신규성은 검색한 Quartz 기록에 대해 한정하며, 알려진 일반 수학을 문헌 전체에서 처음 발견했다는 뜻이 아니다.

**C09의 witnessed shared-outcome bound.** 동일한 결과 변수라는 witness가 있는 항만 한 변수로 묶는다. 동일 orientation을 확인한 각 class의 계수를 합쳐 \(c_k\), 일관된 구간들의 교집합을 \([L_k,U_k]\)라 하면, 선형 contrast의 sharp box bounds는

\[
\left[\sum_k\min(c_kL_k,c_kU_k),\;\sum_k\max(c_kL_k,c_kU_k)\right]
\]

이다. 각 독립 box coordinate에서 선형 함수의 극값이 끝점에 있기 때문이다. 동일 결과 변수가 아닌 두 경기를 같은 opponent나 model이라는 이유로 묶을 수는 없다. 실제 closing diagnostic은 두 window의 **736개 shared-F raw trial identity**에서 \((F-G)-(F-C)=C-G\)를 확인했고, F를 구간으로 가려도 그 변수가 상쇄되는 예를 실행했다. 서로 다른 게임 outcome은 합치지 않았고 새 timing/strength credit도 주지 않았다. `[derived, diagnostic implementation-verified]` [C09][c09]

**C10의 setup 포함 payback bound.** 선언한 workload mixture \(p\)와 complete-cell saving \(d_j\)에서 \(\delta=p\cdot d\), 전체 one-time setup을 \(K\)라 두면 \(B_N=N\delta-K\)다. 겹치지 않는 관측 구간만 합친 \(K_{obs}\le K\)를 사용하면 \(B_N\le N\delta-K_{obs}\). 따라서 이 upper bound가 음수인 구간은 회수가 불가능하지만, 양수라는 사실만으로 누락 setup까지 포함한 회수를 보장하지 못한다. §6.3은 이 조건부 식에 실제 값을 대입한 진단이다. 계산을 시작한 뒤 얻은 평가 결과로 새 deployment mixture를 유리하게 바꾸지 않았다. `[derived, observed plug-in diagnostic]` [C10][c10]

### 9.2 가중치의 뜻과 단계별 상태

MathHarness는 부모의 empirical priority를 보존하고 lineage의 0.25 계수는 heuristic prior로 명시했다. 현재 candidate log priority \(q_i\)에 대해

\[
w_i=0.2/N+0.8\frac{e^{q_i}}{\sum_j e^{q_j}}
\]

로 최소 탐색 비중을 남긴다. 새 evidence의 score는 cost의 negative macro log2 ratio, learning의 heldout base improvement, strength의 completion interval이 한쪽 부호를 확정할 때만 그 가까운 endpoint를 사용하며 각각 \([-1,1]\)로 clip한다. 이것은 다음 탐색의 배분 규칙이며 posterior probability나 인과 효과 추정치가 아니다. [NUMERICS155][numerics]

사전 map은 **6 cost + 4 learning + 7 strength = 17 increments**, **5,290 context-qualified components**다. 같은 semantic raw trial의 같은 context 중복 credit은 금지한다. shared baseline·반복 window·여러 diagnostic은 의존성을 유지하며, stage artifact·검증 통과·외부 absolute opponent score·같은 hinge/proxy 효과에 추가 credit을 주지 않는다. N155-C07로 가는 D/G score도 사전 고정한 composite route allocation이지 선택-gradient 진단 하나의 분리된 causal effect가 아니다.

실제 `CREDIT_RECEIPT155.json`은 **17 empirical events·5,290 context-locked components**, status `implementation_verified`를 기록했다. 17개 event 모두 `reused_exact_credit=false`였다. C01에 5개, C02에 5개, C03에 3개, C07과 R07에 각 2개가 적용됐다. 5,290은 context-qualified 원시 참조의 수이며 독립 관측 수가 아니다. 같은 측정에서 나온 cost·learning·strength도 여전히 의존한다.

credit 직전 harness SHA는 `cec959cff77550c4fa762e65f777cc7b820481313e379b72af7f03fb594e0596`, 직후는 `3281f4f2b27370432970e77ca1b5e3765737ef8d7c01f995334e9bcaab1fe35b`다. 아래는 **C08의 18-candidate 중간 snapshot**이며 q는 log priority다. C09/C10을 추가하면 분모와 uniform floor가 바뀌어 proposal weight는 재정규화된다. 이 표를 최종 20-candidate weight로 부르지 않는다.

| candidate | 실제 신규 events | lineage 초기 q | C08 credit 이후 q | C08 proposal weight % |
|---|---:|---:|---:|---:|
| N155-R01 | 0 | 0.000000000 | 0.000000000 | 5.482973 |
| N155-R02 | 0 | 0.000000000 | 0.000000000 | 5.482973 |
| N155-R03 | 0 | 0.015457480 | 0.015457480 | 5.551076 |
| N155-R04 | 0 | 0.012537007 | 0.012537007 | 5.538128 |
| N155-R05 | 0 | 0.012537007 | 0.012537007 | 5.538128 |
| N155-R06 | 0 | -0.007662538 | -0.007662538 | 5.449601 |
| N155-R07 | 2 | 0.000000000 | 0.002742140 | 5.494978 |
| N155-R08 | 0 | 0.005840945 | 0.005840945 | 5.508583 |
| N155-R09 | 0 | 0.000000000 | 0.000000000 | 5.482973 |
| N155-R10 | 0 | 0.000000000 | 0.000000000 | 5.482973 |
| N155-C01 | 5 | 0.000692726 | 0.259277181 | 6.777013 |
| N155-C02 | 5 | 0.005840945 | 0.160703569 | 6.245149 |
| N155-C03 | 3 | 0.005840945 | -0.223920520 | 4.605884 |
| N155-C04 | 0 | 0.000000000 | 0.000000000 | 5.482973 |
| N155-C05 | 0 | 0.005840945 | 0.005840945 | 5.508583 |
| N155-C06 | 0 | 0.000000000 | 0.000000000 | 5.482973 |
| N155-C07 | 2 | -0.007662538 | -0.021664292 | 5.389278 |
| N155-C08 | 0 | 0.002920472 | 0.002920472 | 5.495759 |

표의 q와 weight는 반올림했고 exact 값은 bound receipt에 있다. 이벤트가 0인 후보의 비영 q는 lineage heuristic일 수 있으며 이번 실험에서 입증된 효과를 뜻하지 않는다. 가장 큰 증가를 받은 C01/M 경로는 낮은 측정 비용과 유한-panel learning/strength 신호를 함께 가졌고, C03/C 경로는 fixed-logical의 작은 비용 이득에도 negative search-strength bound 때문에 순 priority가 감소했다. P를 받는 R07은 작은 heldout base 개선만 얻었고 P/D strength credit은 0이었다. 추가 진단의 유용성 자체에는 performance increment를 주지 않았다. [detailed evidence projection][finaldetails]

**C10 등록 후 최종 20-candidate 상태.** C09 등록 후 harness SHA는 `cad55cdf7026d13af0c5bf66305fde9be4f25968996bead08f06ffc2b8eccbc0`, C10 등록 후는 `d193d38583cb383dd9c4779d2c928a29f9e86e51d07dcfd13ebad71d79378938`다. 기존 **17 empirical events·5,290 context-qualified components와 이전 후보의 q는 정확히 유지**됐다. C09/C10에는 새 empirical credit을 주지 않았으며, 후보 두 개를 추가한 정규화만 반영했다. [최종 harness projection][finalharness]

| candidate | 이번 cycle empirical events | 최종 q | 최종 proposal weight % |
|---|---:|---:|---:|
| N155-R01 | 0 | 0.000000000 | 4.941112 |
| N155-R02 | 0 | 0.000000000 | 4.941112 |
| N155-R03 | 0 | 0.015457480 | 5.002505 |
| N155-R04 | 0 | 0.012537007 | 4.990833 |
| N155-R05 | 0 | 0.012537007 | 4.990833 |
| N155-R06 | 0 | -0.007662538 | 4.911028 |
| N155-R07 | 2 | 0.002742140 | 4.951934 |
| N155-R08 | 0 | 0.005840945 | 4.964199 |
| N155-R09 | 0 | 0.000000000 | 4.941112 |
| N155-R10 | 0 | 0.000000000 | 4.941112 |
| N155-C01 | 5 | 0.259277181 | 6.107653 |
| N155-C02 | 5 | 0.160703569 | 5.628193 |
| N155-C03 | 3 | -0.223920520 | 4.150441 |
| N155-C04 | 0 | 0.000000000 | 4.941112 |
| N155-C05 | 0 | 0.005840945 | 4.964199 |
| N155-C06 | 0 | 0.000000000 | 4.941112 |
| N155-C07 | 2 | -0.021664292 | 4.856649 |
| N155-C08 | 0 | 0.002920472 | 4.952639 |
| N155-C09 | 0 | 0.000000000 | 4.941112 |
| N155-C10 | 0 | 0.000000000 | 4.941112 |

표의 소수는 표시용 반올림이다. 원래 float 값의 weight 합은 `1.0000000000000002`이며, 20% uniform floor와 80% softmax 계약의 수치 허용범위 안이다. 새 C09/C10의 비영 배분은 탐색 다양성을 위한 초기 배분이며 성능 개선의 증거가 아니다. 단계 생성 당시의 후보 기록을 소급 변경하지 않고 최신 구현 상태는 별도 `IMPLEMENTATION_STATUS155.json`과 최종 projection에 연결했다.

### 9.3 문헌에서 빌린 것과 구현하지 않은 것

[Hay 등][hay]과 [Sezener–Dayan][sezener]의 metareasoning/VOC는 계산 자체를 의사결정 대상으로 다루는 맥락을 제공한다. [Mattar–Daw][mattar]의 memory-access utility와 need/gain 구분은 향후 사용될 기억의 가치를 분리하는 데 참고했다. 이번 \(-s+r\sum p^j\)는 그 논문의 정리를 그대로 이식한 것이 아니라 CPU 비용·보존확률·유한 horizon을 선언한 별도 구성이다. `[literature-supported; derived adaptation]`

[Sakana CTM][ctm]의 internal neural time, [CMM][cmm] 및 [저자 설명][plastic]의 단기·장기 상태와 plasticity 구분은 **controller state와 evaluator identity를 분리**하는 설계 가설로 사용했다. evaluator fast state가 바뀌면 그 상태까지 identity에 넣거나 기존 payload를 무효화해야 한다. controller만 적응하는 경우와 동일하게 취급할 수 없다.

SNN eligibility/LTM에서 착안한 R09 reserve는 \(f_{t+1}=\rho_f f_t+(1-\rho_f)u_t\), \(\ell_{t+1}=\rho_\ell\ell_t+(1-\rho_\ell)u_t\)의 bounded trace이며, 단기 수요 변화와 장기 occupancy를 분리한다. 이것은 **spiking neuron·CTM·CMM·plastic CTM을 실제 학습한 결과가 아니다.** 배포한 신경망은 작은 feedforward gate와 SmallNet이고, native historical CPU trace는 실제 구현된 고유한 update law와 단위를 유지한다. biologically faithful memory라는 주장도 하지 않는다. [R09][r09]

문헌 원전 확인 범위는 source record에 명시돼 있다. 일부는 proceedings abstract/definition, 일부는 author architecture explanation과 targeted Methods excerpt이며 전 논문의 모든 증명을 검토했다고 주장하지 않는다. SciSpace의 요약이나 저자 측 모델 성능을 Quartz 실증으로 가져오지 않는다. [SOURCES155_AGENT][sources]

**R10 freeze 이후의 문헌 해설 addendum.** 다음 세 원전은 최종 해설 단계에서 abstract와 선택한 수학 절을 확인해 추가한 인지·신경과학 연결이다. 과거 R10 source freeze에 소급 삽입하거나 이 문헌을 보았기 때문에 이미 실행한 설계가 최적이었다고 주장하지 않는다.

| 후속 확인 원전 | 사용할 수 있는 수학적 착상 | Quartz155와의 관계·한계 |
|---|---|---|
| Benna–Fusi (2016), DOI [10.1038/nn.4401][bennafusi-doi], [author preprint][bennafusi] | 서로 다른 시간 척도의 **결합된** synaptic state가 단기 변화와 장기 기억을 함께 다루는 구성 | 향후 retention/consolidation 상태 모델의 근거다. R09의 두 독립 EMA는 이 coupled synapse model과 동일하지 않으며 현재 native store에 해당 신경모델을 구현하지 않았다. |
| Bellec 등 (2018), [LSNN preprint][lsnn] | spiking neuron의 느린 adaptation state가 빠른 신경 동역학과 다른 시간 척도의 정보를 보존 | controller-only adaptation을 제안할 근거다. 현재 feedforward gate에는 LSNN neuron이나 해당 adaptation 학습이 없다. |
| Bellec 등 (2020), DOI [10.1038/s41467-020-17236-y][eprop-doi], [author PDF][eprop] | e-prop의 local eligibility trace와 learning signal을 결합하는 online credit-assignment 구조 | 미래에 causally lagged trace를 갖는 controller를 학습할 후보다. 현재 P의 full-batch SGD·autograd guard를 e-prop라고 부르지 않는다. |

이 원전들은 “뇌의 기억”이라는 이름 대신 어떤 상태가 어떤 시간 척도로 변하고, 어떤 관측이 학습 신호를 만드는지 명시하게 해 준다. 그러나 생물학 모델의 기억 용량이나 학습 성능을 Quartz의 exact-payload reuse 성능으로 이전할 정리는 여기서 증명하지 않았다. 다음 비교에서는 evaluator의 plastic state와 controller state를 분리하고 각 상태의 update·identity·비용을 먼저 고정해야 한다. `[literature-supported; conjectural application]`

## 10. 백업·게시·복원 및 실패의 보존

이 연구의 절차적 완료 조건은 열 이론 단계와 열 코딩 단계의 artifact·candidate·drift·backup·publication 연결, 그리고 최종 backup-only 복원이다. **성능이 양수여야 완료되는 조건은 없다.** 음의 결과, censor, rule-void, engine error, 실패한 검증 접두부도 같은 provenance 체인에 남긴다.

| 항목 | 확정된 근거와 실행 상태 |
|---|---|
| 부모 154와 원래 동기 | immutable parent `25db97642444e38c74facf7eca6fa0ad120a681f`; 매 단계 parent clean/source identity와 세 역사 anchor를 watchdog에서 대조 |
| R01–R10 | R10 freeze `7f93833a5eeb67b49d01d0ae63e47f48f069380c`; 열 단계의 artifact·candidate·drift·backup·publication 기록 유지 |
| C01–C08 | C08 published `d77350996bea6a0a225db2e0a00abef35f8d09c6`; 두 window·전체 분석·17 empirical credits 완료 |
| C08 백업 범위 | 현재 RUN 33,877 paths·11,253,578,002 logical bytes; 현재와 모든 과거 manifest의 21,572 unique CAS를 전체 바이트로 검증 |
| 백업 저장 위치 | `/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups`; 기존 논리 경로는 이 별도 장치를 가리키며 원자료·역사 manifest를 보존 |
| C09 독립 대조와 복원 | 아래 실행 receipt가 범위·결과를 고정 |
| C10 최종 게시·복원·CI | 이 보고서를 포함한 commit이 생성된 후 별도 `Quartz_Origin155_Restore_Receipt.json`이 exact HEAD/tree·remote·최종 manifest·복원 결과·CI를 결속 |
| 중복 정리 | 새 누적 bundle의 ancestry·byte integrity를 확인한 뒤 대체된 이전 delta bundle만 삭제. C09까지 정리된 이력과 최종 임시 복사본 정리 결과를 각각의 receipt로 보존 |

**C09의 실제 backup-only 복원 — `[implementation-verified]`.** 게시된 HEAD `3bd77a836e82b1900faeacebac427f29215f1ad0`, tree `70b37c97277bc73dd089d36c2a78f846ec37fe25`에 대해, 복사된 restore helper를 **독립 ext4 HOT 백업** `/home/cosmosapjw/quantum/research/quartz_origin155_backup_hot_20261205`에서 실행했다. 종료코드는 **0**, wall time은 **303.700 s**였다. 원 live worktree/RUN을 복원 원본으로 쓰지 않고 새 Git object store·독립 regular-file RUN을 구성했으며, **33,877개 경로의 bytes·size·mode**와 **21,572개 historical-union CAS**를 검증했다. CAS는 current 21,546개와 historical-only 26개로 구성되고, historical union의 고유 byte 합계는 **10,604,894,645 bytes**다. [C09 실제 복원 projection][c09restore]

복원한 native binary와 실제 P 학생으로 **25 native protocol queries**를 수행했으며 24개 nonterminal requests, 91 completed iterations, **95 physical evaluator calls**를 기록했다. copied G/C parity, gate-off 후 recall, ordinal 0/16 revival, terminal missing-model/gate 경로, tiny-CPU root-minimum을 확인했다. 별도의 외부 probe는 **8 routes에서 9회 engine decision을 요청해 9회 응답**받았고, 새 campaign game이나 학습 trial은 만들지 않았다. materialized asset은 230 unique byte objects·241 source paths, named inputs 15개, 검증한 runtime paths 35개, restored model named paths 364개였다. 복원 중 asset symlink는 만들지 않았다.

이 실행의 manifest SHA256은 `4fb9e0fad0affe445dd8c7980cbc1f012440b2cc9b68ea75f999be6122c7c502`, 실제 `READBACK-C09.json` SHA256은 `d64f092e246aaf48bd564834f2d1a63157729e9f67d5391284dc3c466ebf90ce`다. **C09의 HOT-source 복원 성공을 C10의 별도 장치 source 복원 성공으로 대신하지 않는다.** 최종 C10 HEAD는 별도 외장 백업에서 다시 복원하고 그 실제 결과를 사후 exact-head receipt에 기록하는 계약이다.

C09 최초 게시 시도는 commit 전 `git diff --cached --check`에서 Matplotlib SVG trailing whitespace 때문에 중단됐다. 원 SVG와 plot source를 gzip으로 보존하고 공백을 정리한 뒤 token stream 동일성·XML parsing을 확인해 게시했다. 과학 입력·plot coordinate·PNG bytes는 바뀌지 않았다. 이 형식 실패와 복구는 [FIGURE_FORMAT155.json][figureformat]에 보존했다.

최종 C10 검증 receipt를 그 자체가 검증하는 commit 안에 다시 넣으면 HEAD가 바뀐다. 따라서 **보고서·원자료를 담은 고정 commit**과 **그 commit의 실제 게시·복원을 확인하는 사후 receipt**를 구분한다. 보고서의 존재만으로 C10의 후속 실행 성공을 주장하지 않는다.

공간 문제 때문에 과학 자료를 줄이거나 historical failure를 삭제하지 않는다. CAS object의 동일 bytes와 runtime mode를 구별하고, hardlink inode의 chmod로 다른 backup의 mode를 바꾸지 않는다. 복원은 mode를 보존할 수 있는 POSIX/ext4 scratch에서 새 Git object store와 독립 regular-file RUN을 만든다. C09/C10의 임시 빠른 복사본은 독립 CAS이며 원본 백업 경로를 대체하지 않는다. 최종 C10 복원의 source는 별도 장치의 authoritative backup이다. 기존 Python runtime·OS·ISA는 명시된 전제이므로 이것을 whole-OS image 복원, Python 환경 자체의 재생성, 전체 학습 재실행 또는 cloud 동기화 검증이라고 부르지 않는다. [C07][c07]

이번 실패는 유형별로 보존한다. D/G의 base-loss 악화와 G의 미회수 비용은 **실험 결과**, P의 128 post-cast 거부는 **예상 가능한 수치 실행 결과**, MoHex SIGSEGV는 **외부 엔진 runtime 실패**, Japanese cycle은 **명시된 rule-void**, Ruff는 **형식 gate 실패**, C06의 rustc SIGILL은 **컴파일/runtime 실패**, C07의 Rust policy-halt assertion은 **미해결 테스트 실패**, unmatched Korean/Omok/Caro 경로는 **규칙 계약 blocker**다. unchanged source가 원인이나 무해함을 증명하지 않는다. 하나의 “실패” 수치로 섞으면 다음 mutation 방향을 잃는다.

## 11. 다음 연구의 우선순위와 종료 조건

### 우선순위 1 — 동일한 보장을 더 작은 실제 비용으로 구현

현재 P는 local safety를 얻었지만 집계 training CPU가 G의 약 5.65배다. 다음 연구는 holdout을 보면서 step을 고르는 대신, **동일한 train-only acceptance를 유지하면서** hidden feature·head-only derivative·serialization 횟수의 중복을 줄이는 구현을 비교한다. 원래 guard를 reference로 남기고 실제 serialized loss 비증가·full fallback·original gradient capture를 같은 계약으로 검증한다. symbolic acceptance나 caching이 실제 보장을 약화하면 해당 경로를 중단한다. 성과 지표는 보호 조건 유지와 동일 corpus에서의 전체 fit CPU 감소이며, 별도의 새 seed/root에서 heldout 및 실제 게임 지표를 평가한다. `[conjectural; executable next study]`

### 우선순위 2 — 유료 gate의 additive payback을 닫기

두 window의 관측에서는 G가 M보다 비싸고 G additive saving도 두 mode 모두 음수였다. 현재 gate의 우위를 주장하는 대신, 다음 실행에서는 누락된 setup meter를 먼저 추가하고 정확한 deployment unit과 workload mixture를 고정한다. 작은 geometric macro 개선은 setup 회수를 뜻하지 않는다. acquisition coordinator, native child, 선택 gate fit의 서로 겹치지 않는 CPU를 더하고 누락 startup CPU는 0으로 채우지 않는다. \(K_{actual}=K_{obs}+K_{missing}\), \(K_{missing}\ge0\)일 때 \(N\delta-K_{obs}\)는 **순이익의 upper bound**이므로 양수만으로 payback을 인증할 수 없다. 1,000,000 cells로도 관측 setup을 회수하지 못하는 C fixed-logical 시나리오가 현재 비용 장벽의 크기를 보여 준다. 모델·header 경량화나 장기 프로세스 재사용을 시험할 경우 새로운 단위와 사전 계약으로 비교한다.

### 우선순위 3 — 현재 controller가 놓치는 미래 수요를 한 경로로 시험

가장 작은 확장은 R09의 causally lagged fast/slow demand trace 또는 R04의 finite-horizon retention value 중 하나를 선택해, 현재 12-feature gate·blind control·always-memory와 비교하는 것이다. 실제 미래 gain을 현재 feature에 넣지 않고, memory acquisition/retention/read 비용을 모두 기록한다. revival의 local exposure를 long-horizon 최적성으로 부르지 않는다. holdout은 trajectory 단위로 분리하고 gate 학습 비용도 포함한다. 양의 효과가 없으면 reserve로 되돌리고 exact-memory의 유용한 부분은 유지한다.

### 우선순위 4 — 실패 fixture와 강도 평가의 의미를 먼저 안정화

MoHex의 실제 `[5,13,16] → genmove white` crash prefix를 독립 engine regression으로 고정하고 원인을 분리한다. Japanese cycle은 성공적으로 완료된 rule transition fixture로 보존한다. 그 뒤 새로운 비교를 시작할 때 opening 수·paired seed·미완료 처리·비열등성 margin·분석 기준을 미리 정한다. 원래 P2를 승격하려면 해당 Gomoku7 budget-normalized 설계와 confidence interval을 별도로 실행해야 한다. 기존 506/76회의 종료 상태를 바꾸거나 cap을 사후 연장해 성공 분모를 만드는 방식은 사용하지 않는다.

### 우선순위 5 — typed residual·plastic memory는 실제 필요한 경우에 도입

R10의 class-mass-preserving residual은 실제 feature/action collision witness가 있을 때 학습 비교로 진행한다. CTM/CMM/SNN 계열을 구현한다면 먼저 evaluator fast-state identity와 reuse invalidation을 명세하고, controller-only adaptation과 evaluator adaptation을 분리한 소규모 대조 실험부터 시작한다. 현재 feedforward gate의 부족을 확인하지 않은 상태에서 architecture 복잡성만 늘리는 것을 성과로 세지 않는다.

## 12. 결과의 승격 범위와 재현 기준

이번 연구에서 승격할 수 있는 것은 **native causal observation·paid admission의 실제 구현**, **원본 gradient와 saved-model identity가 결속된 P의 local nonincrease 실행**, **고정된 이종 패널의 측정 결과**, **원시 trial에 연결된 17회 MathHarness 업데이트**다. G의 비용 우위, P의 게임 강도 우위, 모집단 비열등성 또는 생물학적 기억 architecture의 효용은 아직 승격하지 않는다. C09/C10의 유도·독립 대조·게시 기록은 추가 과학 trial이나 empirical gain이 아니다.

재현 시에는 frozen source/model/data identity, CPU 측정 경계, alias·censor·void·engine error의 분류, complete-cell 분모, family weighting을 함께 보존해야 한다. 최종 exact-head receipt는 게시·복원·중복 정리·CI의 실제 실행 상태를 제공한다. 그 상태와 본문의 과학적 유효범위는 서로를 대신하지 않는다. 후속 실행 명세는 [NEXT156_SPEC.md][next156]에 고정했다.

---

### 근거 링크와 원전

역사·이론·구현 근거는 가능한 한 C07의 고정 commit에 연결했다. 이후 실제 결과와 C08 credit는 위에 적은 exact artifact SHA와 같은 보고서 디렉터리의 projection에 결속했다. 후속 신경과학 세 문헌은 late addendum이며 원래 source freeze와 구분한다.

[c01]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/C01.md
[c02]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/C02.md
[c05]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/C05.md
[c06]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/C06.md
[c07]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/C07.md
[r01]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R01.md
[r03]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R03.md
[r04]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R04.md
[r05]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R05.md
[r06]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R06.md
[r07]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R07.md
[r09]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R09.md
[r10]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/R10.md
[numerics]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/NUMERICS155.md
[drift]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/DRIFT155.md
[survey]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/SURVEY155.md
[sources]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/SOURCES155_AGENT.json
[novelty]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/NOVELTY155_AGENT.json
[external]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/EXTERNAL_DESIGN155.md
[amendment]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/INPUT_AMENDMENT155.json
[nativeimpl]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/NATIVE_IMPLEMENTATION155.md
[fitreview]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/IMPLEMENTATION_REVIEW155.md
[fitverification]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/FIT_VERIFICATION155.json
[analysisreview]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/ANALYSIS_REVIEW_CLOSURE155.md
[reconcileverification]: https://github.com/cosmosapjw-quantum/quartz/blob/d03f0fdfa69b23925609165d5faf2464585b4d75/docs/research/quartz_origin155_causal_memory_20261205/RECONCILE_VERIFICATION155.json
[mutationcatalog]: PREPARE_CHECK155.json
[void]: NATIVE_FAILURE_TRIAGE155.md
[thesis]: https://github.com/cosmosapjw-quantum/quartz/blob/7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab/docs/THESIS.md
[controller]: https://github.com/cosmosapjw-quantum/quartz/blob/15f3a1986a00d548d3da56dab8233b336e931aee/docs/CONTROLLER_NOTES.md
[proposal]: https://github.com/cosmosapjw-quantum/quartz/blob/3bcaa435b6bdca2f821f8990230ea05ddf251a2f/docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md
[hay]: https://proceedings.mlr.press/r10/hay12a.html
[sezener]: https://proceedings.mlr.press/v124/sezener20a.html
[mattar]: https://www.princeton.edu/~ndaw/md18.pdf
[ctm]: https://pub.sakana.ai/ctm/
[cmm]: https://arxiv.org/abs/2610.07907
[plastic]: https://pub.sakana.ai/cmm/
[finalprojection]: FINAL_RESULTS_PROJECTION155.json
[ci07]: https://github.com/cosmosapjw-quantum/quartz/actions/runs/47461196009
[finaldetails]: FINAL_DETAILS_PROJECTION155.json
[bennafusi]: https://arxiv.org/abs/1507.07580
[bennafusi-doi]: https://doi.org/10.1038/nn.4401
[lsnn]: https://arxiv.org/abs/1803.09574
[eprop]: https://igi-web.tugraz.at/PDF/248.pdf
[eprop-doi]: https://doi.org/10.1038/s41467-020-17236-y

[finaldiagnostics]: FINAL_DIAGNOSTICS_PROJECTION155.json
[c09review]: C09_REVIEW155.md
[c09]: C09.md
[c10]: C10.md
[ci06]: https://github.com/cosmosapjw-quantum/quartz/actions/runs/47455817697
[ci06record]: CI_OBSERVATION_C06_155.json
[next156]: NEXT156_SPEC.md

[finalharness]: FINAL_HARNESS_PROJECTION155.json
[c09restore]: C09_RESTORE_PROJECTION155.json
[figureformat]: FIGURE_FORMAT155.json
