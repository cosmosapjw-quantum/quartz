# Quartz Origin157 연구·구현 사양

작성일: 2026-12-05, Asia/Seoul. 근거: [Origin156 종합보고서](REPORT156.md), [독립 과학 검토](SCIENTIFIC_REVIEW156.md), [완전 결과](RESULTS156.json), [수치 계약](NUMERICS156.md), [최종 과학 상태](FINAL_RESEARCH156.json).

**상태: prospective / 미실행.** 이 문서는 다음 cycle의 구현 가능한 연구 결정을 정리한 사양이다. 아래157 panel·seed·arm·실행 수는 제안값이며 생성·훈련·대국·게시를 완료했다는 뜻이 아니다. R10에서 실제 source와 자원 계약을 고정하기 전까지 후보 상태다. 문서를 작성하면서 추가 fit이나 대국을 실행하지 않았다.

Origin156 최종 게시·복원·CI·중복 정리 상태는 commit 이후의 외장 `/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups/FINAL_CLOSURE156.json` 및 대화로 제공되는 동일 SHA-256 receipt에서 판정한다. 새로운157 실행은 실제156 HEAD/tree·결과·model identity를 확인한 뒤 별도 worktree/RUN에 만든다. 156 source, raw 결과, 실패 기록, 이미 사용한 test panel은 수정하지 않는다.

## 1. 이번 결과가 결정한 우선순위

**첫 번째 목표는 M teacher → F deployment다.** 156의 online search M/F는 equal-family unknown-completion interval이 `[−0.375,−0.125]`로 이 유한 패널에서 음수였다. 반면 M teacher로 학습한 student와 F teacher student를 양쪽 모두 F search로 평가한 native weight 비교는 `[1/480,121/480]`이었다. 후자는 92개 시작 게임의 유한 패널 경계이며 모집단 CI가 아니다. 같은 memory를 deployment에 계속 켜는 결정과, memory를 교사 데이터 생성에만 쓰는 결정은 분리할 근거가 생겼다. 이 신호를 새 데이터에서 검증하고 실제로 배포할 수 있는 코드·model artifact를 만드는 것이157의 주 과제다.

**두 번째 목표는 P의 cache-only 대조군을 구현하는 것이다.** Q/P fit geometric CPU 비 `0.8937760322`와 실제 전체 fit CPU 비 `0.9536634905`는 개선을 보였다. 하지만 Q는 hidden/value reuse와 algebraic gradient를 동시에 바꾸며, P/Q의 float32 trajectory·guard 결과·최종 weights도 같지 않았다. 새 `PC`는 hidden/value reuse와 원래 head autograd를 결합해 원인을 분리한다. 이 비교 없이 Q의 모든 이득을 algebraic gradient 자체의 효과로 분류하지 않는다.

**세 번째 목표는 비용과 강도의 실패 지점을 직접 고치는 것이다.** Binding n2의 평균 whole-session 절약은 `−254759.9875 ns`였고, Go의 Q/P heldout base 개선은 `−0.0036402583`이었다. 외부76게임은 모두 패했으며 상대 budget이 균등하지 않았다. 다음 cycle은 짧은 horizon에서 손해를 피하는 binding 정책, Go의 수치·학습 경로 구분, 실제 matched-compute external comparison을 포함한다. T의 평균 개선을 지배한 tic-tac-toe나 Q의 개선을 지배한 Renju만 새 주 평가군으로 고르지 않는다.

| 우선순위 | 실제 변경 산출물 | 주 질문 | 156에서의 동기 |
|---|---|---|---|
| 1 | M teacher student export·검증·F search launcher와 새 teacher/deployment factorial | Offline memory 교사 신호가 새 학생·새 root에서도 남는가? | Search M/F 음수, student M/F 유한 패널 신호 양수 |
| 2 | Cached-autograd `PC` fit 경로 | Cache와 algebraic numerical path 각각이 무엇을 바꾸는가? | Q fit 저비용, guard/weights 차이 존재 |
| 3 | Session lifetime를 관측하는 binding 경로와 n2 대조 실험 | 사전에 알 수 있는 episode 정보로 짧은 session 손해를 줄일 수 있는가? | n2 음수, n8/n32 양수, 단조 임계치 증거 없음 |
| 4 | Go 첫 divergence 분석과 matched-compute engine adapter | 수치·proxy·deployment 실패를 구별하고 회복할 수 있는가? | Go 회귀, 외부 76패 |

현재 우선순위를 정한 근거는156에서 관측한 결과다. 개선의 확증은 새157 자료로 수행한다. 원래 P2의 Gomoku7 short-budget neural-evaluation reduction 및 사전 비열등성 조건은 이 실험들로 자동 승격하지 않는다.

## 2. 비교 대상과 causal boundary

### 2.1 Teacher와 deployment를 별도 변수로 둔다

`A→F`는 teacher search arm `A`로 새 학습 target을 만들고, 학습한 student `θ_A`를 **동일한 bound F search**에 배치하는 경로다. `M→F`를 online M search라고 부르지 않는다. 실제156 native weight 비교도 양쪽 search label은 F였고 weights만 달랐다. [실제 비교 정의](SCIENTIFIC_REVIEW156.md)

핵심 total-cost 장부는 다음과 같이 둔다.

\[
C_{A\to F}(n)=C_{\rm teacher}(A)+C_{\rm fit}(\theta_A)
+C_{\rm export}(\theta_A)+\sum_{t=1}^{n}C_{\rm deploy}(F,\theta_A,t).
\]

교사 비용이 더 드는 경우, 학습된 weights를 배치하는 추론 비용만 비교해 전체 이득을 주장하지 않는다. 반복 배치 횟수 `n`은 실제 이용 시나리오 또는 고정된 horizon grid로 정의하고, 성능 차이와 비용 차이를 각각 보고한다. 이 식은 비용 장부의 정의이며 M의 일반적 우월성을 증명하지 않는다.

Primary teacher arms는 F, M, G다. Student trainer는 같은 architecture, optimizer, batch, target construction, seed 및 최종 checkpoint를 사용한다. 배치 시 memory를 끈 공통 F search를 사용하여 teacher factor와 online controller factor가 섞이지 않게 한다. Online M/F는 새 panel의 별도 진단 arm으로 유지할 수 있지만 M-teacher 결과를 대신하지 않는다.

M teacher가 유리한 root만 기존 test 결과에서 선택하지 않는다. 23개 lane 모두 생성하고, Gomoku/Go의 다수 lane이 단일 family를 과대대표하지 않도록 primary family 가중치는156과 같게 유지한다. 새로운 gate나 혼합 teacher를 학습한다면 기존 frozen teacher 비교와 별도 arm으로 등록해야 한다.

### 2.2 기존46개 M model의 용도

156의46개 M student는 23개 lane × seeds `{1565101,1565103}`의 실제 fit artifact이며 원본 bytes 합은4,881,720이다. 실제46개 export와 native calibration-root implementation probe46개가 exit0으로 완료됐으며, [DEPLOYMENT_ACTUAL156.json](DEPLOYMENT_ACTUAL156.json)이 각 실제 receipt와 manifest SHA를 묶는다. 이는 기존156 모델의 전달·동작 확인이며 새로운157 fit·game 또는 강도 증거가 아니다. 다음 artifact가 실행 가능한 전달 경로를 제공한다.

- `deployment156/MANIFEST156.json`: 각 model/provenance/source identity.
- `deployment156/models/{lane}/{seed}/M.bin`: 실제 학생 bytes.
- `deployment156/provenance/{lane}/{seed}/M.fit.json`: fit provenance.
- `deployment156/launch.py`, `deployment156/README.md`: 같은 checkout 및 완전하게 검증된 원래 RUN에 대한 의존성과 재현 명령.
- 원래 RUN의 `deployment156/probes/{attempt}/`: 실행 결과와 실패 보존.

이46개는 모든 seed/lane를 그대로 제공하고 편리한 old-test winner를 골라 배포하지 않는다. 동일 source binary에서 load·legal decision·protocol 응답을 검증하는 것은 전달 가능성 증거다. 새157에서의 강도 확증이나 external76패의 대상과는 별개다. 156 external76게임은 frozen155 F model의 G/T search를 평가했으며 이 M student bundle 평가가 아니다.

## 3. P / PC / Q: 실행 가능한 분해 실험

### 3.1 공통 보호 조건

`P`는156의 full-forward/autograd reference다. `PC`는 post-base의 hidden/value snapshot을 재사용하되 **원래 policy-head autograd 경로**로 pullback을 구한다. `Q`는 같은 snapshot 구조에서 frozen156 algebraic pullback을 쓴다. 세 arm은 같은 base SGD step 직후 `θ_B`에서 보정을 시작한다.

공통 계약은 다음과 같다.

1. 매 base step 뒤 fresh snapshot을 만든다. 다음 SGD step·다른 batch·다른 loaded bytes의 snapshot을 재사용하지 않는다.
2. Policy 이외의 loaded parameter bytes는 `θ_B`와 동일해야 한다. Hidden/value reuse는 이 조건을 검사한 경우에만 허용한다.
3. Target finite mass, legal mask, best mask, finite sentinel, `gap + logits − zbest`의 실제 연산·tie order와 value term을 원래 loss 그대로 유지한다.
4. Comparator의 gradient capture 시점, correction scale, serialization/load, candidate loss 검사, rollback 및 invalid-support 처리 순서를 유지한다.
5. 보정 후 loss의 기준은 각 arm 자신의 current `θ_B`에 대한 actual serialized candidate다. Heldout loss를 guard나 checkpoint 선택에 쓰지 않는다.
6. Zero direction·zero denominator는 명시적 branch로 보존한다. 값이 작다는 이유로 임의의 gradient나 후보를 생성하지 않는다.

구현 후보명은 `fit157._correction_cached_autograd`다. 이 이름은 아직 존재하는 함수라고 주장하는 것이 아니다. 기존 [fit156.py](fit156.py)와 [FIT_REVIEW156.md](FIT_REVIEW156.md)의 검토 범위를 이어받아, P source를 reference로 유지한 채 별도 분기를 만든다.

### 3.2 필요한 수학과 의미 있는 구현 검증

Frozen hidden \(\bar H\)와 head \(W\)에 대해 \(Z=\bar H W^\top\)이므로 같은 head computation graph에 같은 upstream loss를 적용하면 head gradient는 같은 수학적 pullback이다. 그러나 floating-point graph의 연산 순서가 다르면 이 수학적 동등성만으로 raw bytes 동등성을 보장하지 않는다. PC가 원래 P trajectory를 실제로 보존하는지는 dtype·shape·contiguous raw bytes 및 serialized model bytes로 검사한다.

일차 검증은 hand-selected edge cases와 actual root API에서 한다. 대상은 finite-mass CE, legal/best mask, invalid finite sentinel, float32 rounded tie, zero/negative comparator direction, value-only term, post-base refresh, nonpolicy mutation, serialize/load mismatch, guard reject와 rollback이다. 이미 알려진 sentinel/tie 반례를 반드시 포함한다. Autograd 결과를 expected 값으로 복사하는 검사는 수학적 correctness 검증으로 세지 않는다.

PC/P가 모든 examined byte trajectory를 보존한다면 해당 finite domain의 구현 동등성을 보고한다. 일치하지 않는 경우 PC는 별도 numerical arm이며, 첫 차이의 tensor·operation·decision을 기록한다. 유한 test 성공을 모든 floating-point input의 동등성 정리로 바꾸지 않는다. Q/P는 원래도 전 trajectory 동등성을 약속하지 않았으므로 Q의 차이를 숨기는 tolerance를 늘리지 않는다.

| Contrast | 동일하게 유지할 것 | 분리하려는 효과 | 해석 한계 |
|---|---|---|---|
| PC/P | Original head autograd, loss, guard, serialization, batch | Hidden/value cache 및 관련 graph 재구성의 비용 | byte 차이가 생기면 cache-only semantic claim 제한 |
| Q/PC | Cached snapshot·candidate evaluation·guard | Algebraic gradient path | 수치 경로와 비용이 함께 달라질 수 있음 |
| Q/P | 원래 reference 대비 완성된 경로 | 총 fit 비용과 최종 학습 결과 | 앞 두 contrast 없이 원인 단일 귀속 금지 |

전 fit의 whole CPU에는 snapshot, extra gradients, serialization, actual guard evaluation, archive 쓰기 비용을156과 같은 방식으로 포함한다. Nested timers를 total에 다시 더하지 않는다. 전체 비용비와 equal-family geometric 비용비를 모두 보고한다.

### 3.3 Go 회귀를 코드 문제로 좁히는 방법

기존156 Go9_cn과 Renju의 archive는 **기전 진단 전용**으로 사용한다. 같은 checkpoint의 base step 뒤 P/Q가 처음 달라지는 gradient, projected direction, serialized candidate 및 guard decision을 비교한다. 새로운 learning rate·gamma·checkpoint·lane filter를 기존 test loss에 맞춰 고르는 데 사용하지 않는다.

PC를 넣으면 세 경우가 구별된다. PC/P가 같고 Q만 달라지면 algebraic path가 직접 조사 대상이다. PC도 달라지면 cached graph·snapshot·serialization 경계를 먼저 조사한다. 세 방법의 local guard가 모두 맞는데 새 Go heldout이 악화하면 proxy/target 일반화 문제가 남는다. 마지막 경우 local train nonincrease를 heldout 보호로 확대하지 않는다.

## 4. 새 panel과 실행 규모 제안

Primary scope는 기존23개 native lane / 6개 family다. External inventory는 source freeze 전에 다시 확인하되 rule contract가 맞는 route만 사용한다. `8 routes`는8개 독립 engine family라는 뜻이 아니며 ISA/NNUE aliases를 새 engine으로 세지 않는다.

### 4.1 제안된 panel

각 lane에 `16 train + 8 calibration + 8 test + 4 play = 36`개의 새 nonterminal root를 제안한다. 총828개다. Train batch를156과 같은16으로 두어 학습 batch 변화가 PC/Q 효과에 섞이지 않게 한다. Calibration/test/play는 새 독립 root를 더 확보하되 실제 생성 가능성·자원 비용을 R10 전에 확인한다.

Root와 가능한 semantic identity는152–156의 전체·feature·semantic 제외 집합과 교차 검사한다. 검증기는 새157 contract를 읽고 inherited156 count를 hardcode하지 않는다. 생성 실패가 생기면 실패 source와 receipt를 보존하고, outcome을 본 뒤 count나 seed를 변경하지 않는다. 변경이 필요하면 새 계약 identity를 먼저 만들고 비교 가능성을 명시한다.

학생 seed 제안은 `{1575101,1575103,1575107}`이다. 아직 실제 사용 여부를 registry에서 확인·고정하지 않았으므로 “fresh seed 사용 완료”라고 표시하지 않는다. 세 seed는 동일 root 패널을 공유하므로 독립 게임/독립 root 표본 수를 세 배 늘렸다고 계산하지 않는다.

### 4.2 제안된 fit와 게임 수

Primary student arms는 F, M, G, P, PC, Q의6개다. F/M/G는 같은 ordinary trainer에 서로 다른 teacher target을 사용하고, P/PC/Q는 같은 G targets에서 correction만 다르게 둔다. Gate/evaluator의 실제 identity, target 생성 예산, imputation 규칙은 R10에서 고정한다.

| 항목 | 제안된 계산 | 예정 수량 | 아직 하지 않은 일 |
|---|---:|---:|---|
| 새 root | 23 lanes × 36 | 828 | 생성·중복 검증 |
| Student fit | 23 × 3 seeds × 6 arms | 414 | 실행·raw archive |
| Ordinary SGD | 414 × 48 | 19,872 | 실행; extra correction 별도 장부 |
| Primary M/F weight games | 23 × 3 seeds × 4 openings × 2 colors | 552 starts | 양쪽 공통 F search |
| Secondary Q/P weight games | 같은 설계 | 552 starts | R10에 포함 여부·자원 고정 |

PC/P가 actual final weight bytes까지 같다면 두 alias를 강도 관측으로 중복 대국시키지 않는다. 같지 않으면 별도 strength contrast 필요 여부를 R10 또는 사전에 정한 divergence branch로 결정하고, old-test 결과를 본 뒤 유리한 contrast만 추가하지 않는다.

Fit는 원칙적으로48 SGD steps, learning rate0.08, final checkpoint48을 유지하는 비교를 우선한다. 이 값은156과의 통제 목적이며 새 최적값이라고 주장하지 않는다. Gamma·trace decay·architecture grid는 별도 reserve로 두고 primary experiment와 섞지 않는다. [156의 미실행 parameter 후보](FUTURE_PARAMETER_PROPOSALS156.json)

## 5. 짧은 session 손해를 피하는 실제 binding 연구

156의 n1/n2/n8/n32 평균 geometric 비용비는 각각 약0.9773/1.0127/0.9265/0.8463이다. 이 비단조 유한 관측으로 “n≥2면 항상 bind” 같은 규칙을 만들 수 없다. Model-only/gate-only/both/legacy의 네 scope를 같은 fresh root·순서 균형·관측 자원에서 분리해야 한다.

Primary resource는 fixed-logical로 둔다. 동일 observed feature와 ordinal에서 gate pointwise equality를 유지하고, 충분한 physical/CPU cap에서 action/value/policy parity를 검사한다. 실제 header가 timing history를 포함하므로 binding 후 CPU-adaptive trajectory 전체의 equality는 전제로 두지 않는다. CPU-threshold 실험은 별도 자원 estimand다.

다음 코딩 후보는 **사용 전에 알 수 있는 episode lifetime 정보**를 받는 binding API다. 호출자가 실제로 남은 query 수를 보장할 수 있을 때만 해당 horizon에 대한 비용식을 사용한다. 보장할 수 없는 경우 memory를 무조건 warm시키지 않는 fallback과 unknown horizon을 명시한다. 미래 realized savings를 보고 현재 결정을 내리는 oracle을 생산 policy로 표시하지 않는다.

Source-level amortization 식은 다음과 같다.

\[
S_n=\sum_{t=1}^{n}C_{{\rm load},t}-C_{\rm bind}-C_{\rm destroy}
+\sum_{t=1}^{n}(C_{{\rm residual,legacy},t}-C_{{\rm residual,bound},t}).
\]

신규 후보는 lifetime-conditioned reuse, epoch 단위 rebind, payload validation 재사용, bounded resident footprint다. 같은 bytes/decoder/arithmetic 및 model-state invalidation 계약을 유지해야 한다. Whole-session timer에서 setup·open·close·destruction 비용을 지우는 방식은 후보가 아니다.

새 panel에서 n1/2/8/32 four-scope factorial을 먼저 실행하고, n64/128과 epoch2/8/32는 순차 확장 후보로 둔다. Repeated windows는 재측정이지 독립 반복 실험이 아니다. Primary family macro와 실제 total CPU를 함께 보며, 특정 family에서만 이득이 난다는 사실을 전체 평균에 숨기지 않는다.

## 6. External strength: 실제 matched-compute 비교

156 external 결과는8route ×19lane-route 조합,18개 고유 native lane의76패였다. Korean Go3종 및 Omok/Caro5개 lane은 일치하는 외부 rule contract가 없었고 native에는 포함됐다. Gomoku7은 NN7_X1_policy, Rapfi15에는 Rapfi_NNUE_policy route가 있었다. 이러한 route mapping을157에도 명시하고 다른 규칙으로 조용히 대체하지 않는다.

새 주 비교는 F teacher student와 M teacher student를 공통 F deployment에 두고 동일 opponent route·opening·color·budget으로 비교하는 것이다. Online G/T search를 frozen155 model에 붙였던156 외부 결과를 이 새 model 비교의 baseline outcome으로 혼합하지 않는다.

Compute 계약은 양쪽 실행 process group의 actual CPU를 측정하고 thread 수, model/engine 초기화, query·search 종료, game 종료 비용을 동일한 경계로 정의한다. 사용 가능한 engine control이 nodes, games, milliseconds 등으로 다르면 **논리 knob의 숫자가 같다는 이유로 equal compute라고 부르지 않는다**. Calibration panel에서 미리 정한 실제 CPU strata와 tolerance를 사용하고, 이후 test 결과에 따라 budget을 재선택하지 않는다.

Noninterruptible solver나 direct-policy model은 임의의 목표 CPU에 정확히 맞출 수 없을 수 있다. 실제 사용량, overshoot, protocol failure 및 unmatched 상태를 그대로 기록한다. 인위적 idle burn은 성능 비교의 계산 budget으로 인정하지 않는다. 해당 route를 사용한 진단은 계속 보존하되 matched-compute strength claim은 계약을 만족한 비교에서만 낸다. Match tolerance와 CPU accounting 규칙은 R10에서 수치로 고정해야 하며 이 문서는 아직 고정 완료를 주장하지 않는다.

Unknown·timeout·protocol error를 임의 loss 또는 draw로 바꾸지 않는다. 양색/동일 opening으로 짝을 유지하고 model byte alias는 null control로 분리한다. 전체8route를 사용했다는 사실은8독립 표본 또는8독립 engine family를 뜻하지 않는다.

## 7. 통계량과 promotion 조건

Primary cost는 lane 내 paired log2 ratio를 평균한 뒤 family 내 lane 균등, family 균등으로 평균해 지수화한다. 실제 total CPU의 ratio도 별도로 보고한다. 두 값은 다른 estimand이며 서로 바꾸어 쓰지 않는다. Student loss는 baseline minus candidate이며 positive가 개선이다. Cost·base loss·hinge/proxy·game strength를 합쳐 하나의 “성능” 숫자로 보고하지 않는다.

Game completion bound는 다음의 유한 outcome accounting이다.

\[
[\ell,u]=[(W-L-U)/N,(W-L+U)/N].
\]

먼저 lane, family, 전체 macro를 같은 frozen weight로 집계한다. Missing eligibility를 제거하고 유리한 family만 다시 정규화하지 않는다. Pooled outcome도 병기한다. 이 경계는 모든 unknown completion에 대한 robustness이며, opening·root·seed 공유에 따른 sampling uncertainty를 설명하는 CI가 아니다.

Primary M→F에서 새 패널의 family macro가 개선되는지, Go·Hex 등 사전 지정 family가 어떤 결과를 보이는지 함께 보고한다. 모든 family의 개선을 요구하는 주장과 평균 개선 주장을 구별한다. Generalized strength를 선언하려면 독립 unit와 cluster dependence를 반영한 사전 inference 설계가 추가로 필요하다. 이 문서는 근거 없는 noninferiority margin이나 임의의 p-value cutoff를 사후에 만들지 않는다. 원래 P2는 별도 원 protocol로 검사해야 한다.

구현 수용 조건은 exact-parity가 약속된 경로의 actual fixed-logical violations0, P/PC/Q local guard 위반0, raw archive와 source identity의 완전한 연결, 모든 contracted lanes의 execution reconciliation이다. 이는 구현 조건이며 heldout 향상이나 대국 강도의 통계적 확증을 대체하지 않는다.

Q 또는 PC의 train protection은 각 step의 post-base `θ_B`에 대한 국소 조건이다. 156과 같은 imputed reference targets에는 true-Q uniform error bound가 없다. Heldout 향상이 없으면 guard가 구현 오류 없이 작동했다는 사실과 별도로 algorithm 개선 가설을 기각하거나 reserve로 돌린다.

## 8. R01–R10과 C01–C10의 구체적 산출물

다음 표는 **157에서 수행할 작업**이다. 이 문서 자체를10단계 연구 완료로 세지 않는다. 각 단계에는 실제 원전·계산·코드·결과 중 하나가 새로 생겨야 하며, 각 단계의 새 후보는156 catalog와 payload identity를 대조해 corpus-scoped novelty를 표시한다. 이미156에서 제안한 cache나 long horizon을 이름만 바꿔 처음 나온 이론이라고 부르지 않는다. 아래 구성의 새로움은 아직 검증 전의 후보 상태다.

### 8.1 이론 loop

| 단계 | 직접 산출할 유도·정식화 | 검산·반례 | 그 단계의 구현 가능한 후보 |
|---|---|---|---|
| R01 | Teacher factor와 deployment factor를 분리한 objective·estimand | Online M/F와 offline weight M/F를 바꾸면 다른 질문임을 actual mapping으로 확인 | Teacher/deployment interaction model |
| R02 | `C_teacher+C_fit+C_export+n C_deploy`의 episode 비용·손익 조건 | Setup가 큰 짧은 episode 반례 | Teacher-cache lifetime allocation |
| R03 | Cached-autograd graph substitution의 전제와 head pullback 동일성 | Snapshot stale/nonpolicy mutation 반례 | PC correction path |
| R04 | Floating-point perturbation이 comparator·guard decision을 바꾸는 margin 조건 | Sentinel/tie·near-zero direction 반례 | Decision-margin diagnostic와 selective full fallback |
| R05 | 실제 root target의 uncertainty와 teacher disagreement를 분리한 loss 모델 | Imputed visit와 true-Q error를 동일시하는 반례 | Teacher-disagreement 기록과 target-confidence interface |
| R06 | 사전 horizon 정보가 있는 amortization decision과 unknown-horizon fallback | n2 손해, oracle 미래 정보 누출 | Lifetime-conditioned binding |
| R07 | 정확한 retired capsule의 recall·fresh branching을 episode value에 연결 | 오래된 N/W/M2 주입과 stale evaluator 반례 | Value-of-recall 기반 bounded write/read 후보 |
| R08 | 두 pair trace의 representational 정보와 실제 header 도메인의 구현 가능성 | 독립 EMA 분리 witness를 bool/count/timing에 실현할 수 없는 경우 | Realizable-event trace와 paid blind control |
| R09 | Family/route heterogeneity와 clustered observations의 관측량 정의 | Pooled와 macro 부호가 다른156 M/F | Rule/resource-conditioned estimand registry |
| R10 | 선택 후보의 공통 cost·state·gradient 계약과 code handoff | Claim 범위 밖·미해결 항목을 실행 목록에서 분리 | Minimal chosen consumer와 frozen fallback |

R05·R07·R08의 후보가 실질적인 조건을 충족하지 못하면 근거와 반례를 남기고 reserve로 둔다. 주 코딩 산출물인 M→F delivery와 PC를 멈추기 위해 추가 문서 gate를 반복하지 않는다. Sakana CTM/CMM/plastic CTM, SNN, Benna–Fusi에서 가져온 상태식은 formal component로 표시하고, full model implementation 또는 원전 capacity theorem을 주장하려면 실제 구조와 가정을 추가로 만족해야 한다.

### 8.2 Coding loop

| 단계 | 실제 코드·실행 산출물 | 완료 판정 |
|---|---|---|
| C01 | 별도157 worktree, fresh panel generator, exact parent/source contract | 계약된 root·seed·rule counts가 일치하고156 data exclusion 검증 |
| C02 | M student delivery/export/launcher와 F deployment API | 모든 contracted model load·legal decision actual probe, provenance 보존 |
| C03 | `PC` head-autograd cache 및 P/Q 공통 serialization guard | Targeted edge와 actual API 비교; bytes 차이는 그대로 기록 |
| C04 | Fresh teacher F/M/G targets, all23 lanes의6arm student fit |414 fit 제안이 확정되었다면 해당 reconciliation, raw gradients·loss·model archives |
| C05 | Four-scope binding complete-cost sessions와 horizon 실험 | Whole-boundary accounting, resource별 결과, parity가 약속된 비교 검사 |
| C06 | 모든 compatible external engine/model adapter와 actual budget telemetry | Readiness와 실제 matched/unmatched 판정을 별도 기록 |
| C07 | Native M/F, selected correction contrast, external games | 실제 W/D/L/unknown·eligibility·opening/color·CPU 결과 보존 |
| C08 | Frozen analyzer·source-bound harness credit·mutation rescue 분석 | Reconciliation, duplicate credit0, 현재20후보와 과거 catalog 범위 구별 |
| C09 | 독립 유도/수치/해석 검토와 완결 보고서 | 실제 코드 문제·결론 수정 반영; 추가 실험이 없으면 반복 감사 종료 |
| C10 | 최종 models·보고서·전체 stage backup/publication/restore | 실제 commit/readback·backup-only runtime probes·정리 receipt |

단계별 새 후보는 모두 생산 code로 승격할 필요가 없다. 반례로 기각한 후보의 좋은 component는 lineage와 실패 원인을 유지한 mutation으로 남긴다. 성공한 code consumer를 source/실행 결과에 연결하는 것이 이 loop의 완료 조건이며, 후보 수나 문서 수를 늘리는 것 자체가 아니다.

## 9. MathHarness와 이전 실패의 재사용

157의 prior는156 `FINAL_RESEARCH156.json`이 가리키는 최종20후보/9event state의 실제 bytes를 부모로 둔다. 현재 보고서 작성 시 본15후보 snapshot을 최종20후보 state로 오인하지 않는다. 실제 9개 event는156 evidence이므로157에서 다시 새 관측으로 credit하지 않는다.

새 credit context는 panel·source/binary·rule/resource·scoring identity를 가진다. 동일 raw component를 contrast 이름만 바꾸어 재사용하는 것은 새 evidence가 아니다. Cost·learning·strength namespace는 분리한다. Strength interval이0을 포함할 때0credit을 주었던156의 규칙을 결과를 본 뒤 느슨하게 바꾸지 않는다. 규칙을 바꿀 과학적 이유가 있으면 scoring identity부터 새로 고정하고 old/new 결과를 혼합하지 않는다.

이전1,071 contexts와791 payload identities를 전부 whole algorithm으로 실행했다고 주장하지 않는다. 779 numeric-only contexts, 212 substantive resolved, 40 embedded final-only,20 unresolved라는 복구 범위를 보존한다. M teacher component는 online M의 실패를 지운 부활이 아니라 offline training consumer로의 별도 mutation이다. Q는 discarded D의 학습 신호를 무비판적으로 되살리는 방식이 아니라 post-base guard와 실제 serialization 검사를 가진 구체적 consumer로 비교한다.

새 mutation의 최소 record는 parent payload/source identity, 보존할 component, 원 실패 원인, 변경한 equation/code, 실제 consumer, cost/learning/strength 결과, 미실행 범위다. 3,220개의 future argument object는 실제 실행 수로 올리지 않는다. 사용할 때마다 source와 resource를 고정한 actual run으로 전환한다.

## 10. 백업·게시·완료 조건

각 R/C 단계는 사용자가 지정한 백업·게시 흐름을 따른다. Stage source·유도·수치 증거를 먼저 materialize하고, 현재 수정 파일 identity와 drift anchor를 기록한 뒤 backup verification과 게시 receipt를 남긴다. Source snapshot의 성공과 외장 복원 가능성을 같은 것으로 표시하지 않는다.

중복 정리는 새 검증된 replacement와 ancestry가 확인된 cumulative backup에 한정한다. Historical manifests, 실패 raw logs, source-bound receipts 및 유일 payload는 보존한다. Full readback을 생략하고 변경되지 않은 stat 정보를 재사용한 중간 mirror는 그 narrower contract를 기록하며, 최종 외장 full verification과 실제 backup-only runtime probe를 대신하지 않는다.

최종 산출물은 `PLAN157`, panel/seed/rule registry, source/binary manifest, teacher targets, all student models 및 gradient archives, complete-cost pairs, native/external outcomes, reconciled `RESULTS157`, harness update, mutation closure, `REPORT157`, 배포 launcher/model manifest, 20stage publication ledger, 실제 restore/cleanup receipt다. 파일 이름은 R10 실제 source layout에서 확정한다.

핵심 성공은 새 모델의 실사용 가능성, cache와 numerical path를 분리한 코드, 모든 계약된 lane에 대한 실제 학습·대국·비용 결과다. 강도 개선이 재현되지 않으면 그 결론을 그대로 남기고, 비용·정확성 성과와 실패한 성능 가설을 분리한다. 최종 보고는 무엇이 실행됐고 어떤 claim이 남았는지 실제 receipt를 기준으로 끝낸다.
