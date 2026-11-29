# Quartz Origin90 — 이론에서 실제 실행 비용까지

2026-11-30 KST. Parent: `3b038d62b2785a3a203a9dbda1fabd716693e46b`.
Research branch: `research/quartz-origin90-occupancy-20261130`.

## 결과와 결정

이번 주기는 이론 R1–R10, 구현 C1–C10으로 구성했다. 핵심 산출물은 **동일한 탐색 결정을 더 적은 CPU·할당·출력 비용으로 실행하는 opt-in compact 경로**, 그리고 **실제 정책의 점유 상태와 후속 정책을 명시하는 종국 반사실 수집·학습 코드**다. 본 보고서의 수치는 실행한 원자료와 최종 감사 결과를 사용한다.

- **채택:** `compact90` 실행 경로. 384개의 대응 대국에서 Python GEOM / full native / compact native의 착수, 경로, cache receipt, physical NN 및 종국 결과가 일치했다. Compact는 full native 대비 자기 차례 CPU 비용을 12.4036% 줄였다. NN 호출은 동일하다.
- **유지:** TRAIN/CAL에서 선택된 정책은 GEOM이다. 새 categorical·joint·robust rescue gate의 개선은 확인되지 않았다. 이 결과를 바꾸려고 holdout으로 재선택하지 않았다.
- **다음 개발 대상으로 보존:** frozen FULL_G 비교군의 실제 대국 개선 신호. GEOM 대비 score +1.5625 pp, signed payoff에서 NN 비용을 뺀 효용 +0.0259896/game. 이 비교는 14-arm 패널의 보정하지 않은 marginal 결과다.
- **승격하지 않음:** native mutation M90_3, 그리고 Rapfi의 Q64·ADAPT를 공동 30% 절감/비열등성 달성 후보로 보는 주장. 후자의 단일 패널에서 공동 기준은 통과하지 못했다.

근거: [AUDIT90.json](AUDIT90.json), [RAPFI_AUDIT90.json](RAPFI_AUDIT90.json), [REVIEW90.md](REVIEW90.md), [EXECUTION90.md](EXECUTION90.md).

## 1. 실험 대상과 측정량

작은 신경망 패널은 기존에 훈련된 세 checkpoint를 그대로 사용한 **7×7, 4목 규칙**이다. 이름 `gomoku7`을 표준 15×15 오목과 혼동하지 않는다. 각 Quartz 정책은 같은 checkpoint를 쓰는 B32 baseline MCTS와 대국했다. Seed label은 101, 41, 211이며, checkpoint의 실제 학습 provenance와 SHA-256은 [PLAN90.json](PLAN90.json)에 고정했다. 이번에 evaluator 신경망을 재훈련하지 않았다.

별도 Rapfi 패널은 **15×15 freestyle**이다. Q64, Q96, ADAPT 모두 동일한 frozen Rapfi NNUE evaluator를 쓰고 B128과 대국했다. ADAPT의 기존 table도 재학습하지 않았다. [RAPFI_PLAN90.json](RAPFI_PLAN90.json)에 binary, bridge, model/config/NNUE asset을 묶었다.

점수는 `score=(Y+1)/2`, signed payoff는 `Y∈{-1,0,1}`이다. 이론적 계산 가격은 `λ=0.01` signed payoff / 자기 physical NN call이며, `J=E[Y−λ N_own]`이다. 상대의 NN 비용도 실제 실행량에는 포함하지만 해당 플레이어의 이 효용에는 넣지 않는다. 따라서 효용 차이는 반드시 `2×score 차이−0.01×own NN/game 차이`다.

CPU/wall/응답 bytes 표는 **자기 차례의 root 실행량을 대국당 합산**한 값이다. 상대 B32 실행을 포함한 전체 대국 경과시간이 아니다. CPU는 Python과 자식 Rust process 시간을 포함하며, response bytes는 기록된 프로토콜 출력이다.

### 실제 계산량

| 작업 | 완료 종국 게임 | 실제 evaluator calls | 비고 |
|---|---:|---:|---|
| SMOKE | 19 | 1,032 NN | 수집·정수 항등식 연결 확인 |
| TRAIN | 885 | 51,762 NN | 16 families, 72 eligible roots |
| CAL | 435 | 22,646 NN | 8 families, 35 eligible roots |
| TEST | 828 | 44,319 NN | 16 families, 63 eligible roots |
| NN ARENA | 5,376 | 246,230 NN | 64 families × 3 checkpoints × 2 seats × 14 policies |
| LIVE root 검사 | — | 148 NN | 50 roots, 네 실행 표현 비교 |
| Heap profiler용 실제 응답 기록 | — | 12 NN | 이후 replay는 새 NN 추론이 아님 |
| Rapfi ARENA | 384 | 694,540 NNUE | 64 families × 2 seats × 3 policies |

완료 종국 게임은 **7,927**개다. NN 호출은 **366,149**, Rapfi NNUE 호출은 **694,540**이다. 합계 **1,060,689**는 이질적인 evaluator 호출 횟수의 합일 뿐, 동일 비용의 연산 단위로 해석하지 않는다. 원시 receipt·checkpoint·resource 범위는 [EXECUTION90.json](EXECUTION90.json)에 있다.

NN 실험은 worker 6개, Rapfi는 2개, BLAS/OMP thread는 1개로 실행했다. 고정된 NN은 CPU에서 사용했다. 실제로 사용하지 않은 GPU 처리량이나 추가 훈련을 성과에 포함하지 않는다.

## 2. 이번에 유도하고 구현한 연결 관계

### 2.1 계산 비용을 포함한 두 성능 차이 항등식

유한 horizon, 같은 초기 분포·evaluator·opponent, 결정에 필요한 전체 상태를 가정한다. 상태는 history, acting seat 및 유지되는 search/evaluator state를 포함한다. 하나의 macro-action은 탐색 비용을 지불한 뒤 보드에 두는 수다. 종국은 더 이상 비용이 없는 absorbing state다.

`π=GEOM`, `ρ=frozen FULL_G`로 두고

\[
V_t^\pi(x)=\mathbb E_\pi\!\left[Y-\lambda\sum_{s\ge t}N_s\mid X_t=x\right],\qquad
Q_t^\pi(x,a)=-\lambda n(x,a)+\mathbb E[V_{t+1}^\pi(X')\mid x,a]
\]

로 정의한다. 같은 초기 분포에서

\[
J(\rho)-J(\pi)
=\sum_t\mathbb E_{d_t^\rho}[Q_t^\pi(X_t,\rho(X_t))-V_t^\pi(X_t)]
=\sum_t\mathbb E_{d_t^\pi}[V_t^\rho(X_t)-Q_t^\rho(X_t,\pi(X_t))].
\]

첫 식은 조건부 기댓값을 취한 `−λN_t+V_{t+1}−V_t`의 망원합이다. 두 번째는 두 정책을 교환하고 부호를 바꾼 식이다. 이로써 **GEOM이 실제 방문한 모든 자기 차례**에서도 두 첫 선택 뒤에 FULL_G를 따라 종국까지 진행하면 전체 정책 차이를 복원할 수 있다. 이는 기존 performance-difference 원리의 유한 horizon·계산 비용 형태이며, lemma 자체의 새 발견을 주장하지 않는다.

이번 결정론적 실험에서는 다음 정수식을 직접 확인했다.

\[
\sum_{t\in\text{GEOM own turns}}
\bigl(100\Delta Y_t-\Delta N_t\bigr)
=100(Y_{\rm FULL\_G}-Y_{\rm GEOM})-(N_{\rm FULL\_G}-N_{\rm GEOM}).
\]

`ΔN_t`는 첫 root 비용과 그 뒤 자기 continuation 비용의 차이를 모두 포함한다. 두 방법이 같은 수를 두었어도 추가 계산 비용은 지우지 않는다. Proof/common-stage4를 0으로 처리한 경우는 수·비용·후속 상태의 일치를 검사했다. 확률적 evaluator/opponent에서는 기댓값 정리가 남지만, 단일 대국의 정수 등식은 일반적으로 보장되지 않는다.

**검증:** TRAIN/CAL/TEST의 240 episodes, 자기 차례 649개 전체에서 잔차 0. 170개는 실제 라벨 수집 roots, 479개는 확인된 zero contribution이다. 별도 rational fixtures에서 양방향 항등식 각각 352회도 정확히 확인했다. 구현은 [collect90.py](collect90.py), [common90.py](common90.py), 최종 재구성은 [audit90.py](audit90.py)다.

### 2.2 한 번의 rescue와 반복 정책을 구분하는 학습 표적

한 번만 rescue한 뒤 GEOM으로 돌아오는 개입의 라벨은 GEOM continuation으로 정의한다. 반복 FULL_G 정책을 GEOM 점유 상태에서 평가하는 망원합에는 FULL_G continuation을 쓴다. C0 continuation은 민감도 진단이다. 서로 교환해 학습하면 `+0.99`가 `−0.01`로 바뀌는 유한 반례가 존재한다. 점유 분포를 바꿔 `+0.8`이 `−0.8`이 되는 반례도 구성했다.

실제 데이터가 그 반례를 항상 재현했다고 주장하지 않는다. 이번 TRAIN/CAL/TEST의 frozen FULL_G 대국 쌍은 승패가 바뀌지 않았고, 비영 망원합은 비용 차이였다. 반면 TEST에서 GEOM continuation을 그대로 합친 값은 두 episode에서 dual 목표와 달랐다. 전체 ARENA의 다른 64 families에서는 FULL_G의 승패 개선이 관측됐다. 이것은 적은 TRAIN/CAL root 라벨에서 드문 rescue 이득을 포착하는 일이 남아 있음을 보여준다.

### 2.3 Bayesian 공동 payoff/cost 모형

`z_j=ΔY_j−λΔN_j`, posterior `Dirichlet(α)`, `A=Σα_j`, `p_j=α_j/A`에서 posterior random mean `M=Σθ_j z_j`는

\[
m=\mathbb E[M]=\sum_jp_jz_j,\qquad
v=\operatorname{Var}(M)=\frac{\sum_jp_j(z_j-m)^2}{A+1}
\]

를 만족한다. `m>0`일 때 Cantelli로 `P(M≤0)≤v/(v+m²)`이므로 `m>sqrt((1−δ)v/δ)`는 모형 내부의 downside gate다. 구현은 family 전체 likelihood mass를 1로 배분한다. 따라서 이것은 fractional power posterior이며, 같은 opening의 여러 root를 독립 표본 수로 세지 않는다. 불확실성은 유한 support와 명시된 prior에 조건부다.

평균, Cantelli, KL, Gaussian 비교군과 geometry/information/JOINT/ADD/SHRINK 문맥을 실제로 구현하고 fit했다. 값이 0인 미관측 모형의 uncertainty는 선언한 prior에 맞게 1로 바로잡았다. 구현과 회귀 검증은 [policy90.py](policy90.py), [fit90.py](fit90.py), [MODEL_TEST90.log](MODEL_TEST90.log)에 있다.

### 2.4 정보기하·통계물리의 계산 가능한 형태

분포 민감도는

\[
g_\varepsilon=\min_{q:D_{KL}(q\|p)\le\varepsilon}\sum_jq_jz_j
\]

로 정의했다. 내부 해는 `q_j∝p_j exp(−βz_j)`이고, log partition의 1·2차 미분은 각각 `−E_q[z]`, `Var_q(z)`다. 안정적인 shifted exponential과 이분법으로 구현했다. 비상수 유한 support의 작은 `ε`에서는 `m−sqrt(2ε Var_p(z))+O(ε)`가 Fisher 국소 근사다. 이 `ε`는 confidence level이 아니다.

또한 `qg−τ KL(Ber(q)||Ber(p₀))`를 극대화하면 `q*=sigmoid(logit(p₀)+g/τ)`다. 곡률은 `−τ/[q(1−q)]`, Bernoulli Fisher metric은 `1/[p₀(1−p₀)]`이다. `τ`는 효용 단위의 계산적 온도다. 물리적 열욕조나 자연상수의 생략을 가정하지 않는다.

Wolfram symbolic 계산과 독립 numerical grid를 실행했다. KL 예제의 solver 값 `−0.4395892523`은 99,999점 grid의 `−0.43958`와 사전 정한 해상도 오차 내에서 일치했다. [DERIVATION90.md](DERIVATION90.md), [theory90_checks.json](theory90_checks.json), [theory90_wolfram.json](theory90_wolfram.json)에 전제·경계·수치 검산을 보존했다.

### 2.5 FEP/IIT 직관의 제한된 실험

가상의 단위 질량 categorical 관측 하나에 대한

\[
\operatorname{EVSI}=\sum_jp_j\max\!\left(0,\frac{Am+z_j}{A+1}\right)-\max(0,m)\ge0
\]

는 convexity로 유도된다. 실제 family는 상관된 여러 fractional root 라벨을 주므로, 이 식을 family 전체의 정확한 정보가치라고 부르지 않았다. FEP에서 가져온 epistemic intuition은 이 값에 기초한 **TRAIN family 순위 지표**로만 시험했다. 측정된 수집 비용 cap 21,907 아래에서 FIRST/ENTROPY/EVSI는 21,773/21,446/21,873 calls에 해당하는 기록을 각각 선택했고, 모두 CAL 이득 0이었다. 이는 이미 수집한 기록의 replay 비교다.

IIT 관련 직관은 ADD 대 JOINT, 그리고 SHRINK의 predictive-dependence 비교로 제한했다. 계산한 값을 integrated information `Φ`라고 이름 붙이지 않았다. 이번 실제 arena에서 이 categorical 계열은 rescue를 일으키지 않았으므로, 해당 mechanism의 우월성도 반증도 확립하지 않았다.

## 3. 구현상 확정된 개선: compact native

변경된 production 경로는 [k47_nn.rs](../../../src/mcts_server/k47_nn.rs)다. `compact90:true`는 native GEOM 요청에서만 허용한다. Native의 결정을 먼저 계산해 수락된 경우 출력 전용 snapshot 구성을 생략한다. Fallback이나 stage4 callback에는 원래 전체 snapshot을 제공한다. Default full 모드와 frozen `geom89.rs`/`geom89_coeff.rs`의 계산은 유지했다.

출력 전용 객체를 제거해도 search state 전이가 같다는 simulation relation을 귀납적으로 정식화했다. 실제 구현에서는 final path, cache keys/hit indices/counters, native decisions, proof 결과를 보존하고 full/compact를 비교했다.

| 같은 GEOM 결정의 구현 | Score | Own NN/game | Own CPU ms/game | Response bytes/game |
|---|---:|---:|---:|---:|
| Python GEOM | 0.8567708 | 0.9114583 | 5.3533657 | 12,785.29 |
| Full native GEOM | 0.8567708 | 0.9114583 | 4.0102609 | 10,285.86 |
| Compact native GEOM | 0.8567708 | 0.9114583 | 3.5128436 | 5,075.09 |

Compact/full-native CPU 절감은 **12.4036%**, opening-family bootstrap 95% 구간 **[7.6509%,18.7609%]**다. Compact/Python은 **34.3807% [27.3133%,41.3629%]**다. Compact/full-native response bytes 절감은 **50.6595%**다. 세 표현은 모든 384 대응 대국에서 실제 경로까지 일치했다. Native fallback 0회의 실대국만으로 fallback 동등성을 주장하지 않으며, 별도 protocol fixtures가 모든 fallback 단계 0/1/2/4를 실행했다.

Heaptrack은 실제 NN 응답을 기록한 8개 고정 roots를 모드별 100회 replay했다. Whole Rust process의 allocation은 **602,612 → 301,313**, **49.9988% 감소**였다. Peak heap 출력은 189.18K → 151.18K다. Startup·tree/cache·protocol은 포함하고 Torch allocator는 제외한다. 반복 800 roots/mode를 새로운 독립 대국이나 새 inference로 세지 않았다. [native90/HEAP90.json](native90/HEAP90.json).

실제로 통과한 주요 검증은 Rust tests **678 passed, 0 failed, 89 ignored**, protocol 6 cases, invalid compact requests 4개, LIVE 50 roots, actual smoke, 전체 arena parity다. Ignored 89개를 통과한 테스트로 세지 않는다. [native90/TEST90.log](native90/TEST90.log), [native90/PROTOCOL_GREEN90.log](native90/PROTOCOL_GREEN90.log).

## 4. 정책 대국 결과

각 arm은 같은 384 opening/checkpoint/seat 조합에서 B32와 대국했다. Opening family 64개를 재표집하고, 한 family의 세 checkpoint와 양쪽 seat를 함께 묶었다.

| 정책 | 승–패 | Score | Own NN | Own NN/move | GEOM 대비 priced utility/game |
|---|---:|---:|---:|---:|---:|
| GEOM / NATIVE / COMPACT | 329–55 | 0.8567708 | 350 | 0.3064799 | 0 |
| KX5 | 332–52 | 0.8645833 | 1,585 | 1.4164433 | −0.0165365 |
| FULL_G | 335–49 | 0.8723958 | 552 | 0.4897959 | +0.0259896 |
| GAUSS | 334–50 | 0.8697917 | 810 | 0.7111501 | +0.0140625 |
| M90_3 | 315–69 | 0.8203125 | 4,196 | 2.8818681 | −0.1730729 |

JOINT, ADD, SHRINK, CANTELLI, KL, NOINFO, EVOLVED의 score·own NN은 GEOM과 같고 recorded rescue는 0이다. FULL_G는 57회, GAUSS는 116회 rescue했다. 새로운 모델의 선택은 CAL에서 GEOM으로 고정했고, comparator의 결과를 보고 이 선택을 바꾸지 않았다.

FULL_G score 차이의 95% 구간은 **[+0.520833,+2.864583] pp**다. Own NN/game은 57.7143% 늘었다. Signed payoff 합 차이 12에서 추가 own NN 202의 비용 2.02를 빼면 총 효용 차이는 정확히 **9.98**, 게임당 **0.0259896 [0.0049733,0.0518763]**다. GAUSS의 효용 구간 **[−0.0111465,+0.0408861]**은 0을 포함한다.

FULL_G의 Bayesian-bootstrap positive utility 비율은 **0.99875**였지만, 이는 관측한 64 families의 가중치를 바꾼 조건부 계산이다. 4,000회 재표집과 14-arm marginal 구간을 모집단의 확실성이나 다중비교를 교정한 승격 근거로 사용하지 않는다.

GEOM/compact의 KX5 대비 NN/move 절감 **78.3627%**는 기존 GEOM 정책 차이까지 포함한 비교다. 이번 compact 구현의 추가 NN 절감은 **0%**다. 또한 KX5 비교는 원래 목표의 `A1_legacy_base` 비교를 대체하지 않는다.

### Rapfi 확인 패널

| 정책 | 승–무–패 | Score | Own NNUE/move | Q96 대비 절감, 95% CI | Score 차이, 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| Q96 | 61–2–65 | 0.484375 | 56.42537 | reference | reference |
| Q64 | 60–2–66 | 0.4765625 | 39.60518 | 29.8096% [21.1805,37.4926] | −0.78125 [−6.640625,+4.296875] |
| ADAPT | 61–3–64 | 0.48828125 | 42.30058 | 25.0327% [16.0382,33.6895] | +0.390625 [−5.078125,+5.46875] |

둘 다 **30% 절감과 score margin −5 pp 비열등성**의 공동 95% 근거를 확보하지 못했다. ADAPT의 하한이 −5.078125 pp라는 사실을 반올림으로 통과시키지 않았다. 관측 family에 조건부인 Bayesian bootstrap의 공동 사건 확률은 Q64 0.448, ADAPT 0.11175다.

64 새 family와 과거 6,350 family의 canonical 중복은 0이다. 모든 9,982 move receipt, 4,098 proof receipts, 7,595 vote/wave receipts, 80,093 waves와 실제 NNUE 비용을 감사했다. Rapfi receipt에는 per-leaf cache-key log가 없으므로 그 검증을 했다고 주장하지 않는다. [audit_rapfi90.py](audit_rapfi90.py).

## 5. MathHarness 누적 데이터가 실제로 바꾼 것

사용자가 제공한 MathHarness General 3.1.0 ZIP의 SHA-256은 `937ddfd13e860162e6bf454d0b3178c64d34a59de5c0d1df98dc513020f678ee`다. 원본 `_lexicase`, `_cross`, `_mutate`와 추출 함수의 byte identity 및 30,000개 동작 비교를 확인했다. 원본 selftests 33+16과 protected 53개도 실제 통과했다.

Origin89까지 누적된 **1,282 roots, 330 opening families, 108,066 native program labels, 100 parents**로 family-balanced gene credit을 다시 계산했다. `n/(n+8)` shrinkage 뒤 clipped exponential로 proposal multiplicity를 갱신했다. RETAIN **26→28**, FOCUS **8→7**, PREC **8→7**이며 나머지 평균·weight도 기록했다. 이는 원본 MathHarness Beta proposal updater와 구별되는 Quartz adaptation이고, causal gene effect 추정이나 pretrained NN weight 변경은 아니다.

| 실제 새 native child | 재조합 부모 | 실행한 genes |
|---|---|---|
| M90_0 | M88_1 × M85_1 | JSD, RETAIN, SUSC, RESID |
| M90_1 | M87_2 × M87_4 | VOTE, SUSC, FISH |
| M90_2 | M86_0 × M89_3 | JSD, FISH, NOVEL, RETAIN |
| M90_3 | M88_2 × M89_5 | GEOM, RESID, RETAIN |
| M90_4 | M79_5 × M89_5 | JSD, DUAL, SHRINK, RESID, RETAIN |
| M90_5 | M89_4 × M85_1 | NOVEL, FISH |

여섯 후보 모두 새 TRAIN/CAL/TEST의 170 roots에서 실제 search를 수행했다. **1,020 native program 실행**이며 smoke 12개는 별도다. 약한 부모 M89_5의 RETAIN component도 재조합해 시험했다. M90_3는 CAL에서 native 후보 중 선택되어 arena에 들어갔지만, 전체 정책은 GEOM보다 score가 낮고 비용이 컸다. Component를 보존하는 것과 실패한 전체 정책을 승격하는 것을 구분한다.

모형 쪽에서도 10개 고정 사양과 3개 GA descendant를 fit했다. TRAIN family OOF, CAL 선택, pretest freeze 후 untouched TEST/ARENA 순서를 지켰다. [history90.py](history90.py), [GA90.json](GA90.json), [MODEL90.json](MODEL90.json), [MATHHARNESS90.md](MATHHARNESS90.md).

새로운 170개의 정책 일치 라벨은 다음 주기의 typed development 입력으로 남긴다. 이번 holdout 결과를 현재 모델에 다시 학습시킨 뒤 같은 시험을 반복한 것처럼 보고하지 않는다.

## 6. 독립 검토와 주장 상태

한 번의 fresh read-only C09 검토에서 source/locks/raw point quantities를 독립 재구성했다. 세 가지 수정 사항은 mixture EVSI 철회, acquisition cap의 정확한 설명, no-data uncertainty 수정이다. 모두 해당 범위만 재검증해 닫았다. 최종 model/policy/fit은 pretest C07F와 byte-identical이다. 별도 좌표 기반 규칙 판정기로 TEST와 arena 종국도 확인했다. 추가 검토 반복이 요구되는 미해결 구현 결함은 없다. [REVIEW90.md](REVIEW90.md).

| 주장 | 상태 |
|---|---|
| 조건을 명시한 양방향 cost-augmented PDL | derived; rational fixtures numerically checked |
| 전체 GEOM occupancy에서 정확한 deterministic 망원합 | implementation-verified, 240 episodes |
| Compact가 frozen GEOM 선택과 실제 NN 비용을 보존 | implementation-verified, source argument + finite fixtures + 384 pairs |
| 측정한 host/panel의 compact CPU·allocation 개선 | empirical, 범위와 재표집 단위 명시 |
| 새 TRAIN/CAL rescue learner의 성능 개선 | not established; selected GEOM |
| Frozen FULL_G의 비용 대비 이득 | empirical descriptive signal; 다음 독립 개발/확인 대상 |
| FEP acquisition 또는 IIT-inspired dependence의 우월성 | unresolved, 이번 비교로 확립하지 못함 |
| 원래 A1_legacy_base 대비 30% NN/move 절감 | unresolved; 다른 reference와 대체 금지 |

새로운 strong no-go는 없다. 현재 비교에서 효과가 없거나 조건을 통과하지 못한 결과를 전체 이론의 불가능성으로 확대하지 않는다.

## 7. 단계·복구·재현

이론 단계별 산출물은 R01 contract, R02 verified reuse, R03 definitions, R04 constructions/mutations, R05 derivations, R06 independent checks, R07 discriminating calculations, R08 admission, R09 interfaces, R10 coding transition이다. 구현 단계는 C01 baseline, C02 source map, C03 numerical design, C04 frozen DAG, C05 code, C06 tests, C07 actual experiments, C08 analysis, C09 independent review, C10 closeout이다. C07F는 중간 model/plan freeze checkpoint다. 모두 [stages](stages)에 별도 기록했다.

`publish90.py`는 단계별 commit 후 Origin89를 prerequisite로 하는 누적 Git bundle을 생성·검증하고, 연구 branch를 push한 뒤 remote SHA equality를 확인한다. 새 bundle 검증과 게시 확인 뒤에만 이전 동일 주기의 중복 bundle을 삭제한다. 원래 Origin89 고유 backup과 실행 binary/model 근거를 보존한다. Final C10에도 같은 절차를 적용하며, 최종 receipt의 권위는 backup의 `LATEST.json`, `STAGE_RECEIPTS.jsonl`, `CLEANUP.jsonl`이다. Main branch merge는 이번 산출물에 포함되지 않는다.

연결된 실행 환경에서 결과를 재집계하는 명령은 다음과 같다. 데이터 생성기는 immutable shard 존재 시 중단하므로 실험을 다시 생성하려면 새로운 run directory와 plan을 사용해야 한다.

```bash
cd /home/cosmosapjw/quantum/research/quartz_origin77_context_20261129/docs/research/quartz_origin90_occupancy_20261130
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/wssg_p2_full_20261120/venv/bin/python audit90.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/wssg_p2_full_20261120/venv/bin/python audit_rapfi90.py
```

실행 binary SHA-256은 `c703940728ad620ca6d94d4b7df1b5e7abda3c1540297c5c70590a9cb1e89372`다. `BINARY90.json`, `INPUT90.json`, checkpoint/plan/lock 및 archived raw shards를 함께 사용해야 한다. 원시 로그의 공백만 정규화한 경우 raw gzip과 [LOG_NORMALIZATION90.json](LOG_NORMALIZATION90.json)을 보존했다.

## 8. 역사적 목적과 다음 단계

원 repo의 세 시점과 P1–P4 비교는 [DRIFT90.md](DRIFT90.md)에 있다. 계산당 기대 decision-loss 감소라는 목적은 occupancy/continuation 라벨과 실행 가능한 utility gate로 이어졌다. CPU 개선은 P4의 실질적인 구현 성과지만 P2의 NN 효율 목표로 바꾸어 부르지 않는다. 물리학적 형식은 실제 계산식과 falsifiable ablation으로 사용하며, statistical signature를 직접 점수로 최적화하지 않는다.

다음 주기는 **FULL_G의 드문 유익한 개입을 검출하는 실제 학습 표적**, **동일 frozen FULL_G 결정의 compact/native 실행**, **새 representative holdout에서 비용과 승패의 동시 검증**에 집중한다. 구체적인 파일·전제·수락 기준은 [NEXT90.md](NEXT90.md)에 정리했다. Origin91 실험을 수행한 것으로 기록하지 않았다.

### 참조한 원 문헌

- Kakade & Langford (2002), [Approximately Optimal Approximate Reinforcement Learning](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf): performance-difference의 기초. 본문은 유한 horizon과 own compute cost에 맞춘 유도다.
- Hay, Russell, Tolpin & Shimony (2012), [Selecting Computations: Theory and Applications](https://proceedings.mlr.press/r10/hay12a.html): 계산을 metalevel action으로 선택하는 이론. 해당 sampling assumptions를 cached NN tree에 자동 이전하지 않는다.
- Sezener & Dayan (2020), [Static and Dynamic Values of Computation in MCTS](https://proceedings.mlr.press/v124/sezener20a.html): 최종 선택할 행동의 품질과 미래 계산의 영향을 computation value로 연결하는 원 논문. 적용 범위는 DERIVATION90의 source mapping을 따른다.
- Schulman et al. (2015), [Trust Region Policy Optimization](https://proceedings.mlr.press/v37/schulman15.pdf): occupancy 변화와 KL 제약의 문헌 배경. 여기의 국소 posterior KL gate가 TRPO의 성능 보장을 상속한다고 주장하지 않는다.
