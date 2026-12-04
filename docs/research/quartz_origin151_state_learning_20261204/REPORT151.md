# QUARTZ Origin151 — 상태·학습·계산비용 연구 결과

2026-12-04, Asia/Seoul. 기준 저장소 cosmosapjw-quantum/quartz. 이론 R01–R10과 코딩 C01–C10 한 회차의 결과이며, 과거 중간점검 결과를 유지한 독립 branch에서 수행했다.

## 1. 결론과 결정

**LC151은 S5R의 학습 손상을 완화했지만 matched baseline B보다 우수하다는 근거는 아직 없다. NN7 C3LI의 탐색 이점은 관측됐고, C3LI teacher 데이터 자체의 학습 이득은 확립되지 않았다. 큰 Go로 옮긴 full-meta의 총 계산비용이 지나치게 커서, 별도의 비용 controller는 23개 설정 모두 baseline으로 라우팅했다.**

이번에 구현·실행한 것은 typed native state/history API, 잘못된 terminal 판정 수정, 같은 상태의 표적 차이를 사용하는 LC151 learner, 전체 pipeline 비용을 지불하는 별도 metacontroller, 실제 소규모 NN 학습과 후속 대국, component 중복을 제거한 MathHarness다. 모든 후보가 구현되었거나, 게임 전반에서 성능이 향상되었다는 뜻은 아니다.

Native B를 기본 비교대상으로 유지한다. LC151은 조건부 복구 후보로, NN7 C3LI는 해당 evaluator/게임 범위의 탐색 후보로 보존한다. 다음 개발은 root-guard-only 대조군, 균형 잡힌 정보성 표적, 계산비용을 절감하는 controller에 집중한다. 실제 실행할 다음 계획은 [NEXT151.md](NEXT151.md)에 있다.

## 2. 실제 수행량과 평가 범위

| 항목 | 실제 수행 | 해석 |
|---|---:|---|
| Native training | 23설정 × 3arm × 2seed = 138 fits | 48 update slots/fit, 98개 고유 model byte |
| Native 학습 후 대국 | 552 | LC151/B, S5R/B, LC151/S5R 세 contrast |
| NN7 teacher 대국 | 80 | frozen 실제 neural teacher, train/validation용 |
| NN7 training | 6 fits | 326,302 parameters, 48 AdamW updates/fit, 4개 고유 tensor state |
| NN7 학습 후 대국 | 160 | teacher-data, sampler, controller 효과 분리 |
| Cost calibration/heldout | 552 + 828 질의 | 같은 root에서 B/full/route의 실제 비용 측정 |
| Cost route 대국 | 46 | 전부 baseline policy alias, 새 강도 증거0 |
| 외부 엔진 대국 receipt | 68 | 48종국,17수 제한,3외부 엔진 실행 실패 |
| 전체 게임 실행 receipt | 906 | teacher 포함; 위3실패도 실행 기록으로 포함 |

State replay, certificate475개, proof query, timing query, unit test는 대국 수에 합산하지 않았다. 906개 receipt가 독립 표본906개를 뜻하지 않는다. Native23개 설정은 TTT1/Gomoku8/Chess2/Go10/Connect4 1/Hex1의 여섯 family다. 모델·규칙·opening을 공유하는 반복을 그대로 독립 evidence로 세지 않았다.

실제 CPU 환경과 기존 Python venv를 사용했고 GPU 사용을 가정하지 않았다. Native release binary SHA256은 42349b37a0659784408d5939421655b3ac663dbbcd142572e266fa5ec3db4d53이다. 원래 Origin150 binary와 모델·source는 보존했다.

[기계 판독 scorecard](SCORECARD151.json), [정규화 receipt](NORMALIZED_OUTCOMES151.json), [실행 계획과 수정 근거](R10.md), [사전 결과 이전 S5R 수정](C05.md).

## 3. 이론에서 코드로 연결한 핵심

### 3.1 같은 상태의 signed target correction

같은 입력·legal mask·weight를 가진 auxiliary 상태에서 empirical target을 \((q_B,z_B)\), 검증된 target을 \((q_E,z_E)\)라 한다. 한 번의 공유 forward에서

\[
\Delta(\theta)
=\operatorname{CE}(q_E,p_\theta)-\operatorname{CE}(q_B,p_\theta)
 +(v_\theta-z_E)^2-(v_\theta-z_B)^2
\]

를 계산한다. Target은 gradient에서 detach한다. 한 sample의 legal logits \(\ell\)에 대해

\[
\nabla_\ell\Delta=q_B-q_E,\qquad
\nabla_\theta\Delta_{\rm value}=2(z_B-z_E)\nabla_\theta v_\theta .
\]

공유 auxiliary fitting 항이 상쇄되므로 서로 다른 데이터 분포의 loss를 단순히 더하는 것과 구분된다. 이것이 기존 root objective 전체의 완전한 relabeling이라는 주장은 같은 root row와 계수까지 일치할 때만 성립한다. Signed objective 자체는 아래로 유계일 필요가 없으므로 무제한 최소화하지 않았다.

Root empirical risk를 \(R\), \(g=\nabla R\), \(a=\nabla\Delta\)라 놓고, \(g\ne0\)에서

\[
b_0=a-\frac{\min(0,g^\top a)}{\|g\|^2}g,\qquad
b=\min\left(1,\frac{\kappa\|g\|}{\|b_0\|}\right)b_0,\qquad
d=g+\lambda b
\]

로 제한한다. 영벡터 경우는 별도로 정의한다. \(g=0\)이면 correction을0으로 둔다. 실수 연산에서 \(g^\top b\ge0\), \(\|b\|\le\kappa\|g\|\)이므로, step segment에서 \(R\)이 \(L\)-smooth하면

\[
R(\theta-\eta d)
\le R(\theta)
-\left[\eta-\frac{L\eta^2}{2}(1+\lambda\kappa)^2\right]\|g\|^2 .
\]

이는 적절한 step size에서 **현재 training-root risk**를 보호하는 조건부 명제다. ReLU의 전체 공간에 smoothness를 가정하지 않았고, 실제 구현은 grid \([1,.5,.25,0]\)의 finite root-only trial과 corrected trial을 직접 비교한다. \(\kappa=1,\lambda\le.5\), tolerance \(10^{-7}\)을 고정했다. 현재 \(\theta\)에서의 root-only step과 비교하는 것이며 별도로 훈련한 B 전체 trajectory에 대한 지배 정리는 아니다.

Projection/guard는 Origin146에서 재사용했다. 이번 변화는 **같은 상태의 paired signed target difference와 그 연결**이다. Float32의 작은 부호/norm 반올림과 실제 finite-loss guard를 구분했다.

구현: scripts/p2/learning151.py, [train151.py](train151.py). 유도·제약: [R05.md](R05.md), [PROOF_AUDIT151.md](PROOF_AUDIT151.md). 상태: derived / numerically checked / implementation verified, 대국 우위는 아래 실험 범위에서만 판단한다.

### 3.2 GM의 메타인지와 MCTS의 분리

계산 상태 \(z\)에는 native history, tree 통계, evaluator identity, 남은 예산과 이미 지불한 비용을 포함한다. Controller의 action은 게임의 수를 직접 대체하기보다 어떤 계산을 수행하고 언제 중단할지 결정한다. 유한 예산의 정식화는

\[
V_{\rm meta}(z)=
\max\left\{
V_{\rm stop}(z),
\max_u\left[-\lambda_c C(z,u)+\mathbb E[V_{\rm meta}(z')\mid z,u]\right]
\right\}.
\]

Reward는 무차원, \(C\)는 명시한 CPU seconds이며 \(\lambda_c\ge0\)의 단위는 reward/second다. KL을 사용하면 nats와 해당 utility 계수를 구분한다. 위 optimal controller를 완전히 해결했다고 하지 않는다. 구현한 cost151 controller는 calibration에서 관측한 action/NN/whole-pipeline cost에 근거한 보수적 route heuristic이다. 통계적으로 보장된 LCB라는 이름도 붙이지 않았다.

이 구분은 계산이 최종 행동 품질에 미치는 기여를 다루는 [Hay–Russell metareasoning](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2011/Archive/EECS-2011-119.pdf), [Sezener–Dayan의 MCTS computation value](https://proceedings.mlr.press/v124/sezener20a.html), 제어의 기대효용과 노력비용을 구분하는 [Shenhav–Botvinick–Cohen EVC](https://pubmed.ncbi.nlm.nih.gov/23889930/)에 연결된다. QUARTZ가 실제 신경회로와 동등하다는 생물학적 주장은 아니다.

### 3.3 정보·history·비평형 해석의 유효범위

Board 표현 \(B\)가 전체 history \(H\)의 함수이고 \(Y\)가 square-integrable이면

\[
\mathbb E\operatorname{Var}(Y\mid B)
-\mathbb E\operatorname{Var}(Y\mid H)
=\mathbb E\left[\left(\mathbb E[Y\mid H]-\mathbb E[Y\mid B]\right)^2\right]\ge0 .
\]

History가 label ambiguity를 줄일 수 있다는 기반이다. 모든 history feature가 유한 데이터에서 일반화를 개선한다는 명제는 아니다. Native의 history-owned API는 이 정식화의 구현 토대를 만들었지만 NN7은 기존17-plane no-history encoder를 유지했다. Full-history 신경망 이득은 아직 검증되지 않았다.

비평형 관점은 augmented computational state의 유효 확률과정으로 유지한다. 고정 \(K,\pi\)에서의 KL contraction을 changing-tree MCTS의 보편적 Lyapunov 정리로 옮기지 않는다. 측정한 CPU seconds를 joules나 열역학적 entropy production으로 바꾸지 않는다. Original proposal 자체의 문자 그대로의 열역학 우위 배제와도 일치한다.

최신 참고로 [Dam et al.의 Wasserstein MCTS, ICML2025](https://proceedings.mlr.press/v267/dam25c.html)는 Gaussian uncertainty와 stochastic/partially observable MDP의 backup을 다룬다. 그 보장을 adversarial neural game MCTS로 그대로 이전하지 않았다. 2026 문헌의 페이지/PDF version 불일치도 [LATEST_SOURCES151.json](LATEST_SOURCES151.json)에 보존했다. 15개 핵심 원전과 적용 범위는 [THEORY_SOURCES151.json](THEORY_SOURCES151.json)에 있다.

## 4. Native 학습 결과

### 4.1 비교군과 표적 검증

B는 root empirical loss, S5R은 기존 S5 recipe에 동일하게 재검증한 auxiliary support를 적용한 비교군, LC151은 paired contrast와 보호장치를 적용한 후보다. 세 arm은 lane/seed마다 같은 initialization, root targets,48 slots를 사용한다. S5→S5R와 LC/S5R 대조 추가는 새 대국 결과 이전에 기록했다.

475개의 과거 auxiliary를 native history로 재생하고 depth3/node-cap10000 verifier로 확인했다.

- 274 support 유지,201 support의 **엄밀한 확장**.
- 기존545 supported action 모두 optimal로 재증명; 제거·suboptimal 판정0.
- 새1424 optimal action 추가.
- Value 변경0, input 불일치0, verifier unknown/error0.
- 이 자료에서 losing-pass false-win 사례0.

따라서201개 잘못된 label을 고쳤다고 부르지 않는다. 별도로 발견·수정한 Go의 losing second pass 버그가 과거 학습 부진의 원인이었다고도 단정하지 않는다. Fit에 실제 남은 auxiliary는324개이며 value는+1이319개,-1이5개다.

### 4.2 대국 결과

각 contrast는184개의 raw receipt다. Go19 세 규칙에서 empty auxiliary 때문에 model byte가 같은24개를 제외한160개를 아래에 보였다. Search는 두 측 모두 같은 native B-search, cap16이다.

| 후보 / 비교군 | 승 | 무 | 패 | 미종국 | 고정 패널 score 범위 |
|---|---:|---:|---:|---:|---|
| LC151 / B |56|4|57|43|0.36250–0.63125|
| S5R / B |45|4|82|29|0.29375–0.47500|
| LC151 / S5R |93|4|42|21|0.59375–0.72500|

\(N=W+D+L+U\)일 때 범위는 \([(W+D/2)/N,(W+D/2+U)/N]\)이다. Confidence interval이 아니다. 고정 패널에서는 S5R이 모든 censor를 이겨도 B 아래이고 LC151이 모든 censor를 져도 S5R 위다. LC151/B 우위는 식별되지 않는다.

46개 native initial root 중 한 TTT root가 과거 test와 중복이었다. 새 결과로 opening을 바꾸지 않았고 해당12개 contrast-game을 제외한 sensitivity를 별도로 계산했다. LC/B 범위0.35897–0.63462, S5R/B0.28846–0.47436, LC/S5R0.59615–0.73077로 결론은 유지된다. 알려진 중복에는 새 empirical credit을 주지 않았다.

| Family: LC151/B | 승 | 무 | 패 | 미종국 | model alias 제외 수 | 고정 패널 score 범위 |
|---|---:|---:|---:|---:|---:|---|
| TTT |2|4|2|0|0|0.5000|
| Gomoku 8설정 |30|0|34|0|0|0.46875|
| Chess 2설정 |1|0|2|13|0|0.0625–0.8750|
| Go 10설정 |15|0|11|30|24|0.26786–0.80357|
| Connect4 |4|0|4|0|0|0.5000|
| Hex |4|0|4|0|0|0.5000|

![Native finite-panel censor bounds](OUTCOME_BOUNDS151.svg)

계산한 범위는 고정된 두 opening seed의 반복 패널을 기술한다. 규칙 variant와 seed/color 반복을 별개 family의 확증으로 확대하지 않는다.

### 4.3 학습 비용과 guard

| Arm | CPU seconds | 실제 forward rows |
|---|---:|---:|
| B |2.3874|107,636|
| S5R |2.5114|138,740|
| LC151 |11.3519|345,846|

LC/B CPU 약4.75배, forward rows 약3.21배다. LC nonempty1920 step 중 correction1393회 채택, root backtrack474회, finite guard tolerance 위반0이었다. Projection의 float32 최소 dot은-4.083e-7, squared norm ratio 최대1.0000001205였다. 학습 손실의 finite 검증 성공을 exact floating-point 부등식으로 바꾸지 않는다.

현재 LC에는 root-step search와 correction이 동시에 있으므로 S5R 대비 개선의 원인을 signed correction 하나로 분리하지 못했다. 바로 다음 비교군이 root-guard-only인 이유다.

## 5. 실제 소규모 NN7 학습과 후속 대국

기존64-filter/4-block/17-plane network를 실제로 학습했다. 모델326,302 parameters, seed1516101/1516103, same initialization,48 AdamW steps, batch64,lr0.001이다. A1 teacher/C3LI teacher/C3LI teacher+balanced sampler 세 arm으로6 fits를 수행했고 각 fit의 실제 sample presentations는3072개다.

32 train/8 validation/8 play opening family를 결과 이전에 고정했다. 각 teacher의 matched train은194 rows,194 orbit이며 모든 multiplicity가1이다. 이 때문에 balanced sampler는 사전 fallback대로 row sampler와 같은 순서·sampling·RNG를 사용했고 BN buffers를 포함한 tensor state가 일치했다. 파일 provenance가 달라 .pt file bytes가 달라도 tensor identity는 같다.

| 효과 | 평가 방법 | 실제 결과 | 판정 |
|---|---|---|---|
| Teacher 데이터의 학습 효과 | 양쪽 모두 A1 search, C3LI-trained vs A1-trained |14승18패/32국|개선 미확립|
| Sampler 변경 | 같은 search와 tensor-identical 모델 |형식상16승16패/32국|null control, 새 성능 credit0|
| C3LI search 효과 | 동일 trained checkpoint, C3LI vs A1 |60승4패/64국, 고유4 tensors|이 고정 NN7 패널에서 긍정적|
| Balanced checkpoint의 controller 반복 | 위와 tensor-identical한2개 model 반복32국 |별도 raw 유지|독립 증거에서 제외|

160개 post game 모두 자연 종국이다. 독립 opening cluster는8개이며 model seed/color 반복은 그 안에 묶는다. 1167개 post-play decision state 재생에서 train/validation orbit collision0을 확인했다. Teacher별 validation은 서로 다른 trajectory/target이므로 서로의 validation loss 숫자만 비교해 공통 test 이득을 주장하지 않는다.

고유 checkpoint의 controller 패널에서 physical rows는 C3LI5627/A112561, 비율0.44797이다. Move 수는241/213이며 rows per move 비율0.39593이다. 이는 관측된 서로 다른 대국 trajectory의 비용이고 동일 root에서의 고립된 속도비는 아니다. Nominal cap64는 같지만 adaptive stopping 때문에 실제 compute는 다르다.

## 6. 별도 controller와 실제 총 계산비용

Frozen historical B1507 SmallNet을 lane마다 고정하여 native baseline_PUCT/full_meta23_transfer를 비교했다. Transfer는 root Win/Win3/Block/Lost와 internal flags23/strict lock을 포함하지만 historical NN7 A1/C3LI와 byte identity는 아니다.

Calibration552질의 이후 route를 동결하고 heldout828질의와46대국을 수행했다. 92 archived root의 x256/legal-list identity가 일치했고,92 prospective heldout root는 지정 과거 panel과 exact input/history 중복이 없었다. 모든 symmetry orbit이나 전체 과거 자료에 대해 독립이라는 뜻은 아니다.

| Heldout 설정 | full-meta / B complete-CPU 비율 |
|---|---:|
| TTT |0.6932|
| Connect4 |0.7308|
| Hex5 |1.5221|
| Gomoku7 |1.5995|
| Chess / Chess960 |2.9455 / 3.2279|
| Go5 |4.8307|
| Go9 CN/JP/KR |34.7583 / 32.3505 / 23.7453|
| Go13 CN/JP/KR |72.0834 / 59.1439 / 75.3012|
| Go19 CN/JP/KR |135.4164 / 148.0535 / 142.3035|

Gomoku15 variants도 약5.16–12.82배로 불리했다. Gate는 median saving뿐 아니라 각 calibration root의 비악화, 선택 일치, 추가 NN calls와 lookup 비용도 요구했다. TTT/C4의 중앙 경향상 savings만 보고 사후 조건을 완화하지 않았다. 모든23route가 B를 선택했다.

Heldout276쌍에서 baseline/route의 action, 전체 policy, iterations, NN calls가 같았고46대국의23 color pairs는 typed sequence가 같았다. 이46국은 baseline보다 빠르거나 강해졌다는 증거가 아니다.

Pipeline CPU 합계128.156초, native 전체 수명+wrapper run block132.642초, 전체 run wall131.679초다. Physical evaluator calls70,023회다. Native process CPU와 wrapper CPU를 더하고 handler/search clocks는 부분집합으로 두어 이중 합산하지 않았다. 준비·startup·최종 직렬화 중 측정 scope 밖인 부분을0으로 간주하지 않는다.

[비용 audit](COST151_AUDIT.md), [실제 비용 데이터](COST151_AUDIT.json).

## 7. 외부 엔진과 heterogeneity

기존 inventory의 독립 엔진5종 Stockfish/GNU Go/Rapfi/MoHex/Pons와 OpenSpiel을 모두 사용했다. Native23설정 중 외부 규칙 대응이 확보된17설정에 대해 두 색×두 native arms=68국을 실행했다. Native model은 frozen B1507이며 새 LC151의 외부 평가로 오인하면 안 된다.

| Family / 상대 | 승 | 무 | 패 | unresolved |
|---|---:|---:|---:|---|
| TTT / exact OpenSpiel |0|2|2|0|
| Gomoku / Rapfi |0|0|20|0|
| Chess·Chess960 / Stockfish |0|0|8|0|
| Go / GNU Go |2|0|9|17 ply censor|
| Connect4 / Pons |2|0|2|0|
| Hex5 / MoHex |0|0|1|3 SIGSEGV|

Budget은 native cap16, Stockfish512nodes, Rapfi100ms/1thread, GNU level1, MoHex128games/max1s, Pons query6s이며 동등 compute로 간주하지 않는다. CPU/call receipt는 실패한 MoHex 게임에서 수행된 native work까지 보존했다.

네 승리는 모두 **상대 search0회**인 조건부 시작국면 conversion이다. Go5는 opening에 White pass가 포함되어 다음 pass로 종료됐고 C4는 한 수로 이겼다. 일반적인 engine 경쟁력으로 세지 않는다. 실제 empty-board TTT에서 baseline은 양쪽 색 모두 패배,full transfer는 양쪽 무승부였다. 이는 작은 기능 개선 사례다.

Go5 second-player 두 국은 native raw win이 GNU adjudicated loss로 바뀌었다. Historical Go53 반례도 final board가 같지만 CN은 native W+4.5/GNU B+73.5,JP는 native W+5.5/GNU B+72.5였다. 현재 verifier의 exactness는 현재 native rule/scoring에 상대적이다. GNU 자체도 수학적으로 exact life/death oracle이라고 주장하지 않는다.

MoHex는3 SIGSEGV(-11),1정상 종국이다. 독립 OpenSpiel replay와 GTP history의 legality/terminal parity는 확인했지만 crash 원인은 unresolved다. Default time seed를 썼으므로 common-random-seed 재현을 주장하지 않는다. Rapfi20국은 완료했고 이 패널에서 이전 SIGABRT가 재발하지 않았다.

외부 unavailable6설정은 Gomoku7 win4,Omok,Caro,Go9/13/19 Korean이다. Rule mismatch를 비슷한 엔진 규칙으로 대체하지 않았다. 이6설정도 native 실제 학습과 대국에는 포함된다.

Stockfish16, MoHex2.0.CMake, OpenSpiel2.0.2는 저장된 banner/설치 identity로 확인했다. GNU Go/Rapfi/Pons의 정확한 version banner는 이번 저장 증거에서 확인하지 못해 executable SHA로 고정한다. Gomoku9의 Rapfi는 compatible NNUE weight가 없어 classical fallback을 사용했다. 별도 Rapfi shared-NNUE bridge build는 같은 계열의 다른 통합 build이며 이번 고정 패널에 포함되지 않았다. 따라서 모든 설치 executable 변형을 실행했다고 표현하지 않는다.

[엔진 identity와 coverage](ENGINE_IDENTITY151.json), [외부 계획](EXTERNAL_PLAN151.json), [무결성 audit](EXTERNAL_AUDIT151.json), [상대 노출/조건부 시작국면](EXTERNAL_EXPOSURE151.json).

## 8. Mutation, 후보 재활용과 MathHarness

과거 후보137 registry identities,67 proposal blocks,153 definition files를 탐색한 bounded corpus에 대해20개 단계별 응용을 기록했다. 과거 후보를 지웠거나 모든 후보를 실제 재훈련했다는 뜻은 아니다. 기존15개 mass/bank와 full source SHA를 보존했다. 새 응용의 novelty 범위를 명시하고 Origin146 projection, 기존 alias normalization/Gibbs update 등은 재사용으로 표시했다.

주요 재활용은 S5의 exact target supervision을 같은 상태의 signed difference로 바꾸고, 기존 protected update와 결합한 LC151이다. False-win 수정은 의미론적 정확성 개선이며 S5 실패의 설명으로 소급하지 않았다. Balanced sampler는 tensor-null임을 그대로 보존했고, full meta는 비싼 경로를 부르지 않는 별도 controller로 연결했다.

실제로 활성화·검증한 중심 후보는 N151-14/16/20이며, N151-02/11의 기반 helper와 typed API도 구현했다. 나머지 후보는 partial 또는 reserve 상태를 구분했다. 각 단계에 새 project application을 포함했지만20개의 새로운 수학 이론을 발명했다고 하지 않는다. [CANDIDATE_STATUS151.json](CANDIDATE_STATUS151.json)이 실제 구현 범위의 기준이다.

MathHarness는

\[
\ell_j'\!=\operatorname{clip}(\ell_j+\delta_j,-4,4),\quad
w_j=.8\,\operatorname{softmax}(\ell)_j+.2/n
\]

의 bounded proposal allocation이다. Proof/implementation priority와 empirical performance credit을 분리한다. Source SHA, contrast, game family, opening/history component를 기록하고 같은 component를 다시 입력해도 가중치를 바꾸지 않는다.

LC151의 실제 primary empirical update는 fresh LC/B만 사용했다. Equal-family aggregation의 log-priority 변화는 약 \(6.7641\times10^{-5}\)다. Family별로 Go의 작은 양수와 Gomoku의 음수가 거의 상쇄됐기 때문이다. Native 전체 superiority가 확인됐다는 뜻은 아니다. Balanced null과 all-baseline route는 새 performance component가0이므로 empirical 변화0이다. NN7 search와 teacher evidence는 서로 다른 context로 기록했다.

[WEIGHT_UPDATE151.json](WEIGHT_UPDATE151.json), [MATHHARNESS151.json](MATHHARNESS151.json), [stage별 snapshot](harness_snapshots).

## 9. 검증, 한계와 원 기획 보존

Python focused24 tests, Rust 핵심7 tests, release build와23설정 API 검증이 실제 통과했다. 기존 전체 Python baseline은199pass/1skip/1fail이었고 실패는 matplotlib 부재의 plotting test다. 이를 전체 PASS로 바꾸지 않았다. Unit test 성공과 대국 강도 성공을 구분한다.

한 번의 독립 C09 검토는 blocking finding0, Caution/명시 scope Review Gate PASS다.46 initialization groups,138 model hash,552대국/26,868move, 비용1426기록,외부68receipt 대조에서 불일치0이었다. 검토 source HEAD와 뒤에 추가한 집계 코드의 범위를 분리했다. 독립 검토자 확인은 독립 재실험이 아니다.

Drift watchdog은 다음 원본을 git history에서 직접 읽고 SHA256을 재검증했다.

- 7241ad0c: docs/THESIS.md.
- 15f3a198: docs/CONTROLLER_NOTES.md.
- 3bcaa435: thermodynamic-mcts-research-proposal_1.md.

별도 GM controller/MCTS, 정보와 계산가격의 구분, 유효 비평형 과정, 실제 state/evaluator/statistic identity, 반례와 실패 보존을 유지했다. 보호된 foundry zip/patch blob도 unchanged다. [DRIFT_FINAL151.json](DRIFT_FINAL151.json), [독립 구현 검토](CODE_REVIEW151.md).

## 10. 게시, 백업과 재현 경계

모든 R/C 단계는 own research branch의 commit/push, remote HEAD 확인, 누적 delta bundle 검증, RUN 데이터의 content-addressed backup을 수행한다. 새 backup 검증 뒤 같은 cycle의 이전 누적 bundle만 제거한다. 고유 원시 자료, manifest, 과거 candidate source와 branch를 삭제하지 않는다.

C09의 실제 isolated restore는 HEAD/tree, Git connectivity, MathHarness identity와2046개 data path/1439개 고유 CAS digest를 복원·검사했다. 고유 data 약1.113GB다. [BACKUP_READBACK_C09.json](BACKUP_READBACK_C09.json).

C10 게시 뒤 같은 절차를 최종 HEAD로 실행하고 외부 backup directory의 READBACK-C10.json에 최종 bundle/manifest/head/tree SHA를 기록한다. 자신의 commit SHA를 포함하려는 순환 commit을 만들지 않는다. 최종 대화의 완료 판정은 이 실제 최종 readback 성공 이후에만 한다.

Backup은 immutable BASE 54bc86f45301bb51baab0101cfe648b3dd132d5e를 필요로 하는 delta다. Frozen 외부 engine/asset와 historical teacher의 원래 경로·hash는 계획에 명시되어 있고, 모든 외부 설치 파일을 새로 복제한 독립 배포 archive는 아니다. Dropbox cloud synchronization과 모든 training의 재실행을 검증했다고 하지 않는다.

재집계는 aggregate151.py, figure는 plot_scorecard151.py, 단계 보존은 common151.py, 복원은 restore151.py를 사용한다. 원시 data/model receipts의 위치와 SHA는 각 manifest 및 scorecard sources에 있다. 최종 결과 요약은 [RESULTS151.json](RESULTS151.json), 후속 실행 설계는 [NEXT151.md](NEXT151.md)다.
