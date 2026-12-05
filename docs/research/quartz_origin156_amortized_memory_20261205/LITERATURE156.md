# Origin156 문헌 확인과 실행 가능한 후보

기준: Origin155 완료 HEAD `33dab1ff1a06b162fdb64c5401159fb22ff58026`, `NEXT156_SPEC.md`, 최종 보고서, 로컬 이론/코딩 후보 목록. 확인 날짜는 2026-12-05, Asia/Seoul이다. 이 문서는 문헌 담당자의 인계 자료이며, 실제156 실행 결과는 root와 native/training 담당자의 receipt가 결정한다.

## 1. 구현 우선순위와 근거 경계

이번 실제 코어는 (i) 동일 모델을 사용하는 F/M/G의 immutable session binding, (ii) 113개 파라미터의 pair-coactivation temporal gate와 같은 상태갱신 비용을 지불하는 traceblind 대조군, (iii) 기존 직렬화 후 보호 검사를 유지한 policy-head 계산 재사용이다. Session binding과 frozen hidden-feature 재사용은 이미155 다음 단계 명세에 있던 구현 목표다. 새 이론으로 이름을 바꾸지 않는다.

문헌 탐색이 추가한 별도 reserve는 과거 gradient EMA를 쓰는 보호 방향, successor demand 기반 retention, 일시적 inhibition을 통한 recall ordering, 결합된 두 시계열 상태, 조건부 장기기억 쓰기, controller-only plasticity, event-adaptive threshold다. 기존155 R01 양/음 gain 정보가치, R06 softmax 곡률, R07 hinge 구간, R09 독립 fast/slow EMA, R10 typed residual은 새 명제로 재등록하지 않는다.

전체 원 저장소의 모든 과거 후보를 이 담당자가 다시 조사한 것은 아니다. 새로움은 위 로컬155 corpus와 이번 명시적 구현 범위에 한정한다. 실패 후보의 유용한 부분은 남기되 실패 원인을 소거하지 않는다: 비싼 P에서는 보호 comparator를 남기고 반복 계산을 줄이며, G에서는 정확한 identity와 비용 원장을 남기고 반복 binding을 제거한다. 희소한 실제 reuse 기회는 게이트가 복잡해졌다는 이유로 많아지지 않는다.

## 2. 문헌 기록

각 행의 URL은 확인한 원전 또는 저자 제공 자료다. 상세 조건은 `LITERATURE156.json`에 있다.

| ID | 원전 | 확인한 부분 | Quartz 사상과 제한 |
|---|---|---|---|
| L156-01 | [Callaway et al., UAI2018](https://proceedings.mlr.press/r16/callaway18a.html) | 계산 선택의 metalevel MDP, VOI/VPI feature와 metareasoning overhead | Binding과 반복 사용 비용을 수명 전체에서 계산. 원 논문의 온라인 예산은 offline 학습비를 포함하지 않아 Quartz 비용과 구별 |
| L156-02 | [Du et al., 1812.02224v2](https://arxiv.org/html/1812.02224v2) | 보조 gradient와 주 gradient의 cosine gating | 기존 보호 방향의 선행 연구. 실제 유한 step/float32 보장은 별도 검사 |
| L156-03 | [Yu et al., NeurIPS2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf) | PCGrad의 충돌 방향 투영 | 대칭 multitask 목적과 주 손실 우선순위는 다름 |
| L156-04 | [Hsieh et al., ICML2024](https://proceedings.mlr.press/v235/hsieh24a.html), [공식 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hsieh24a/hsieh24a.pdf) | Bloop Algorithm1: 과거 EMA로 방향을 만든 뒤 현 gradient를 EMA에 반영 | P의 새 제안 방향 후보. EMA 상태/계산을 비용에 넣고 현재 post-base comparator 유지 |
| L156-05 | [Yuan–Mattar, 2111.14331v2](https://arxiv.org/html/2111.14331v2) | 할인 방문수로서의 need, tabular successor matrix, 근사 need의 음수 가능성 | 과거 query context에서 미래 exact-key 수요를 예측. coarse predictor key로 payload를 병합하면 안 됨 |
| L156-06 | [Diekmann–Cheng, eLife82301](https://elifesciences.org/articles/82301) | Recall 후 inhibition reset과 감쇠; 외생 replay budget | 복원 가능한 일시 cooldown의 후보. 최적 비용 스케줄 증명은 아님 |
| L156-07 | [Jensen et al., NatNeurosci2024](https://www.nature.com/articles/s41593-024-01675-7) | 학습 후 고정된 가중치와 episode-reset recurrent state를 통한 planning | Controller state 적응과 evaluator plasticity를 분리하는 모델. 원 논문의 가상 시간비용을 실제 CPU로 대체해야 함 |
| L156-08 | [Darlow et al., CTM](https://arxiv.org/html/2505.05522v2), [NeurIPS2025 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/1f1628d502c62ef3725fb3b0b8eb4219-Paper-Conference.pdf) | 내부 tick, NLM, 선택된 neuron pair의 동시활성 표현 | 두 query-history product trace만 차용. 전체 CTM 구현/성능 보장으로 부르지 않음 |
| L156-09 | [Regan et al., CMM2610.07907v1](https://arxiv.org/html/2610.07907v1) | 행렬 STM/LTM의 역할과 persistence 차이, sink | 조건부 write/abstain reserve. Sink가 있는 dense attention도 계산은 수행 |
| L156-10 | [PlasticCTM 저자 설명](https://pub.sakana.ai/cmm), [공식 코드](https://github.com/SakanaAI/plastic-rnns) | 고정 W와 동적 P, coactivation 기반 plastic update 및 norm scaling | CMM과 별개. [OpenReview](https://openreview.net/forum?id=8z0trg6tku) full paper는 이번 fetch 실패. 수렴/심사상태 미확인 |
| L156-11 | [Benna–Fusi preprint v1](https://arxiv.org/pdf/1507.07580v1), [2016 출판본](https://doi.org/10.1038/nn.4401) | 여러 시간척도의 양방향 결합, 확산과 memory signal | 독립 EMA와 다른 결합형 reserve. 원래 memory-capacity scaling을 이전하지 않음 |
| L156-12 | [Mattar–Daw2018 저자 원고](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/) | Bellman-backup의 행동 변화 gain × 방문 need | Quartz의 계산절약 gain은 다른 목적함수다. inherited 원리 |
| L156-13 | [Bellec et al., LSNN](https://arxiv.org/abs/1803.09574) | adaptive threshold, spike normalization, adaptation time constant | Query-clock event threshold를 명시적 재정규화하여 비교. Sparse spike 수가 실제 CPU 절약을 증명하지 않음 |

CMM의 2026-10-06은 이번 현재 시점(2026-12-05)보다 앞이다. Bloop의 출판본은2024이고 arXiv v2는2025-03-06이다. Benna–Fusi v1 제목은 *Computational principles of biological memory*, 출판 제목은 *Computational principles of synaptic memory consolidation*이다. 검색 서비스의 재색인 날짜를 논문 발표일로 쓰지 않는다.

## 3. 코어 temporal gate의 정확한 계약

현재 query의 12개 feature를 \(x_t\)라 하고, 사전에 고정한 정규화 \(z_i(x_t)\in[-1,1]\), 두 pair \((i_k,j_k)\), decay \(0\le\lambda_k<1\)를 선언한다. 원시 feature가 bounded라는 추정은 하지 않는다.

\[
q_{k,0}=0,\qquad
g_t=f_\theta(x_t,q_{1,t-1},q_{2,t-1}),\qquad
q_{k,t}=\lambda_kq_{k,t-1}+(1-\lambda_k)z_{i_k}(x_t)z_{j_k}(x_t).
\]

Gate는 현재 query 이전 trace만 읽는다. Query 결과나 실제 비용을 입력에 넣는 변형은 그 결과가 나온 뒤 한 번만 갱신하여 다음 query부터 읽는다. Terminal query, paid-bypass, forced-memory를 clock에 넣는지는 native contract로 고정하고 모든 대조군에 일치시켜야 한다. 같은 query를 후보 평가 때문에 여러 번 입력하여 상태가 진전하면 안 된다.

**Derived.** 두 항이 모두 \([-1,1]\)에 있고 계수가 convex combination이므로 모든 \(t\)에서 \(|q_{k,t}|\le1\)이다. 이것은 정규화된 미중심 동시활성 통계이며 평균을 뺀 correlation coefficient가 아니다.

\[
12\cdot8+8+8+1=113=14\cdot7+7+7+1.
\]

따라서 12→8→1과14→7→1의 학습 파라미터 수가 같다. 같은 파라미터 수는 같은 연산량, CPU, 표현력의 보장이 아니다. Traceblind는 같은 상태 update를 수행하고 비용을 지불하되 NN에 들어가는 두 값만0으로 만든다. Train/heldout은 episode 단위로 분리하고 normalizer/pair 선택을 heldout 결과에 맞추지 않는다.

`WITNESSES156.json`에는 동일한 좌표별 과거 평균을 갖지만 product trace가 \(+3/4\)와 \(-3/4\)가 되는 두 입력열이 있다. 이는 temporal interaction을 구별할 수 있는 구성 예시이며 임의의 scalar-memory architecture보다 우월하다는 증명은 아니다.

CTM의 원래 내부 neuron synchronization을 query-header의 bounded exponential product statistic으로 축약했다. NLM, 원래 내부 tick dynamics, 전체 synchronization tensor, CTM의 다른 task 결과는 구현되었다고 주장하지 않는다.

## 4. 별도 reserve의 식과 판별 조건

### 과거 gradient EMA

\(m_t\)가 현재 batch 이전 정보로 만들어졌다고 하자. \(\|m_t\|>0\)일 때

\[
p_t=g_{\mathrm{aux},t}
-\frac{\langle g_{\mathrm{aux},t},m_t\rangle}{\|m_t\|^2}m_t,\qquad
m_{t+1}=(1-\rho)m_t+\rho g_{\mathrm{main},t}.
\]

현재 batch를 \(m_t\)에 먼저 넣으면 Bloop의 조건부 선형성 논거와 달라진다. 제안된 \(p_t\)는 \(m_t\)에 수직이며 현재 main gradient에 정확히 수직인 것은 아니다. 현재 post-base \(\theta_B\)에 대한 실제 직렬화 후 guard가 유한 step 허용 여부를 결정한다. Zero-normal branch, rejected step 뒤 EMA clock, optimizer state checkpoint도 명세해야 한다.

구성 witness: main gradient sample \((1,1),(1,-1)\)을 같은 확률로, auxiliary를 \((-1,0)\)으로 두면 평균 projection은 \((-1/2,0)\)이다. 평균 main normal \((1,0)\)에 대한 projection은0이다. 이 차이는 stochastic projection의 비선형성에서 생기며 실제156 학습 성능 자료가 아니다.

### Successor demand와 비용 절약

Coarse context의 행 확률행렬 \(T\), \(0\le\gamma<1\)에 대해

\[
N_H=\sum_{k=0}^{H-1}\gamma^kT^k,\quad
v_j=(e_x^\top N_H)_j\,s_j-c_j,\quad
\left\|\sum_{k=H}^{\infty}\gamma^kT^k\right\|_\infty
\le\frac{\gamma^H}{1-\gamma}.
\]

\(s_j\)는 관측한 evaluator 계산 절약, \(c_j\)는 저장·조회 비용이다. 마지막 식은 **주어진 전이모형의 절단 오차**만 제한한다. 학습된 \(T\)의 오차, policy drift, 미래 exact-key 수요 오차는 포함하지 않는다. 완전한 history를 key로 한 경로에는 같은 key 재방문이 없을 수도 있으므로 수요 예측을 위한 coarse state와 정확한 payload key를 분리한다.

### 일시 inhibition과 복원

Recall 직후 \(I_0=1\), 이후 \(I_r=\lambda^r\), \(0<\lambda<1\)로 두고 \(1-I_r\ge\vartheta\), \(0<\vartheta<1\)에서 재노출한다면

\[
r_{\min}=\left\lceil\frac{\log(1-\vartheta)}{\log\lambda}\right\rceil
\]

이다. 경계가 부동소수로 반올림될 수 있으므로 실제 반복판정과 clock을 고정한다. 별도의 paid revival을 유지해야 하며 deterministic revival은 무작위 propensity 자료가 아니다. 연속적인 유효 반복 수요에서는 cooldown이 오히려 손해일 수 있으므로 그 반례 workload를 넣는다.

### 결합된 두 시간척도

\[
u'=(1-\alpha-\kappa)u+\alpha v+\kappa d,\qquad
v'=\beta u+(1-\beta)v.
\]

\(\alpha,\kappa\ge0,\alpha+\kappa\le1,0\le\beta\le1\), \(u,v,d\in[0,1]\)이면 \([0,1]^2\)가 보존된다. 두 식의 우변은 모두 이전 상태를 사용한다. \(\alpha,\beta,\kappa>0\)이면 homogeneous update는 안정하다. 연속 대응식에서

\[
\dot u=-\kappa u-\alpha(u-v)+\kappa d,\quad
\dot v=\beta(u-v),\quad
E=\frac12\left(u^2+\frac\alpha\beta v^2\right)
\]

로 두면

\[
\dot E=-\kappa u^2-\alpha(u-v)^2+\kappa ud.
\]

이는 coupled passive controller state의 성질이며 뇌 기억의 용량 정리를 증명하지 않는다. \(\kappa=0\)이나 \(\beta=0\)의 비감쇠 극한은 별도로 취급한다.

CMM conditional write, PlasticCTM norm-controlled controller state, LSNN-inspired event threshold의 구체식·zero branch·비용 대조군은 `CANDIDATE_BRIDGES156.json`의 N156-L07–09에 있다. 이 세 후보를 합쳐 하나의 검증된 뇌 구조라고 부르지 않는다.

## 5. Identity, pruning, merging의 경계

Controller-only state \(h_t\)가 메모리 접근 결정만 바꾸고 evaluator가 \((s,\mathrm{history},\theta,\mathrm{numerics})\)의 순수함수이면 \(h_t\) 변경은 기존 evaluator payload 값을 바꾸지 않는다. 어떤 값이 저장소에 살아남고 언제 다시 후보가 되는지는 달라질 수 있다. 그 선택 비용과 error는 별도 실험 대상이다.

Evaluator 자체가 recurrent/plastic state \(\phi_t\)에 의존하면 값은

\[
V=F(s,\mathrm{typed\ history},\theta,\phi_t,\mathrm{numerical\ contract})
\]

이다. Weight digest만으로 동일성을 판단하면 부족하다. 관련 전체 상태 snapshot을 bind하거나, 출력 동치관계를 증명하거나, invalidate/recompute해야 한다. Controller, gate binding, neural model binding을 서로 다른 identity로 관리한다.

Retired evaluated prefix를 다시 불러오는 것과 never-evaluated pruned node의 값을 복원하는 것은 다르다. 후자는 원래 계산되지 않은 값을 저장소에서 얻을 수 없다. 비슷한 context는 예측과 후보 순서에 쓰고, 값의 merging에는 exact state/history/config/typed-action/evaluator 조건을 계속 적용한다. Live N/W/M2의 승계는 별도 증명 없는 evaluator-payload reuse에 포함하지 않는다.

## 6. Mathbox literature-check 판정과 도구 상태

| 대상 | 판정 |
|---|---|
| VOI/VPI와 gradient projection | known after translation / 기존 선행 연구 |
| Session break-even, bounded trace, finite-horizon tail, norm identity | formal corollary / 명시적 가정하 직접 유도 |
| Bloop past-EMA, SFMA inhibition, SR need, CMM/PlasticCTM/LSNN mechanism | literature-supported; Quartz 이식 성능은 conjectural |
| 113-parameter pair-history gate와 비용을 맞춘 traceblind | apparently new application within inspected155 scope; 세계적/전체 repo 새로움 미주장 |
| Benna–Fusi coupled state | 기존 문헌에서 영감을 얻은 새 작은 적용. 원 capacity theorem 이전 없음 |
| 전체 뇌 구조 구현, 다양한 게임에서 성능 향상 | unresolved; 실제 구현/실험 receipt 필요 |
| Plastic RNN full paper | blocked at OpenReview fetch; 저자 식·공식 코드만 확인 |

Exa 검색은3회, 요청 결과 수8+8+5=21이다. 이는 Exa skill의 집계 방식이며21개 독립 원문을 모두 읽었다는 뜻이 아니다. SciSpace search/fetch/extract_data를 실제 호출했으며 extract_data가 제공 문맥에 수학적 정의·MCTS transfer 조건이 없다고 명시했다. 이를 원문 fetch로 보완했다. Parallel은 search/fetch를 사용했고 장시간 `web_research`는 호출하지 않았다.

잘못 추정한 PMLR PDF 경로의404는 landing에 실린 공식 raw GitHub PDF로 회복했다. PlasticCTM OpenReview의 SOURCE_NOT_AVAILABLE은 full-paper 수준에서 남아 있다. 원문 전문은 artifact에 복제하지 않았다. 외부 저장소, Git, 원격 환경에 대한 mutation은 이 담당자가 수행하지 않았다.

작은 witness는 `python origin156_build/literature_agent/witness156.py`로 재실행한다. 증명과 계산의 조건을 확인하는 구성 사례이며 native156 성능 측정, ANN 학습, rollout 결과의 대체 자료가 아니다.
