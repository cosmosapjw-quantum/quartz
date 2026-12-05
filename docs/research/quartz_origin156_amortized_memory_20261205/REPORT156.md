# Quartz Origin156 종합 연구보고서

작성일: 2026-12-05, Asia/Seoul. 부모 연구: Origin155, commit `33dab1ff1a06b162fdb64c5401159fb22ff58026`. 연구 branch: `research/quartz-origin156-amortized-memory-20261205`.

**상태:** 이론 R01–R10과 선택한 코드·실험의 실행 및 결과 분석은 완료됐다. C05 외장 mirror는 exit0·verified로 확인됐고, C06은 Git 게시와 독립 HOT snapshot을 완료했다. C06의 외장 mirror 및 C07–C10의 정식 게시, 최종 외장 복원, 중복 백업 정리는 이 문서 작성 시 진행 중이다. 이 문서는 과학 결과의 완료를 게시·복원 완료로 바꾸어 말하지 않는다.

> **최종 상태를 판정하는 근거**
>
> 과학 결과·20후보·최종 harness 상태는 [FINAL_RESEARCH156.json](FINAL_RESEARCH156.json)에서 판정한다. 실제 게시·복원·최종 HEAD CI·중복 정리 상태는 commit 이후 작성되는 외장 `/mnt/extdrive/QuartzResearch/quartz_origin156_amortized_memory_backups/FINAL_CLOSURE156.json` 및 대화로 제공되는 동일 SHA-256의 receipt에서 판정한다. 후자는 Git commit의 자기참조를 피하기 위해 D 디렉터리에 두지 않으므로 D 상대링크를 만들지 않는다. 이 보고서의 C06–C10 진행 중이라는 문장은 작성 시점의 관측이며 후속 성공을 자동으로 가정하지 않는다.

근거 표시는 `[derived]` 직접 유도, `[numerically checked]` 유한 계산, `[implementation-verified]` 실제 구현 실행, `[observed]` 지정된 유한 연구 패널의 관측, `[literature-supported]` 확인한 원전의 설계 맥락, `[conjectural/reserve]` 아직 실행하지 않은 후보로 구분한다. 일반화·강도 보장이 없는 결과는 그대로 한계를 표시한다. 상대링크는 최종 `docs/research/quartz_origin156_amortized_memory_20261205/` 디렉터리를 기준으로 한다.

## 1. 핵심 결과

Origin156은 세 가지 이론적 구성을 실제 코드에 연결했다. 고정 model/gate의 반복 decoding을 session binding으로 옮겼고, 이전 query들에서만 계산한 두 pair-product trace를 controller에 추가했으며, 보호된 policy-head 보정의 hidden/value 계산과 gradient 계산을 줄이는 Q 경로를 만들었다. 같은 연구에서 실제 학생 학습, 전체 비용, native 대국, 외부 엔진 대국을 별도로 측정했다. [이론](theory/THEORY156.md) · [수치 계약](NUMERICS156.md) · [완전 결과](RESULTS156.json)

**확인된 개선은 비용에 가장 분명하게 나타난다.** Static gate와 evaluator를 함께 bind한 fixed-logical complete-session 비용비는 **0.9385821041**이었다. Q/P의 equal-family geometric fit CPU 비는 **0.8937760322**였다. 그러나 Q의 heldout 개선은 특정 lane에 집중됐고, T의 평균 heldout base 개선은 tic-tac-toe가 지배했다. 현재 결과로 일반적인 게임 강도 향상이나 외부 경쟁력을 선언할 수 없다.

| 측정 | 실제 결과 | 해석 범위 |
|---|---:|---|
| model+gate binding / legacy155, fixed-logical CPU | 0.9385821041 | equal-family geometric 비용비; 약6.14% 감소 |
| 같은 binding의 additive saving | +0.525548 ms/query | 선언한 계층 평균; setup 전체의 상환 보장이 아님 |
| Q/P fit CPU | 0.8937760322 | equal-family geometric 비용비; 약10.62% 감소 |
| Q/P 실제 합계 fit CPU | 42.513814116 / 44.579471205 s | pooled ratio0.9536634905; 합계2.065657089 s 절약 |
| Q/P test CE+MSE 개선 | +0.0013825854 | baseline−candidate; Go 악화·Renju 개선에 집중 |
| Q/P test proxy regret 개선 | 0 | 보고된 lane/family 평균에서도0; 모델 동일성은 뜻하지 않음 |
| T/G test CE+MSE 개선 | +0.0101832492 | tic-tac-toe 제외 시 다른5family 평균−0.0013454744 |
| T/G fixed-logical CPU | 1.0086327153 | 전체 비용 증가 |
| native search M/F completion bounds | [−0.375,−0.125] | 해당 equal-family 고정 패널의 모든 unknown completion에서 음수 |
| native weight M/F completion bounds | [+0.0020833333,+0.2520833333] | 두 모델 모두 F search로 실행; memory-teacher 경로의 유한 패널 신호 |
| 외부 엔진·모델 | 0승·0무·76패·unknown0 | 8route, 이질적·불균등 budget의 실제 진단 |

비용비는 첫 arm/둘째 arm이며1보다 작으면 비용이 낮다. Loss 개선은 둘째 arm loss−첫 arm loss이며 양수면 개선이다. Completion bounds는 모집단 confidence interval이 아니다. 이 구분은 보고서 전체에 적용한다. [독립 해석](SCIENTIFIC_REVIEW156.md)

### 실제 수행량

| 항목 | 수량 |
|---|---:|
| Native rule lanes / 게임 families | 23 / 6 |
| 새 nonterminal roots | 598 =23×(16train+4calibration+4test+2play) |
| Gate acquisition | 1,840 paired episodes; active1,836·terminal 제외4 |
| Gate 학습 | G/T/B 3fits×512 Adam updates =1,536 |
| Student 학습 | 23lanes×2seeds×8arms =368fits |
| Student ordinary SGD | 368×48 =17,664updates |
| 추가 head 계산 | P autograd4,416회; Q algebraic pull4,416회 |
| Complete-lifetime cost cells | 4,232 =main2,760+binding1,472; 두 window |
| 비용 paired contrasts | 5,152; 이 중 fixed-logical2,576 |
| Fixed-logical parity violation | 0 |
| Native starts | 736; unknown155, alias-null controls8은 별도 분류 |
| External starts | 76; 19 route–lane 조합×G/T×양쪽 색 |
| 보존·대조된 student gradient archives | 368; raw array3,165,295,104bytes |

Window, contrast, update, tensor 수를 독립 실험 수로 환산하지 않는다. 특히 동일 raw baseline을 여러 contrast가 공유한다.

## 2. 원래 동기와 drift watchdog

연구의 원래 목적은 **root 의사결정 손실의 기대 감소를 실제 계산 비용에 대해 개선**하는 것이다. Cache hit나 더 작은 CPU 수치가 그 목적 전체를 대신하지 않는다. 다음 역사적 원전은 부모 연구에서 본문과 hash로 고정됐고, Origin156의 checkpoint는 해당 commit/path의 bytes를 다시 확인하도록 구현됐다.

| 원전 | 보존한 연구 의미 |
|---|---|
| [THESIS.md, `7241ad0c…`](https://github.com/cosmosapjw-quantum/quartz/blob/7241ad0cfe1e92f28bd8cded5ad5f9fe7d4b4eab/docs/THESIS.md) | root decision loss / 실제 비용 목적, P1–P4의 서로 다른 반증 조건 |
| [CONTROLLER_NOTES.md, `15f3a198…`](https://github.com/cosmosapjw-quantum/quartz/blob/15f3a1986a00d548d3da56dab8233b336e931aee/docs/CONTROLLER_NOTES.md) | root allocation·stopping과 ordinary 내부 PUCT·병렬성 제어의 구별 |
| [초기 thermodynamic MCTS 제안, `3bcaa435…`](https://github.com/cosmosapjw-quantum/quartz/blob/3bcaa435b6bdca2f821f8990230ea05ddf251a2f/docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md) | 정보론·수리물리의 직관을 실제 overhead, 이종 게임, 실패 보존을 가진 연구로 옮기는 동기 |

[common156.py](common156.py)의 checkpoint는 부모155 worktree/HEAD, 원래 skeleton ZIP/patch, `state151`, `memory154`, Go/Chess rule 파일, 동결된 이론·설계의 hash를 확인한다. Native 변경 범위도 명시된 연구 파일로 제한한다. 단계별 의미론은 [DRIFT156.jsonl](DRIFT156.jsonl), 게시 순서는 [STAGES156.jsonl](STAGES156.jsonl)에 기록된다. 아직 미게시된 후속 단계가 이 검사를 통과했다고 미리 쓰지는 않는다.

P1의 exact evaluator reuse와 fresh live statistics는 유지했다. **원래 P2의 Gomoku7 short-budget paired self-play에서 neural evaluations를30% 이상 줄이면서 사전 비열등성 margin/CI를 만족하는 조건은 승격하지 않는다.** 이번 CPU 연구와 completion bounds는 그 조건과 다르다. P3의 skill별 search signature/VOC-tightness 결합 역시 직접 확증하지 않았다. P4의 비용 원칙에 따라 binding·header·gate·open/close·warmup·serialization·gradient 기록을 지정된 비용 범위에 포함했다.

따라서 이번 발전은 원래 목적의 일부인 비용·학습 경로를 개선하는 구체적인 구성이다. 결과가 약한 strength 항목은 약한 상태로 남긴다.

## 3. R01–R10: 유도에서 구현까지

전체 증명·가정·반례와 finite/float32 차이는 [THEORY156.md](theory/THEORY156.md), source identity와 novelty 범위는 [THEORY156.json](theory/THEORY156.json)에 있다. 신규성은 검토한 Quartz155 corpus의 구체적 구성에 한정하며 일반 수학이나 문헌 기법의 최초 발견을 주장하지 않는다.

| 단계/명제 | 산출한 구성 | Origin156의 실제 소비자와 상태 |
|---|---|---|
| R01 / L1 | complete bytes·decoder·action/numerical contract가 같은 immutable evaluator의 함수 대체 | native `bind156`, model/gate binding 구현·실행 |
| R02 / L2 | residual과 destruction을 포함한 전체 session amortization | 길이1/2/8/32의 four-scope factorial 비용 실험 |
| R03 / L3 | 실제 target mass·finite sentinel·양쪽 mask Jacobian의 policy-head gradient | Q `_head_pullbacks`, 실제 Torch 검증 및46fits |
| R04 / L4 | head gradient 내적과 logit 방향의 sample Gram 항등식 | 유도·검산 완료; production은 direct-head 경로, Gram은 reserve |
| R05 / L5 | affine segment 양 끝점으로 hinge 전체 구간 비활성을 보장하는 certificate | 유도·검산 완료; 자동 inactive-row 생략은 reserve |
| R06 / L6 | SPD metric에서 base 하강 제약을 만족하는 최소 수정 KKT 해 | 기존 M=I 보호 경로 유지; 일반 preconditioner는 reserve |
| R07 / L7 | immutable post-base hidden/value snapshot의 조건부 함수 대체 | Q cached snapshot 및 loaded-head guard 구현·실행 |
| R08 / L8 | finite-horizon memory retention의 Bellman 가치와 forecast 오차 bound | 정확한 유도·rational 검산; 학습된 episode-value controller는 reserve |
| R09 / L9 | 과거 pair-product trace의 causal bound와 표현 분리 | T/B 14→7→1 gate, 실제 학습·대국·비용 비교 |
| R10 / L10 | 두 passive compartment의 invariant box와 고정 계수 수축 | 유도·검산 완료; coupled controller는 reserve |

### 세 가지 핵심 계산식

Binding의 완전 비용 차이는

\[
S_n=\sum_{i=1}^n\ell_i-B+\sum_{i=1}^n(r_i^L-r_i^B).
\]

여기서 B는 bind와 파괴를 포함하는 일회성 비용이다. 각 \(\ell_i\ge\ell\), \(r_i^B-r_i^L\le\epsilon\)이면 \(S_n\ge n(\ell-\epsilon)-B\)다. Residual을0으로 놓지 않았으므로 cache·timing feedback과 후속 feature 변화가 경계 밖으로 사라지지 않는다. 이 조건부 식과 실제 측정된 n2 손실은 모순되지 않는다.

Frozen hidden \(\bar H=[H,1]\), logits \(Z=\bar H\Theta^T\), legal mask M, best mask B, 실제 target mass \(m_s=\sum_a p_{sa}\)에 대해

\[
E^B_{sa}=\frac{M_{sa}}n(m_s\pi_{sa}-p_{sa}),\qquad
E^H_{sa}=\frac{M_{s i_s}}n
\left(\mathbf1_{a=i_s}-B_{s j_s}\mathbf1_{a=j_s}\right),
\qquad g=(E)^T\bar H.
\]

\(i_s,j_s\)는 실제 rounded expression의 `max(dim)`이 선택한 index다. Unsupported best sentinel이 선택되면 단순 \(e_i-e_j\)가 틀린다. 실수에서 같은 식도 float32의 연산 순서·tie에 따라 다른 gradient가 될 수 있다. Q는 새 algebraic 경로로 명명했고 P와 bit-identical trajectory를 가정하지 않았다.

Episode-valued retention은 \(V_H=0\), \(r_t=p_tg_t-c_t\)에서

\[
V_t=\max(0,r_t+a_tV_{t+1})
\]

로 구성했다. 이는 현재 query에서 음의 즉시 이득을 가진 capsule도 미래 수요가 충분하면 보존할 수 있는 정식화다. 현재 code가 이 미래 가치를 학습했다고 주장하지 않는다.

### 수치·독립 검토

Bounded Python 계산은 CE pullback128개, Gram128개, envelope729개 구성·certificate103개, SPD KKT64개, Bellman80개, coupled-state27개 parameter triple 등을 검사했다. CE 방향 미분의 최대 차이는 \(3.64\times10^{-11}\)였다. 추가 rational witness와 Wolfram 계산은 derivative residual0, Gram identity, trace 값, \(\det(I-A)=ab\)를 확인했다. Native 독립 검토가 finite-sentinel Jacobian과 float32 tie-order 반례, L9 입력 domain, L10 고정 계수의 범위를 보강했다. 유한 검산은 일반 정리의 증명이나 전체 runtime parity를 대체하지 않는다. [독립 이론 검토](THEORY_REVIEW156.md)

## 4. 실제 구현과 메모리 구조

### 4.1 Session binding과 exact payload

`bind156`은 complete model/gate bytes를 소유하는 session-local capability를 만들며 model-only, gate-only, both scope를 구분한다. 새로운 F/M/G/T/B 경로에는 공통 model binding을 적용했다. Binding 실패는 이전 유효 handle·상태를 보존하며, rebind 성공은 새 binding-local trace를 시작한다. 원래155 경로는 별도 비교군으로 남겼다. [native 설계](DESIGN156.md) · [wire 계약](WIRE156.md) · [native 구현](../../../src/mcts/memory156.rs)

Exact payload의 유효성은 rule·state/history·typed action·evaluator/epoch·산술 계약에 의존한다. Controller가 과거 timing을 읽고 admission을 바꾸더라도 evaluator 값의 identity와는 구별한다. 동일한 actual feature vector와 ordinal에 대한 gate 동등성은 pointwise 명제이며, 전체 adaptive trajectory가 같다는 뜻은 아니다.

### 4.2 Retired node의 재호출과 fresh branching

현재 메모리는 이미 평가한 payload와 복원 가능한 prefix를 retained STM/LTM 구조에 남기고, paid lookup·gate·revival을 거쳐 compatible 항목을 다시 사용할 수 있다. 현재 tree에서 배제됐다는 사실을 영구적인 지식 삭제와 동일시하지 않는다. Re-root·descendant·trained-epoch 상황을 따로 관측했다.

그러나 **과거 N/W/M2를 현재 live sampling statistics로 가져오지 않는다.** 복원한 계산값은 새 독립 관측이 아니며, 지원되는 exact prefix 뒤의 branching은 ordinary search 규칙을 따른다. 서로 다른 history/rule/epoch의 근사적 graph merge는 이번에 구현한 기능이 아니다. 이 경계가 transposition 재사용과 미래 메모리 수요 예측을 함께 연구하면서 잘못된 sampling credit을 막는다.

### 4.3 실제 pair trace

두 채널 쌍은 zero-based header index(4,5), (7,9), decay는1/2와9/10이다. \(\xi=x/(1+|x|)\)로 변환해

\[
q_{k,t+1}=\lambda_kq_{k,t}+(1-\lambda_k)\xi_{i_k,t}\xi_{j_k,t}
\]

를 계산한다. Query t의 gate는 **current12 features와 이전 q**를 입력으로 사용하고, 성공한 active query 이후에만 q를 commit한다. Terminal/static/bare query는 trace event를 만들지 않는다. 일반 query ordinal과 trace event clock은 다르며, 학습 sequence도 같은 reset 규칙을 쓴다.

G는12→8→1, T/B는14→7→1이며 모두113 trainable parameters다. B는 실제 trace 계산·보존 비용을 지불하면서 predictor의 마지막 두 입력만0으로 만든다. 동일 parameter 수는 같은 표현력·CPU 비용을 의미하지 않는다. T/B가 추가 temporal input을 평가하는 직접 control이다.

### 4.4 실제 student와 protected correction

F/M/G/T/B 학생은 각각 대응 teacher target을 사용한다. D/P/Q는 G target을 공유한다. 같은 lane/seed의 모든 arm은 동일 initial model과16개 train root 순서에서48회 SGD, learning rate0.08을 수행한다. D는 hinge weight0.25를 더한다. P/Q는 base SGD 후 **각 arm 자신의 \(\theta_B\)**에서 policy head만 보정한다.

Q는 hidden/value snapshot을 새로 만들고 head gradient를 명시적으로 계산한다. Candidate는 실제 float32 bytes로 저장·재로딩한다. Nonpolicy bytes, value MSE, base loss, hinge, sentinel 상태를 검사하고 거부 시 해당 post-base bytes로 복원한다. Primary SGD 결과 자체를 되돌리지 않는다. Original primary/head/direction tensors와 실패 prefix도 실제로 보존했다. [fit156.py](fit156.py) · [fit 독립 검토](FIT_REVIEW156.md)

초기19개 focused Torch 검증과 실제 root API3개 integration 검증이 수행됐다. 독립 리뷰에서 `torch.equal`을 byte equality로 표현한 증거-label 문제를 찾았고, 이전 기록을 보존한 채 integration에서 dtype·shape·contiguous raw bytes 검사를 추가했다. 무관한 driver 변경 후에는 다섯 loss/fit 함수 AST와 실제 source identity의 전이를 별도로 확인했다. [FIT_VERIFICATION156.json](FIT_VERIFICATION156.json) · [dependency transition](FIT_DEPENDENCY_TRANSITION_PANEL156.json)

## 5. 실행 설계와 이종성

Native23lanes는 다음과 같다.

| Family | Lane |
|---|---|
| Tic-tac-toe | tictactoe |
| Chess | chess, chess960 |
| Go | go5_cn; go9_cn/jp/kr; go13_cn/jp/kr; go19_cn/jp/kr |
| Gomoku | gomoku7, gomoku9, gomoku15_std/free/renju/omok/caro, rapfi15 |
| Connect4 | gravity_connect4 |
| Hex | hex5 |

모든23개 native lane에 실제 rule engine과 trainable SmallNet 경로가 있고, 실제 학생 fit·비용·native 대국에 포함했다. 외부는 조사된 현재 inventory 중 계약이 맞는 **8route, 19route–lane 조합, 18개 고유 native lane**을 사용했다. Korean Go3종과 Omok/Caro에 호환 external rule contract가 없다는 사실을 native coverage의 누락으로 바꾸거나 다른 규칙의 엔진으로 조용히 대체하지 않았다. Gomoku7의 Rapfi route는 계약이 맞지 않지만 NN7_X1_policy route로 외부 비교에 포함됐다.

| External route | 해당 lane 범위 | 대국 수 | 결과 |
|---|---|---:|---|
| OpenSpiel | tictactoe | 4 | 4패 |
| Stockfish | chess, chess960 | 8 | 8패 |
| GNU Go | Chinese5/9/13/19, Japanese9/13/19 | 28 | 28패 |
| Rapfi | gomoku9, 15free/renju/std, rapfi15 | 20 | 20패 |
| NN7_X1_policy | gomoku7 | 4 | 4패 |
| Rapfi_NNUE_policy | rapfi15 | 4 | 4패 |
| Pons | gravity_connect4 | 4 | 4패 |
| MoHex | hex5 | 4 | 4패 |

Engine/model/ISA alias를 독립 엔진으로 중복 세지 않았다. Readiness는 보존된241개 absolute asset path의 bytes와 실제8route의9개 decision 응답을 확인했다. 이는 availability 검증이며76개 실제 대국 결과와 별개다. [C06](C06.md) · [외부 결과](EXTERNAL_RESULTS156.json)

원래 external budget은 Stockfish512nodes, GNU Go level1, Rapfi100ms, MoHex128games/1s 등 서로 달랐다. 따라서76패는 현재 G/T 설정의 외부 경쟁력에 대한 분명한 음수 관측이지만 equal-compute Elo나 memory 효과의 단독 추정은 아니다. StudentM/P/Q 대국 결과를 이 externalG/T 결과로 대체하지 않는다.

## 6. 비용·학습·strength를 분리한 결과

### 6.1 Complete cost

CPU는 native process lifetime과 client CPU를 한 번씩 합산했다. Open, bind, warmup, query, close, destruction을 포함하며 nested timer를 다시 더하지 않는다. 두 timing window는 shared artifact·baseline을 가진 반복 측정이다. Controlled fit/build/game job은 timing window와 겹치지 않도록 했으나 background storage wait와 일반 host/cache/IO까지 완전히 격리된 benchmark host를 주장하지 않는다.

| Contrast | Fixed-logical geometric CPU ratio | CPU-threshold geometric CPU ratio |
|---|---:|---:|
| model_gate/legacy155 | 0.9385821041 | 0.9553334930 |
| model/legacy155 | 0.9806244830 | 0.9682349071 |
| gate/legacy155 | 1.0146253638 | 1.0062383888 |
| M/F | 0.9773227735 | 1.0044040455 |
| G/F | 0.9955619036 | 0.9933047465 |
| G/M | 1.0186623402 | 0.9889493684 |
| T/G | 1.0086327153 | 1.0052465497 |
| T/B | 1.0145306584 | 1.0161778444 |

CPU-threshold는 stopping을 바꾸므로 같은 logical work의 speedup credit으로 사용하지 않았다. Fixed-logical combined binding의 두 window는0.9194168535와0.9581468545였다. 평균만 보면 개선이지만 family별로 chess0.7221875061, go1.0132058633, gomoku1.0191117247이다. Chess 제외 사후 진단에서 geometric ratio0.9890920905와 additive−0.206942ms/query가 동시에 나오는 것은 서로 다른 가중량을 평균하기 때문이다.

Binding의 n=1/2/8/32 ratio는 각각 **0.9772943523 / 1.0126953546 / 0.9264779983 / 0.8463495351**이다. n2 whole-session saving은−0.254760ms였다. Mutation 분석에서도 모든 길이의 parity·coverage가 적격이고, 양의 관측 절약 길이는[1,8,32]로 남았다. 이를 n≥8이면 항상 이익이라는 정책으로 일반화하지 않는다.

### 6.2 실제 학습 결과

아래 손실은 공통 heldout reference에 대한 것이다. Reference는 frozen evaluator의128 logical search와 미방문 typed action의 명시적 root-value imputation을 사용한다. Policy-index별 최소 typed Q와 alias floor를 포함하지만 true-Q의 uniform error bound는 없다.

| Contrast | Test base 개선 | Test hinge 개선 | Proxy regret 개선 | Fit CPU geometric ratio |
|---|---:|---:|---:|---:|
| M/F | +0.0076660668 | +0.0254383592 | +0.0009973029 | 0.9336145069 |
| G/F | +0.0028615825 | +0.0258801390 | +0.0008015594 | 0.9426165964 |
| D/G | −0.0328199570 | +0.7603852344 | +0.0127232988 | 0.9930667761 |
| P/G | +0.0089045192 | +0.0688874497 | +0.0022464006 | 5.0424704177 |
| Q/G | +0.0102871045 | +0.0679301166 | +0.0022464006 | 4.5068392024 |
| Q/P | +0.0013825854 | −0.0009573331 | 0 | 0.8937760322 |
| T/G | +0.0101832492 | −0.0057830013 | +0.0000660904 | 1.0009341277 |
| T/B | +0.0106915345 | +0.0196766021 | +0.0001053019 | 1.0004746888 |

P는2,208회 중2,065회, Q는2,062회 보정을 수락했다. 각각143·146회는 실제 저장 후보의 base loss 증가로 거부했고 local nonincrease violation은0이었다. 이 guard는 training batch와 자신의 post-base 모델만 보호한다. Heldout 일반화, 다른 arm의 최종 모델, 게임 승률까지 보호하지 않는다.

Q/P의 모든23lane 평균 fit CPU가 낮지만 heldout 개선은 고르지 않다. Gomoku family의+0.0119354725 대부분이 `gomoku15_renju`의+0.0951241255에서 나온다. Go family는−0.0036402583이며 `go9_cn`이−0.0327934027이다. Renju lane을 제외한 사후 재집계는−0.0005980968이다. T/G의 tic-tac-toe 기여는 전체 macro보다 크고, 이를 제외한5family 평균은 음수다. 이 진단으로 기존 test panel에서 모델·checkpoint·유리한 family를 다시 선택하지 않았다.

### 6.3 실제 native 게임

N개 시작 중 W/L/U를 승/패/unknown 수라 하면 net-win completion interval은

\[
[(W-L-U)/N,\;(W-L+U)/N]
\]

이다. 이 구간은 unknown을 모두 가능한 결과로 완성했을 때의 유한 범위이며 confidence interval이 아니다. Censor, crash, protocol error, rule-void를 draw/loss로 대체하지 않는다. Aliased weights는 null control로 별도 기록하고 strength credit에서 제외한다.

| 비교 종류 | Contrast | Starts | Unknown | Equal-family completion bounds |
|---|---|---:|---:|---|
| 같은 evaluator의 search | M/F | 46 | 11 | [−0.375,−0.125] |
| 같은 evaluator의 search | G/M | 46 | 14 | [−0.225,+0.075] |
| 같은 evaluator의 search | T/G | 46 | 13 | [−0.079166667,+0.204166667] |
| 같은 evaluator의 search | T/B | 46 | 12 | [−0.291666667,+0.108333333] |
| 학습 weight, 양쪽 F search | M/F | 92 | 18 | [+0.002083333,+0.252083333] |
| 학습 weight, 양쪽 F search | G/F | 92 | 16 | [−0.2875,+0.279166667] |
| 학습 weight, 양쪽 F search | P/G | 92 | 21 | [−0.102083333,+0.272916667] |
| 학습 weight, 양쪽 F search | Q/P | 184 | 32 | [−0.171875,+0.094791667] |
| 학습 weight, 양쪽 F search | T/G | 92 | 18 | [−0.116666667,+0.2] |

**표의 starts와 strength-eligible 모집단은 다를 수 있다.** Weight G/F는92 starts 중4개 byte-alias null games를 제외해88개가 eligible이며 tic-tac-toe family의 eligible 관측이 없다. 표시된 bound로 전체6family coverage나 strength credit을 주장할 수 없다. Weight Q/P는184 starts 중4개 aliases를 제외한180개가 eligible이고 unknown32개는 그대로 남는다. 그 bound는 해당 eligible 관측과 고정된 family weight로 계산했다. 나머지 비교에도 같은 alias·eligibility 규칙을 적용했다.

Search M/F의 pooled interval은[−0.391304348,+0.086956522]로0을 포함한다. Go20starts·Hex2starts를 pooled로 세는 것과 family마다1/6을 주는 것은 다른 estimand이므로 모순이 아니다. Equal-family 구간이 음수라는 사실을 숨기지 않되 모집단 우열의 신뢰구간으로 부풀리지 않는다.

가장 유용한 후속 신호는 **online memory와 offline memory teacher를 분리**하는 것이다. Search M/F는 음수지만 weight M/F는 같은 F search 아래 양의 완료 범위를 보였다. 현재 작은 패널에서의 신호이며, 새로운 panel/seeds에서 확인할 다음 후보의 근거다.

![검증된 원자료에서 직접 그린 비용·학습·대국 결과](figures/QUARTZ156_RESULTS.svg)

그림의 구간은 unknown completion의 유한 범위이며 confidence interval이 아니다. [PDF](figures/QUARTZ156_RESULTS.pdf) · [PNG](figures/QUARTZ156_RESULTS.png) · [그림 source identity](figures/FIGURES156.json)

## 7. Mutation recovery와 실제 MathHarness 반영

### 7.1 과거 후보를 어떤 범위에서 복구했는가

복구 context는 **1,071 =과거1,051+최종155후보20**이다. Retained payload library의 **791개 identity**와 원래 failure/status/source pointer를 확인했다. 이는791개 실패한 whole algorithm을 다시 구현·실행했다는 뜻이 아니다. [실제 mutation closure](MUTATION_CLOSE156.md) · [원시 카탈로그](MUTATION_CLOSE156.json)

| Retained object 종류 | 수 |
|---|---:|
| Exact AST source segment | 24 |
| Literal text | 35 |
| Numeric literal | 593 |
| Structured registry payload | 139 |
| 합계 | 791 |

| 과거1,051context의 해석 가능 범위 | 수 |
|---|---:|
| Numeric-only, 실행 알고리즘 payload 없음 | 779 |
| Substantive retained payload reference 해결 | 212 |
| 별도 payload 없이 final candidate record만 내장 | 40 |
| Resolvable payload reference 없음 | 20 |

같은 object를 여러 context가 참조할 수 있다. 숫자만 남은 prior를 코드로 되살렸다고 표시하거나 unresolved 항목을 resolved로 바꾸지 않았다. 실제 선택된 consumer는 immutable binding, past-pair gate, guarded cached/algebraic Q다. 그 밖의 recipe는 원 실패를 유지한 별도 prospective proposal이다.

실제 mutation 분석은4,232cells,5,152 comparisons,1,840 acquisitions, P/Q 각각46fits를 읽었다. **Physical evaluation을 줄였지만 whole CPU를 줄이지 못한 comparison712개**가 있어 physical savings와 전체 성능을 분리해야 한다. T의 두 관측 벡터에 대한 offline route flip35개는 실제 live-policy counterfactual35개가 아니다. 전체 input/state 경로가 같지 않으므로 형식화한 sensitivity 범위로 남겼다.

공개한8개 recipe는 긴 binding horizon64/128, 새 panel의 four-scope factorial, epoch episode2/8/32, trace decay grid, protected margin grid, Gram geometry, whole-segment inactive certificate, conditional long-memory write/revival이다. 기존 API로 표현되는 앞3개를3,220개 future argument object로 전개했지만 **실행 수는0**이다. [기계 판독 가능한 후보](FUTURE_PARAMETER_PROPOSALS156.json) · [future arguments](FUTURE_PROBE_ARGUMENTS156.json)

최초 C08 mutation 실행은 **15/20 current-stage candidates**의 실제 snapshot을 사용했다. C10 callback은 실제로20번째 후보를 등록한 뒤 immutable 최종 harness를 입력으로 `--require-current-complete`를 실행한다. 최종20개 후보와 정확한 가중치·mutation identity는 [FINAL_RESEARCH156.json](FINAL_RESEARCH156.json)에서 확인한다. 초기15개 가중치를 최종20개 값으로 해석하지 않는다. 역사적1,071context 복구와 현재 cycle20후보는 서로 다른 count다.

### 7.2 실제 데이터가 가중치에 들어간 경로

동결 규칙은 cost, learning, strength namespace를 분리한다. Parent log-priority는0.25배 lineage prior로만 전달하고 과거 실험을 새 evidence로 재credit하지 않는다. 각 event의 increment는[−1,1], log-priority는[−4,4]로 제한하며 제안 weight는

\[
w_i=0.2/N+0.8\frac{\exp(q_i-\max q)}{\sum_j\exp(q_j-\max q)}
\]

로 계산한다. 이는 탐색 자원 배분의 명시적 heuristic이며 Bayesian posterior나 승률이 아니다. 이론, 구현 테스트, 외부 unequal-budget WDL, 아직 실행하지 않은 reserve에는 empirical credit을 주지 않았다. [규칙](HARNESS_RULES156.json) · [updater](credit_results156.py)

실제 원시 report를 재구성한 뒤 **9events, blocked0**을 적용했다. Event별 raw component 참조의 합계는1,560이며 namespace/context가 붙은 참조 수일 뿐 독립 시행 수가 아니다.

| Event | Candidate | 실제 score |
|---|---|---:|
| binding_cost | N156-R01 | +0.0914451421 |
| trace_cost | N156-R09 | −0.0124009254 |
| Q_fit_cost | N156-R07 | +0.1620147375 |
| Q_heldout | N156-R03 | +0.0001961206 |
| trace_heldout | N156-R09 | +0.0018254415 |
| trace_search | N156-R09 | 0 |
| trace_blind_ablation | N156-R09 | 0 |
| Q_weight_games | N156-R03 | 0 |
| trace_weight_games | N156-R09 | 0 |

Cost score는 평균 log2 ratio의 음수다. Learning score는 각 matched fit의 clipped 상대 base/proxy 개선을 계산한 뒤 집계하므로 위의 absolute loss delta와 다르다. 네 strength event는 해당 완료 범위가0을 포함해 score0이다. 테스트를 많이 통과했거나 충분히 많은 game을 실행했다는 이유로 양의 점수를 만들지 않았다.

적용 직후 **15candidate snapshot**에서 R01 weight는6.8570%→7.2798%, R07은6.7490%→7.5898%, R09는6.4931%→6.3492%였다. 양의 작은 learning score를 받은 R03도 다른 후보의 상대적 상승과 정규화 때문에6.6363%→6.5443%로 바뀌었다. **이 값을 최종20candidate weight로 부르지 않는다.** 후속 stage 후보가 들어오면 floor와 분모가 바뀐다. [적용 원본](HARNESS_UPDATE156.json) · [정확한 field copy](HARNESS_UPDATE_BRIEF156.json)

원 update report SHA는 `d283a0039109ff46378c147955af75e1c33ca6e7b33584fe3df2001da58f9877`, 해당15candidate post-update harness SHA는 `0052f88fef1637aff8a371c4528f787586396e370cf2180017c8b25ac6aa13e2`다. Raw report→derived score 검증과 중복 seed coverage의 실제 updater 결함은 수정 전 synthetic 반례로 재현하고 수정했다. 같은 event 재시도는 정확한 context/raw/score를 대조해 재사용하며 두 번 반영하지 않는다. [독립 credit review](CREDIT_REVIEW156.md)

## 8. MCTS·수리물리·인지과학 대응

UCT의 generative-model·exploration 가정, smooth-tree pruning의 실제 smoothness 조건, convex-regularized backup의 objective를 문헌 원문과 구별했다. 현재 neural PUCT가 그 논문들의 모든 보장을 상속한다고 쓰지 않았다. 유한 action의 free-energy 항등식

\[
B_\tau(v)=\tau\log\sum_a e^{v_a/\tau}
=\max_{p\in\Delta}\{p\cdot v+\tau H(p)\}
\]

및 \(\|v-w\|_\infty\le\delta\Rightarrow |B_\tau(v)-B_\tau(w)|\le\delta\)를 computational bridge로 유도했다. \(\tau\)는 payoff 단위의 알고리즘 parameter이며 측정된 뇌의 열역학적 온도가 아니다. Production156은 ordinary backup을 유지했다. [MCTS foundations](MCTS_FOUNDATIONS156.md)

| 원전·기전 | Quartz에서 사용한 형식적 구성 | 이번 구현 범위 |
|---|---|---|
| [Continuous Thought Machines](https://pub.sakana.ai/ctm) | 선택된 과거 활동쌍의 coactivation 통계 | Query header의 두 pair EMA만 구현; NLM·내부 neural ticks를 갖춘 full CTM 아님 |
| [Continuous Memory Machines](https://pub.sakana.ai/cmm) | STM/LTM 역할 분리, write/abstain 후보 | Dense attention의 sink가 FLOPs를 생략한다는 주장을 하지 않음; reserve |
| [Plastic recurrent models](https://github.com/SakanaAI/plastic-rnns) | Controller-side plastic readout와 norm-controlled update, 명시적 zero branch | Full plastic CTM 미구현; evaluator가 plastic하면 identity/invalidation 계약 추가 필요 |
| [Benna–Fusi synaptic consolidation](https://doi.org/10.1038/nn.4401) | 두 compartment의 bounded passive coupling | L10의 국소 안정성만 유도; 원전의 memory capacity scaling을 이식하지 않음 |
| [Adaptive spiking-memory model](https://arxiv.org/abs/1803.09574) | 성공한 query clock에 따른 adaptive threshold | SNN 전체 미구현; biological time과 query index를 동일시하지 않음 |
| [Prioritized replay](https://www.nature.com/articles/s41593-018-0232-z) | 예상 수요×유용한 계산량과 retention 비용을 구별 | L8 episode value와 conditional recall의 구성적 동기 |

13개 인지·ML 문헌과3개 MCTS primary source의 조건·제한은 [LITERATURE156.md](LITERATURE156.md)와 [LITERATURE156.json](LITERATURE156.json)에 남겼다. Plastic CTM의 해당 full OpenReview paper는 retrieval이 막힌 부분이 있어 author material로 확인한 mechanism과 미확인 theorem을 구별했다. Sakana 이름을 붙인 것만으로 새 architecture나 성능 증거를 만들지 않았다.

## 9. 검증, 실패 보존, 게시·복원 상태

첫 실제 readiness 시도는 부모152 validator의32/8/8/2 count와 동결156의16/4/4/2 count가 달라 실패했다. Source/log를 보존하고156 contract를 읽는 validator로 수정했으며 seed/split/objective를 바꾸지 않았다. 두 번째 실제 readiness는13개 phase,399.01wall seconds, exit0으로 완료됐다. Resume 검사도 이전 before/after source identity가 모두 현재 input과 같아야 재사용하도록 보강했다. 이 실패는 수학 오류나 게임 패배로 재분류하지 않았다.

C05 commit `d2cf35ba306237dbb37ad9b234882051c3071960`의 [CI run47479248929](https://github.com/cosmosapjw-quantum/quartz/actions/runs/47479248929)에서는 Rust release839passed/0failed/89ignored, feature 구성880passed/0failed/89ignored와 real-loop smoke 성공을 관측했다. Ruff는764개 파일의 재포맷이 필요하다고 판정했고213개는 이미 formatted였으며, pytest는 skipped였다. 부모 관측의737개와 달리 이번 scope의 파일도 포함되므로 모든 formatting 실패를 기존 문제로 분류할 수 없다. 따라서 **전체 CI 성공은 아니다.** 이 관측은 C05 exact commit의 것이며 최종 HEAD CI는 외부 closure receipt에서 별도로 확인해야 한다. [CI 관측 원본](C05_CI_OBSERVATION156.json) · [원문 보존 압축 전이](CI_LOG_ARCHIVE_MAP156.json)

| 작업 축 | 작성 시점 상태 |
|---|---|
| R01–R10 유도·동결·단계 게시 | 완료; R10 HEAD `659a318b581b3edecd1cf5b333f833a650a7ab98` |
| C01–C05 구현·focused/integration 검증 | 완료; C05 외장 mirror도 exit0·verified |
| C06 readiness 및 독립 snapshot | 실행·Git 게시 완료; 외장 mirror 진행 중 |
| C07 frozen science | 비용·학습·native/external 실행 완료 |
| C08 reconciliation·9event credit·mutation analysis | 실제 데이터 분석/반영 완료; 현재15/20 stage catalog snapshot |
| C09 독립 수치·과학 해석 | 완료; 본 보고서와 SCIENTIFIC_REVIEW156 |
| C06–C10 정식 게시·최종 외장 복원·중복 정리 | 진행 중; 최종 receipt 전 완료 주장 안 함 |
| M-teacher student delivery | all46model export 및 실제 native implementation probe46개 완료 |

M delivery는 두 seed1565101/1565103의23lane 전체46개 M model을 실제로 내보냈다. 총4,881,720bytes이며, 일부 좋은 model이나 seed를 선택하지 않았다. 실제 실행은7.4298wall seconds, exit0이었고46개 calibration-root native probe에서 immutable model-only binding, `cpu_fresh156`, gate 미사용 및 Python/native inference 일치를 확인했다. [배포 README](deployment156/README.md) · [manifest](deployment156/MANIFEST156.json) · [실제 검증 receipt](DEPLOYMENT_ACTUAL156.json). Manifest SHA는 `9222320132066ceb060b364485b6b8a9b1ec711883bf46a601b4b86a67f99ccc`다. 실행에는 동일 checkout과 완전히 검증된 원래 RUN이 필요하다. 이 검증은 새로운 fit·game·strength evidence가 아니며, background mirror와 겹친 implementation check 시간을 benchmark 성능으로 해석하지 않는다.

Backup은 새 cumulative bundle·현재/과거 CAS·manifest를 확인한 후 superseded bundle만 정리하는 계약이다. 최종 independent restore는 source tree/HEAD뿐 아니라 model, engine asset, executable mode와 실제 runtime probe를 확인해야 한다. HOT/OPS 중복 삭제도 그 readback 뒤의 별도 작업이다. 이 절차를 구현·시험했다는 사실과 실제 C10 복원/삭제를 완료했다는 사실은 구별한다.

## 10. 다음 연구의 결정

Origin157의 우선순위는 **M teacher → bound F deployment**다. Online memory의 음수 결과에서 교사 데이터 생성이라는 유용한 부분을 분리해 살린다. 다음으로 **cached-autograd P**를 추가해 hidden reuse의 비용 이득과 algebraic Q의 numerical trajectory 변화를 분리한다. n2의 음수 절약, Go의 Q 회귀, external76패는 새 panel과 matched-compute 비교를 설계하는 직접 근거다.

기존 test 결과로 parameter, checkpoint, 유리한 lane을 다시 고르지 않는다. 새 panel/seeds, 원본156 replay와 prospective157 evidence의 분리, 양쪽 실제 전체 CPU를 관측하는 external comparison이 필요하다. 세부 실행 사양과 R/C 단계별 산출물은 [NEXT157_SPEC.md](NEXT157_SPEC.md)에 명시했다.

## 근거 identity 요약

완전 결과 SHA는 `e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86`, exact summary copy SHA는 `44cb7cec3081e612457edc781ed114956af51ff369e81e2e87b5ee944be6845c`다. 독립 산술 검산은80macro·22cost·279completion rows·9native contrasts·8external routes를 재계산해 일치했다. 이론 SHA는 `ca21f4eff83ab417507be0bce03acee308fad4476433c668d8c906b15ea673d6`, fit producer SHA는 `96e5ae8d31ff58cb54f10fd561d6c7edfd4d6d9b8bd50620df4010eda064b2b3`, analyzer SHA는 `94487d4d27d1956f494fbea693ede82c16cd679cd91d0227a7ab7e4b3ad0f215`다. Hash는 artifact identity이며 그 자체가 과학 명제의 증명은 아니다. [독립 calculation receipt](SCIENTIFIC_CHECKS156.json)
