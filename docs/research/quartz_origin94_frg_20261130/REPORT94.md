# Quartz Origin94 — FRG 이론에서 실제 정책까지

2026-11-30, Asia/Seoul. 이번 연구는 완료된 Origin93의 b88f087ec5c432013ddb5bfbf316dea31a96ed14에서 이어진 한 사이클이다. 첨부 FRG ZIP을 실제 입력으로 사용해 이론 R1–R10과 코딩 C1–C10을 수행했다. 최종 선택은 **소규모 신경망 COMPACT_GEOM, Rapfi Q64 유지**다. 신규 후보의 성능 향상은 이번 독립 대국에서 입증되지 않았다.

## 실제 산출

- 원본 ZIP의91개 검사 재현, 새로운 이론33개 named check, 독립 이론 검토11개 check.
- 공동 payoff/cost 불확실성, Gaussian entropic approximation, 단계 간 동일 family 법칙을 공유하는 deterministic witness, 변화사건 가치와 control/occupancy 관계의 수식·실행 커널.
- 8개 기본 phenotype과 실제 crossover/mutation으로 만든3개 자식, 총11개 새 readout. 누적 데이터를 실제16,384-slot mutation bank에 반영.
- Rapfi 첫 resident probe에서 남은 cap64/96을 선택하는 native opt-in 경로, 같은 NNUE 평가기와 B128 상대를 쓰는 실제 대국.
- 6,012개 새 small-NN terminal game과328개 Rapfi terminal game/continuation. 과거864개 재사용 대국은 새 실험에서 제외해 기록.
- 실험850,924회, dispatch/smoke555회를 합한851,479회 metered physical NN/NNUE 호출. 표의 own cost와 전체 양측 호출 합계를 구분.
- 독립 구현 검토 Caution/PASS_SCOPED, 남은 material blocker 없음. 기본 정책 승격과 P2 성능 인증은 별개다.

자세한 원자료 판정과 전체 arm 수치는 [INFERENCE94.md](INFERENCE94.md), [SUMMARY94.json](SUMMARY94.json), [AUDIT94.json](AUDIT94.json), [RAPFI_AUDIT94.json](RAPFI_AUDIT94.json)에 있다.

## 이론에서 코드로 이어진 부분

같은 도달 상태와 continuation 법칙에서 previous/current 추천의 차이를 D=Y_previous-Y_current, F=C_future,previous-C_future,current로 두었다. 새 readout은 M=D-lambda*F의 posterior conditional mean과 covariance를 사용한다. 이미 지불한 root 비용은 같은 상태의 추천 비교에서 상쇄되지만, 새로운 probe를 구매할 때는 그 증분비용을 반드시 추가한다.

공동 covariance가 Sigma이면 net variance는 Sigma_YY+lambda²Sigma_CC-2lambdaSigma_YC다. 이는 단순 항등식이지만, 실제 구현이 payoff variance만 사용하거나 predictive variance와 mean uncertainty를 혼동하면 다른 결정을 만든다. policy94.py는 물리적 호출 단위를 복원한 공동 mean covariance에 이 투영을 적용하고, diagonal ablation을 별도 후보로 남겼다.

유한 법칙에서 entropic value는 -log E exp(-beta*M)/beta이며, Gibbs/KL variational identity로 정식화했다. Gaussian이면 mean-beta*variance/2로 계산된다. 실제 회귀 계보의 marginal posterior는 Student-t이므로 이 식은 **Gaussian working approximation**으로만 구현했다. Student-t의 존재하지 않는 지수모멘트를 정확한 양으로 사용하지 않았다.

Common-law witness는 각 context별로 서로 다른 최악 법칙을 선택하지 않는다. 동일한 family 가중치 draw가 stage와 context 전체를 함께 정의하게 만들고,8개 cell에 대한256개 deterministic mask를 직접 비교한다. F04와 FX1의 개발 목적값은 각각0.0964347,0.1069206이지만, 이 수치는 supplied reached-population/law-set에 대한 값이다. 실제 whole-game 개선을 보장하는 empirical coverage나 occupancy certificate로 해석하지 않는다.

변화사건 A={probe 이후 추천 수가 바뀜}에 대해 continuation/reset 조건이 같으면 계산가치는 p_change*m_changed-lambda*E[root_extra]다. 실제 Rapfi 데이터에서 이 분해를 정확한 분수로 재계산했다. TRAIN은1/22의 변화와 conditional future net3.536이 양의 평균을 만들었지만, CAL은1/16의 변화와 conditional future net-0.676으로 평균값이 음수가 되었다. 이 결과는 다음 모델이 변화 확률·조건부 이득·비용을 공동으로 다뤄야 한다는 구체적 구현 방향을 준다.

정보 압축에서는 전체 covariance의 trace보다 목적 방향 v=(1,-lambda)의 손실 vᵀE_Tv를 측정한다. 주어진 Gaussian 법칙의 one-step KG 손실은 sqrt(vᵀE_Tv/(2*pi))로 제한된다. 실제 개발 자료에서 CORE/FISH projection을 계산했으며, 이 결과는 fitted-law 진단으로 보존했다. 신경망 자체를 압축해 성능이 좋아졌다는 주장은 하지 않는다.

전체 유도·가정·증명·극한·반례·수치 오차는 [THEORY94.md](THEORY94.md)와 [theory94_kernel.py](theory94_kernel.py), 구현 계약은 [IMPLEMENTATION_CONTRACT94.md](IMPLEMENTATION_CONTRACT94.md)를 따른다.

## 누적 데이터와 MathHarness의 실제 연결

첨부 파일은 FRG, 즉 Filtered Relational Geometry의 이론 패키지다. SHA256은646631200349b8f56ee065ebade70b3384db519ca0e00410b4ff4a7c31347b31이다. fit94.py는 ZIP 해시를 확인하고 계약 JSON이 실제 ZIP member와 byte-identical인지 검사한 뒤 필수 record와 가격을 읽는다. [FRG_INPUT_CONSUMPTION94.json](FRG_INPUT_CONSUMPTION94.json)에 사용한 항목을 남겼다.

517개 unique paired row를 적합에 사용했다. 이 중452개는 예전 prior 역할의 자료이고,65개는 이후 실제 도달 상태 자료이며48개 family에서 왔다. old93 ARENA의48개 family는 이번 개발용 proposal credit에 편입했다. 현재94 CAL/ARENA는 적합이나 가중치 갱신에 사용하지 않았다.

과거 raw gene의 뒤에서 덮어써진 token에 credit를 주지 않도록 compiled phenotype으로 연관성을 계산했다. 연속 질량이 실제 mutation sampling에 반영되도록16,384-slot bank로 정량화했고 최대 확률 근사오차는3.1478e-5였다. NET_LCB 질량은8→9.0436295, INTERACTION은10→10.2363090, TRANSFER는23→23.7159775가 되었다. 이는 confounded proposal association의 반영이며, 새 operator의 인과적 성능 증명이 아니다.

| 자식 | 약한 부모에서 보존한 요소 | 실제 새 phenotype |
|---|---|---|
| FX0 | F00의 CORE | CORE + NET_LCB + LOCAL |
| FX1 | F05의 FISH | FISH + WITNESS + LOCAL |
| FX2 | F06의 INTERACTION | INTERACTION + NET_LCB + TRANSFER |

상세 계보는 [HARNESS_LINEAGE94.md](HARNESS_LINEAGE94.md)에 있다.100개 과거 프로그램/330개 family 계보를 이어받았지만 이번에 과거 모든 프로그램을 개별 재시험한 것은 아니다. 실제 새 시험 범위11개와 계보로만 남아 있는 구조를 분리했다.

## 독립 대국 결과

Small-NN은7x7 K4, checkpoint101/41/211 각각에서 동일 checkpoint의 baseline B32 MCTS와 대국했다.48개 새 family×3 checkpoint×양색이므로 각 arm288국,16 arms 총4,608국이다. 새 후보들의 score는 모두0.805556, own NN 호출은214회였다. GEOM은 같은 score에190회였다. CAL의 eligible changed-stop은0개, ARENA에서는 후보당3개였다. 실제 readout은 달라졌지만 승패·총 호출 수 개선으로 이어지지 않았다.

Rapfi는15x15 freestyle, 같은 pretrained NNUE/B128 baseline에서24개 새 family×양색×6 arms=288국을 수행했다.

| Rapfi 정책 | Score | NNUE/own move | 실행 CPU s/game |
|---|---:|---:|---:|
| Q64 | 0.458333 | 37.985507 | 0.148843 |
| Q96 | 0.489583 | 57.891549 | 0.252776 |
| PROBE_LEARN | 0.489583 | 55.299169 | 0.258541 |

PROBE_LEARN은 Q64에 비해 score 차이+0.03125, family bootstrap의 탐색적95% 구간[-0.041667,0.104167]이었다. 수당 호출은45.58% 증가했고, lambda=.002에서 signed priced net은-0.618208, 구간[-1.242594,-0.147331]이었다. CAL에서 고정한 Q64 유지가 타당한 이번 선택이다.

Q64 대 Q96의 호출 절감 점추정은34.3851%지만 구간은[28.1800%,39.1390%], score 차이는-0.03125에 구간[-0.104167,0.041667]이었다. 원래 A1 baseline/비열등성 gate가 충족되지 않았으므로 P2를 달성했다고 보고하지 않는다. 모든 구간은 family 단위4,000회 bootstrap의 marginal exploratory interval이며 동시보장이나 보편적 동등성 주장이 아니다.

![Audited priced-utility comparisons](RESULTS94.png)

## 발견한 오류와 수정

이론 계산에서는 작은 분산 방향을 서로 다른 pseudoinverse cutoff로 처리하던 projection 오류와 작은 beta에서의 entropic cancellation을 수정했다. 독립 지원공간을 일관되게 whitening하고 exact zero-variance 조건을 검사하며, finite-law entropy는 expm1/log1p로 안정화했다. 기존 실패 출력은 보존했다.

Rapfi 원자료에는 파생 request.history가 Python 가변 리스트를 공유하는 기록 오류가 있었다.9,340개 전 row에서 native receipt의 실제 prefix가 독립 대국 경로와 일치함을 검사했고,9,226개의 파생 alias가 정확히 어느 최종 리스트를 가리켰는지도 확인했다. 원시 shard는 수정하지 않았다. 감사기는 이 관계를 먼저 검사한 뒤 요청을 복원한다. 반복 proof의 wall_ns를 과학적 내용 동일성에 넣던 문제도 별도로 수정했다.

실험 원본 runner는 고정한 채, 다음 실행용 [rapfi94_safe.py](rapfi94_safe.py)에 history copy와 독립 source/context guard를 구현했다. 실제 execute 함수의 이전 실패와 새 성공을 mocked transport로 확인하는8개 검사를 통과했다. 이 수정본으로 새로운 대국을 실행했다고 주장하지 않는다. NN 감사기의 Git cwd 문제는 git -C ROOT로 고쳤으며 과학적 자료에는 영향이 없었다.

Rust 회귀는678개 통과, 실패0,89개 ignored였다. 신규 FRG 정책 검사는6개 통과했다. 독립 C9는15개 identity/optimizer/selection 검사와 정확한 paired-game identity 검사, Rapfi probe 결정1,468개의 재계산을 수행했다. [CODE_REVIEW94.md](CODE_REVIEW94.md)에 검토 범위와 주의 판정이 남아 있다.

## 원래 동기와 다음 단계

최초 이론 문서15f3a198, 초기 TAI PRD3bcaa435, THESIS7241ad0c를 원 Git object로 다시 확인했다. 비용을 지불하는 의사결정 개선이라는 P1 방향은 이어가되, 이번 fixed-price/working-risk 모델이 완성된 단일 원리 controller라고 주장하지 않는다. P2의 정확한 A1/≥30%/NI 조건은 그대로 유지한다. P3의 emergent signature는 이번에 검증하지 않았고, P4의 CPU 비용은 별도로 보고했다. [DRIFT94.md](DRIFT94.md)에 보존·근사·미검증 상태를 나눴다.

다음 연구의 우선순위는 **자연 변화사건 rate·조건부 이득·추가 계산비용을 공동 사후분포로 학습하는 hurdle acquisition controller**다. 수가 바뀐 경우의 큰 label만 학습하지 않고 전체 노출 분모와 표집확률을 보존해야 한다. 현재 구현된 first-probe callback, shared-law witness, covariance risk, 안전한 request snapshot을 이 구성의 부품으로 사용할 수 있다. 구체적인 새 context, 데이터 수집, freeze와 성능 gate 순서는 [NEXT94.md](NEXT94.md)에 있다. 이번 C10 종료 이후 두 번째 연구 사이클은 실행하지 않았다.

## 게시·복구 경계

모든 단계와 추가 freeze는 research/quartz-origin94-frg-20261130 브랜치에 게시했다. 각 commit마다 parent93를 기준으로 cumulative Git bundle을 만들고 verify·원격 HEAD 일치를 확인한 뒤 이전 같은 사이클의 bundle만 제거한다. 유일한 parent93 bundle 및 체크포인트·원자료·실험 바이너리는 보존한다. 신규 Rapfi 바이너리는 BACKUP_BIN94.json에 복구 경로와 SHA를 기록하고, 동일한 NN 바이너리는 보존된 parent 백업을 참조한다.

최종 Git SHA를 문서 자신의 내용에 넣는 자기참조를 피하기 위해, 마지막 commit 이후 close94.py가 FINAL94.json을 백업 위치에 기록한다. DAG94.json의 단계열, ARCHIVE_MANIFEST94.json의 산출물 SHA, 모델 freeze Git blob,30개 raw shard, 현 HEAD/remote/bundle 및 clean worktree를 확인한다. 이것이 C10 완료 영수증이다.

## 참조한 원전

- Sezener and Dayan, Static and Dynamic Values of Computation in MCTS (2020): https://proceedings.mlr.press/v124/sezener20a.html
- Frazier, Powell and Dayanik, The Knowledge-Gradient Policy for Correlated Normal Beliefs (2009): https://optimallearning.princeton.edu/Papers/Frazier%20Powell%20Dayanik%20CorrelatedKnowledgeGradientJOC.pdf
- Dean and Givan, Model Minimization in Markov Decision Processes (1997): https://cdn.aaai.org/AAAI/1997/AAAI97-017.pdf
- Kakade, On the Sample Complexity of Reinforcement Learning, §5.2: https://homes.cs.washington.edu/~sham/papers/thesis/sham_thesis.pdf

문헌의 모델과 가정을 현재의 공동 payoff/cost·continuation·physical-call 계약에 맞춰 한정했다. 새 일반정리의 우선권이나 strong no-go를 주장하지 않는다.
