# Origin101 이후 실행할 연구

이번 문서는 다음 연구의 제안이며 Origin102를 실행했다는 기록이 아니다. 이번 사이클의 코드·모델·family·분석 freeze는 유지한다.

## 1. 먼저 여러 root 후보의 정보가 실제로 필요한 NN 상태를 만든다

Origin101의 신규 candidate active root154개는145개가 k=0,9개가 k=1에서 끝났다. 이미 평가한 root edge가 둘 이상인 active root는 없었다. PAID_PRIOR의 추가1승은16primary family중 하나의 checkpoint211에서 발생했고, PC_ADD/PC_JOINT의 독립적인 추가 payoff 이득은 없었다. 따라서 다음 목표는 단순히 대국 수를 늘리는 것이 아니라, 정보 구매가 필요한 상태를 명시적으로 만들어 controller–MCTS 상호작용을 시험하는 것이다.

구현할 단위는 frozen NN을 바꾸지 않는 pair-query 정보행동이다. 기존 stopped-root/proof/safe mask와 incumbent을 보존하고, 모호한 root에서만 incumbent/rival에 한 번씩 실제 query를 구매한다. 메타 controller는 구매 여부와 이후 추천을 담당한다. 결과를 보기 전에 정보행동 후보, query 예산, 상태 생성 규칙과 acceptance gate를 고정한다. 추가 구매가 없어도 되는 상태에서는 현재 cheap-prior 경로로 돌아간다.

새 평가 family는 controller의 승패로 선별하지 않는다. 합법성·비종료·복수 safe 후보, 사전 정의한 budget 단계와 ambiguity 조건으로 생성하고, 모든 생성/탈락 사유와 과거 canonical-family 제외를 기록한다. 최소 두 root edge를 관측하는 strata와 기존 cheap-prior strata를 분리해 보고한다. k=2/4의 실제 trajectory coverage를 명시적으로 확보하고, 그 전에는 현재 k=0/1 검증을 확장해 주장하지 않는다.

비교는 동일 NN의 baseline MCTS를 상대하는 PAID_PRIOR, pair-query, pair-query+prediction-error, pair-query+동일 변수 interaction의 순차 ablation이다. 동일 family·checkpoint·역할에서 비교하고, head가 공유한 한 승리를 독립 복제로 세지 않는다. 제어기의 예측 목표는 payoff와 실제 추가 비용이며, 사람 GM의 통계 지표를 runtime 입력이나 직접 최적화 대상으로 넣지 않는다.

## 2. H50를 실제 총비용 기준으로 가볍게 만든다

Rapfi H50와 D50의32쌍은 같은 최종 착수열·winner를 보였고 H50가113physical calls를 줄였다. 그러나 arena에서 H50의 평균 CPU는 D50보다 약19.69ms/게임 높았다. 따라서 physical call 절감만으로 runtime 개선을 선언하면 안 된다.

다음 구현은 guard interval 계산과 receipt 직렬화의 공통 부분 재사용이다. readout delta=.5와 guard delta=1을 분리한 의미, proof/bound 마스크, forced batch와 cache accounting을 유지한다. Full-audit receipt는 검증 모드로 두고 compact production receipt의 최소 필드를 명시한다. 같은 상태에서 D50/H50를 직렬 교차 실행하여 native·Python·external CPU, wire bytes, calls와 decision을 각각 기록한다. 정책 변경 실험과 serialization 최적화 실험을 같은 성능 주장에 합치지 않는다.

기존 D50의 실패 기록은 보존한다. H50는 D50를 무조건 되살린 것이 아니라, 유용했던 retained-readout 요소를 pooled guard와 조합한 mutation이다. 향후 retention 값의 추가 탐색도 guard를 고정한 단일 축으로 사전 등록한다.

## 3. 인지 패러다임을 명명보다 조작 가능한 가설로 좁힌다

Prediction error는 초기 예측과 실제 구매된 관측의 차이로 정의하고, posterior precision과 그 변화가 구매/중단 결정에 추가 가치를 주는지를 검증한다. 분산 감소나 정보량 증가 자체를 terminal decision-loss 감소로 동일시하지 않는다.

PC_JOINT의 교차항은 IIT의 Phi가 아니다. 통합 가설을 더 진행하려면 상태 변수의 분할과 개입, joint/intervened predictor의 비교를 정하고, 같은 유료 관측을 사용하는 additive/joint 모델의 증분 예측·의사결정 성능으로 시험한다. 지금의 0 증분 결과는 이 구체적 phenotype과 저정보 workload의 결과로 보존한다. FEP의 reward/information sign과 생성모델 가정을 Quartz의 utility 정의와 맞춘 뒤 한 번에 한 요소씩 도입한다.

R09에서 유도한 minimax-surrogate-regret 대안은 frozen native port와 별도의 정책이다. 새 pair-query 자료에서 비교할 후보로 남기며, 현재의 LCB ellipsoid 결과를 game-tree minimax나 정책 전반의 성능 보장으로 확대하지 않는다.

## 4. 새 데이터가 들어가는 실제 경로

MathHarness의13gene raw mass와 게임별 active-arm proposal을 다음 실험 선택에 사용한다. 현재의 tempered Gibbs update는 탐색 우선순위이며 최고 정책일 Bayesian posterior 확률이 아니다. 기존 실패 후보와 비활성 prior를 삭제하지 않고, 재사용할 구성 요소·mutation·근거 ID를 남긴다. 새 성적은 canonical family별로 한 번만 반영하고, timing과 root replay는 추가 승패 표본으로 세지 않는다.

Go9의 앞선 국면들은 이번에 가장 큰 실행 시간을 차지했다. 다음 계획에서는 결과와 무관하게 처음부터 family 단위 shard를 더 세분화해 가용 CPU를 사용할 수 있게 한다. 실행 중에 국면·시간 제한·예산을 바꾸지 않는다.

## 5. 통합 전에 닫을 항목

이번 source의 GitHub full Rust tests와 real-loop smoke는 성공했지만 Python job은 Ruff formatting 단계에서 실패했다. 현재 archive/source freeze를 몰래 바꾸거나 CI 제외로 우회하지 않는다. 다음 개발 branch에서 immutable research evidence와 유지보수 source의 형식 정책을 명시하고, 연구 재현 hash를 보존한 migration으로 정리한다.

분석 실행은 절대 경로와 저장소 바깥 작업 디렉터리를 사용해 Torch 가상 module 경로를 project source로 오인하지 않게 한다. Full/compact receipt의 paths는 공통 정규화 함수로 읽는다. Origin101의 timing adapter 및 실패·수정 기록을 회귀 fixture로 이전한다.

현재 native1e-10 near-tie guard는 유한 workload에서 검증된 safeguard다. 더 강한 release claim에는 실제 Python score를 포함하는 outward error enclosure가 필요하다. 원래 P2/A1·effective-budget-normalized 비열등성 및 사람 GM signature 가설은 별도의 미완료 연구 목표로 유지한다.
