# Origin154로 이어갈 범위

## 선택한 질문

153의 demand memory와 재투자가 교사 생성·client/native work까지 포함한 계산비용에 비해 실제 의사결정과 학습을 개선하는가? 새 held-out panel에서 확인한다. 153의 frozen data/driver는 수정하지 않고 다음 cycle에서 독립된 계획과 output namespace를 사용한다.

## 세 가지 실행 우선순위

1. **전체 CPU–의사결정 효용 비교.** P/R의 동일 forward cap은 같아도 평균CPU는 같지 않았다. Calibration에서 비용 예산 또는 미리 선언한 cap curve를 정하고 test에서 그대로 사용한다. Warmup, source acquisition, lookup/capture/retention, reference generation, training cost를 각각 보존한다. Primary endpoint는 actual terminal utility 또는 적절한 정확/강한 reference에 대한 decision regret로 둔다. Budget overrun과 censor를 숨기지 않는다.

2. **Gomoku의 교사 손실–대국 불일치.** 더 작은 cross-entropy가 기력으로 연결되지 않은 관측을 우선 반례로 사용한다. 합법적 action map, tactical action gap, teacher concentration, value error를 분리해 correction target을 만든다. Connect Four의 반대 사례와 나머지 게임군도 같은 split 계약으로 유지한다. Pons/OpenSpiel의 정확한 reference와 Rapfi 등 근사적 강한 reference를 구분한다. 새로운 opening/trajectory components를 사용하고 데이터·모델 selection leakage를 막는다.

3. **가격을 포함한 header admission과 작은 recall controller.** 152의 좋은 ownership/history/byte-cap 요소와153의 demand journal을 유지한다. C03의 joint signed gain gate, R01의 ghost/rent admission, C07의 hysteresis, C10의 epoch hazard를 순서대로 검토한다. 실제 hit/miss와 totalCPU label로 작은 공통 controller를 학습하며, 공유 parameter space가 정해지면 C09의 비용·분산 기반 stratified prototype을 적용한다. 추정비용을 포함하고, 적응하지 않는 단순 gate를 기준선으로 남긴다.

## 뇌 모형 아이디어의 투입 조건

CTM의 directed-lag feature나 plastic fast state는 위의 저비용 controller와 비교할 구체적 가설로 넣는다. Exact history/model payload를 바꾸지 않고 routing만 조절한다. Zero/frozen/shuffled controls와 같은 resource estimator를 사용한다. CMM 전체 Transformer, SNN 또는 큰 외부 모델을 넣으려면 별도 학습비용·inference budget·batch reservation 계약을 먼저 정한다. 이름을 바꾸는 것만으로 새 메커니즘을 주장하지 않는다.

## 다음 cycle의 단계와 종료 조건

이론R01–R10에서 목표·단위·state identity·failure boundary를 먼저 고정하고, 조건부 gain/cost 명제와 반례를 실제 계산으로 연결한다. 코드C01–C10에서는 executable contract, native implementation, 실제 학습·대국, full-cost 반복, 독립 대조, standalone restore까지 같은 순서를 따른다. 단계별 새 후보를 포함하되 미구현 reserve와 실행된 mutation을 분리하고 매 단계 backup/publish 후 검증된 중복 bundle만 정리한다.

기본 설정 승격은 새 패널에서의 비용–효용 비교와 게임군별 허용 손실 기준을 미리 정한 뒤 판단한다. 기존153의 유한 completion bounds를 confidence interval로 바꾸거나 반복 timing을 새로운 대국 표본으로 셈하지 않는다. 학습 proxy와 actual utility가 계속 갈리면 proxy에 성능 credit을 주지 않고 decision-aware target 연구로 수렴한다. MoHex의 종료 실패는 별도 engine/runtime 문제로 먼저 고친 뒤 해당 경로의 승점을 사용한다.

이번153에서 추가 cycle을 임의로 시작하지 않는다. 다음154가 해결해야 할 우선 질문과 보존할 code/data boundary를 여기서 확정한다.
