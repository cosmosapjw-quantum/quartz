# Origin102 구현 사용 및 재현

## 실행 경계

이 버전은 기존 신경망과 외부 평가기를 그대로 사용하는 opt-in 메타컨트롤러다. 신경망에는 새로운 수를 평가하도록 요청하고, 실제 MCTS backup을 받아 사후 판단을 갱신한다. 정보행동은 같은 요청의 resident tree와 ExactCache 안에서 실행된다. 기본 모델 가중치와 기존 요청 프로토콜의 식별자는 보존된다.

생산용 정보정책은 k=0에서 서로 다른 두 안전한 미해결 수를 한 번씩 방문한다. k=4는 트리/캐시 재방문 진단용이며, 첫 반환 공동모형을 두 번째 관측까지 반복 적용하는 통계정책은 구현하지 않았다.

## Python NN API

고정 환경은 /home/cosmosapjw/quantum/research/quartz_kinetic33_env_20261126/bin/python 이다. 아래 코드는 이 문서가 있는 디렉터리를 Python import path에 두고 실행한다. 기존 PLAN101의 사전 검증 국면을 읽으므로 새 경기 표본을 생성하지 않는다.

~~~python
from paths102 import D, P101, read
import live95
from native102 import Native102
from pair102 import Model, Controller

seed = 41
history = read(P101 / "PLAN101.json")["nn"][0]["opening"]
model = Model(read(D / "PAIR_MODEL102.json"))
controller = Controller(model, seed, "KG_FULL")

with Native102(live95.load_eval(seed)) as server:
    receipt = server.information(history, seed, controller, max_visits=2)

print(receipt["move"], receipt["actual_nn"], receipt["visits"])
print(controller.events)
~~~

동일 모델의 다섯 정책은 CAL_PRIOR, FIXED_ADD, FIXED_FULL, KG_ADD, KG_FULL이다. CAL_PRIOR는 공통 사전평균으로 선택한다. FIXED 정책은 관측을 구매하며, KG 정책은 예측 결정이득이 0.02를 엄격히 넘을 때 구매한다. ADD와 FULL은 동일 평균을 공유하고 공분산의 두 action 블록 사이 성분만 다르다. 기존 PAID_PRIOR는 별도 역사적 비교군이며 다섯 모델 정책의 CAL_PRIOR와 동일한 알고리즘이 아니다.

receipt의 snapshots102, batches102, controllertrace102, cache_receipt를 연결하면 요청 → 실제 분기 방문 → 부호가 맞는 루트 반환값 → 추천 → 물리 호출 수를 재생할 수 있다. 반환값은 새 누적합과 이전 누적합의 차분으로 복원하지 않고 visit_path의 직접 반환값을 기록한다.

## 외부 엔진의 완료 방식

기존 resident100 옵션 내부의 completion102 문자열을 "full" 또는 "early"로 지정한다. 두 정책의 방문 순서는 b,r,b,r이며, early만 처음 두 방문 후 나머지 두 관측에 대한 추천 불변성을 검사한다. 원래 요청에서 이 필드를 생략하면 이전 b,b,r,r 순서를 유지한다.

조건은 delta=1, guard=true, mask=15이다. 진단에서는 delta=0,.5,1도 검증했다. 모델 오차를 가정하지 않고 bounded backed return과 실제 f64 누적합/평균 연산의 단조성으로 남은 점수 구간을 계산한다. 동점은 incumbent b를 선택하므로 b의 인증은 L_b >= U_r, rival r의 인증은 L_r > U_b다.

실제 JSON envelope와 게임별 평가기 연결은 rapfi102.move 및 multi102의 요청 생성 함수를 따른다. resident100 영수증의 completion102, order, step_calls, mid_stats, mid_intervals, certified_action, early를 보존해야 한다. 물리 호출 절약은 종단/캐시 상태에 따라 생략한 방문 수보다 작을 수 있다.

## 연구 산출물의 구분

- THEORY102.md와 REVIEW_THEORY102.md: 정의, 유도, 가정, 반례와 독립 검산.
- PAIR_MODEL102.json과 PAIR_FIT102.json: 115개 역사적 패밀리의 공동모형과 패밀리 분리 진단.
- NN_FREEZE102.json, RAPFIFREEZE102.json, MULTIFREEZE102.json: 경기 전에 고정한 코드·계수·평가기·분석.
- NN_LOCK102.json, RAPFILOCK102.json, MULTILOCK102.json: 완료된 원시 대국의 exact byte identity.
- NN_ANALYSIS102.json, RAPFIAUDIT102.json, MULTIAUDIT102.json: 독립 단위와 검열을 보존한 결과.
- WEIGHT_UPDATE102.json: 새로운 경기 자료를 한 번만 반영한 탐색 가중치.
- TIMING102.json와 EXTERNAL_TIMING102.json: 별도 직렬 실행 비용. 경기력의 독립 표본으로 세지 않는다.

이미 완료된 run에서 arena를 다시 실행하면 완료된 shard의 해시를 대조해 재사용한다. 부분 파일이 있으면 자동 재시작을 거부한다. 새로운 학습·게임 표본을 만들려면 기존 계수/가격/분석을 덮어쓰지 않고 다음 사이클의 계획과 evidence ID를 만든다.

## 연구 해석

Gaussian 모델 아래의 기대 결정이득 정리는 실제 게임에서의 승률 보장이 아니다. 첫 반환과 미래 효용의 관계, 연속 정책의 일치, 새 국면에서의 보정 상태가 별도 조건이다. FEP는 명시한 Gaussian posterior의 precision-weighted prediction error 계산으로 구현했다. ADD/FULL은 공분산 분할 실험이며 IIT의 Phi 계산 또는 의식에 관한 검증으로 해석하지 않는다.
