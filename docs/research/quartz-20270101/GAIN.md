# 자유 중단을 위한 신경 관측기

2027-01-01 KST · [실측](GAIN.json) · [학습 코드](../../../tools/v13/jan_gain.py) · [테스트](../../../tests/test_v13_jan_gain.py) · [고정 쿼터 연구](STREAM.json)

두 평가기에서 후회와 비용의 교환이 나타났다. **승격은 보류한다.** 기존 결과를 본 뒤 설계한 사후 연구다. RTX 3070 Ti에서 네 모델을 학습했다. 검색의 비용과 선택 결과는 이미 기록한 단기·장기 분기의 재생값이다. 실시간 호출이나 새 대국을 측정하지 않았다.

## 동결한 설계

6칸 Gen2-174의 일치한 1,632개 단기·장기 대조를 사용한다. 평가 게임의 계열 전체를 제외한다. 오델로 두 크기는 함께 제외한다. 제외 계열이 오델로, 중력 사목, Hex, 오목일 때 훈련 후보는 각각 864, 1,398, 1,366, 1,268개이고 실제로 행동이 바뀐 사례는 311, 448, 385, 353개다. 입력은 32회 시뮬레이션 시점의 8개 신호에서 만든 28개 관계의 네 칸을 각각 원핫으로 부호화한 것이다. 평가기 이름, 게임 식별자, 다음 행동, 정답은 입력에서 제외한다.

행동 변화 지표를 $F$, 정확한 단기 후회에서 장기 후회를 뺀 값을 $G$라 둔다. $F=0$이면 $G=0$이므로 $E[G|X]=P(F=1|X)E[G|F=1,X]$다. 한 관계의 활성 칸에서 관측 수가 $n$, 변화 수가 $f$이면 $p=(f+1/2)/(n+1)$로 둔다. 변화 사례만으로 조건부 이득 $h(X)$를 제곱 손실로 회귀한다. 훈련 변화 사례의 평균 잔차 $b$를 더해 그 표본의 평균을 맞춘다. 출력은 다음과 같다.

$$
s(X)=\left(\frac{1}{28}\sum_{j=1}^{28}p_j\right)(h(X)+b),\qquad
s_{KT}(X)=\frac{1}{28}\sum_{j=1}^{28}p_j\frac{\sum_{i\in c_j}G_i}{f_j+5/2}.
$$

첫 식은 관측 관계별 확률을 균등 평균한 근사다. 보정으로 전체 표본 평균이나 다른 계열에서의 불편성은 보장되지 않는다. 모든 $p_j$가 양수이므로 **가격 0에서 첫 식의 결정은 전적으로 $h+b$의 부호에 달린다.** 따라서 이 실험에서 관계별 변화 확률의 제어 이득을 주장할 수 없다. CLIPR의 관계 표현은 신경망 입력과 빈도표 양쪽에 썼다. 시간에 따른 재진입은 이 대조에서 고정해 두었다.

모델은 112 → 28 tanh → 1, 매개변수 3,193개다. PyTorch 2.11.0+cu128의 기본 Adam을 시드 4107001, CUDA 배정밀도, 전 배치 28회로 고정했다. 검증 성능으로 훈련 길이나 구조를 바꾸지 않았다. 훈련 후 CPU에서 네 체크포인트를 다시 읽어 평가했다. CUDA와 조건부 출력의 최대 절대 차이는 $1.12\times10^{-16}$ 미만이었고 선택이 모두 일치했다. Torch의 최대 메모리 예약량은 66 MiB였다.

## 8칸 두 평가기에서의 결과

각 평가기에서 744개 도착 중 104개는 조기 종료됐다. 아래 MSE는 연장 가능한 640개에만 적용한다. 후회와 탐색량에는 조기 종료도 포함한다. 탐색량은 $22144+128B$이며 $B$는 연장 수다. 단기와 장기의 GPU 입력 행이 같았으므로 아래 차이는 CPU 탐색량에 있다. 관측기 자체의 추론 비용은 이 식에 포함하지 않았다.

| 규칙 | Gen2-174 연장 / 후회 | Combo171 연장 / 후회 | Gen2-174 / Combo171 시뮬레이션 | Gen2-174 / Combo171 MSE |
|---|---:|---:|---:|---:|
| 전부 중단 | 0 / 52 | 0 / 60 | 22,144 / 22,144 | 해당 없음 |
| 모두 연장 | 640 / 16 | 640 / 15 | 104,064 / 104,064 | 해당 없음 |
| 타 계열 평균 | 640 / 16 | 640 / 15 | 104,064 / 104,064 | 0.133245 / 0.143066 |
| KT 관계표 | 640 / 16 | 640 / 15 | 104,064 / 104,064 | 0.132606 / 0.142382 |
| 조건부 신경망 | 495 / 20 | 519 / 21 | 85,504 / 88,576 | 0.134301 / 0.143155 |
| 잔차 보정 신경망 | 495 / 20 | 519 / 21 | 85,504 / 88,576 | 0.133974 / 0.142856 |

보정은 MSE를 소폭 줄였고 두 평가기 모두에서 640건 중 바뀐 결정은 0건이었다. KT가 MSE에서 앞섰다. 모두 연장 대비 손실은 오델로 6에서 각각 +2, +2였고 오델로 8에서 +2, +4였다. 계열 균등 국면당 후회는 모두 연장 0.01707, 0.01726에서 신경 관측기 0.02097, 0.02312로 늘었다.

**사후 비용 대조.** 환경별로 관측기가 연장한 횟수 $B_k$를 그대로 유지하고 128개 중 균등 무작위로 뽑는 정책의 조건부 기대 후회는 $R_{short}-\sum_k(B_k/128)\sum_i G_{ki}$다. 저장된 벡터로 계산하면 22.9375와 22.7109375다. 관측기가 이보다 2.9375와 1.7109375 낮았다. 이 비교는 관측된 횟수에 조건부이며 순차적으로 미리 알 수 있는 기준선은 아니다. 두 평가기는 같은 국면을 공유한다. 통계적 우위나 계열 밖 일반화 판정에 쓰지 않는다.

**사후 해석.** 고정된 세 정책의 손실을 $R+\lambda B$로 재평가하면 신경 관측기가 양 극단보다 낮은 구간은 Gen2에서 $4/145<\lambda<32/495$, Combo171에서 $6/121<\lambda<39/519$다. 이는 이미 정해진 정책의 비용 교차점이다. 가격을 바꿔 재실행하거나 운용 임계값을 택하지 않았다. 다음 반증은 새 국면에서 같은 연장 횟수를 사전 배정해 오델로 손실과 전체 후회를 검증하는 것이다.

## 재현

기존 연구 원자료가 있는 워크스테이션에서 J는 quartz_v13_dev_run_20261230/jan01의 절대 경로다. J 아래 gain/plan.txt와 입력 세 폴더의 해시를 먼저 검사한다. 출력은 존재하지 않는 별도 경로로 정한다. 이번 원자료는 gain/run에 보관했다.

~~~bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$HOME/.local/bin/ctxc" resource run quartz-jan-gain --cores 2 --ram-mib 3200 --vram-mib 2400 --wait-s 150 -- ./venv/bin/python -B -m tools.v13.jan_gain "$J" "$OUT"
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_jan_gain.py
~~~

학습 전 고정한 원문은 아래 코드 블록의 내용과 마지막 LF까지 포함한다. SHA-256은 23250c5401fab40bf5996de7d6ed7eb3e362e1bd5e8bfe7500694e7bd86930fa다.

~~~text
Exploratory after seeing the prior policies on both panels. Train four folds using only Gen2 six-empty short/long controls with the target family (both Othellos together) excluded. Use all eligible matched examples. Use the 28 four-cell relationship keys from short only. For each fold train one conditional expectation observer on rows with action changes, labels short minus long exact loss, 112 one-hot inputs, one layer of 28 tanh, scalar output, initialized using torch seed 4107001, float64 CUDA. Default Adam with 28 full-batch MSE steps, no search or validation. Add mean residual from that training subset only. Predict with mean KT change probability times conditional prediction. Also report uncentered, constant unconditional training mean and cellwise KT. At zero cost extend iff score > 0. No quota. Compute MSE on eligible arrivals and regret and total simulations on all eight-empty stream arrivals including mandatory early exits for both models. Compare to all-short and all-eligible-long. Report lane, total, family mean. CPU reload parity and retained checkpoints. No actual deployment or speed claim. No new MCTS calls. Report negatives without retuning.
~~~

**비교군을 넓힌 후속 검산**에서 위 세 정책의 교차점에 6개 고정 쿼터 대조를 더했다. [가격 구간과 같은 구매 수 비교](CONDITIONAL.md)에서 Gen2-174의 구간은 더 좁아졌고 Combo171의 구간은 비었다.
