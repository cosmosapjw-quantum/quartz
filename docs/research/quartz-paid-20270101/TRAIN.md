# P1-4 · 같은 훈련 자료에서 정책 표적 세 가지의 효과

2027-01-01 KST · [실측 및 출처](TRAIN.json) · [훈련](../../../tools/v13/paid_train.py) · [재계산](../../../tools/v13/paid_train_audit.py) · [검사](../../../tests/test_v13_paid_train.py) · [이전 대국](../quartz-20270101/ARENA.md)

**결론은 운영 표적 유지다.** 방어 수를 교정해 학습한 ReaderV13은 세 초기화 모두에서 첫 번째 선택의 정확해 대비 후회가 작아졌다. 개선량의 약 96%가 Hex에 집중됐고 가치 예측 오차는 커졌다. 새 실험은 훈련 및 판독 효과를 측정한다. MCTS에 재투입했을 때의 기력, CLIPR 재진입 정책의 인과효과와 독립 게임 간 전이는 미확정이다.

## 설계와 개입

기존 9환경 QUARTZ 자기대국에서 동일한 3,025개 행을 사용했다. [앞선 검증](../quartz-deeper-20261230/P1D.md)의 방문분포가 담지 못한 인증된 Omok 유일 방어 9개 행에만 개입했다. 원 방문은 원표적을 유지한다. 마스크는 이 행들의 정책 손실을 제외하고 교정은 해당 방어 수에 확률 1을 준다. 가치 손실과 배치 분모를 유지했다. 학습 자료를 새로 생성하지 않았다.

$$
\ell_B=\frac{1}{|B|}\sum_{i\in B}
[-m_i\langle\pi_i,\log p_i\rangle+e_i(v_i-z_i)^2] .
$$

여기서 $m_i$는 정책 손실 사용 여부, $e_i$는 종국 여부다. 원표적과 교정의 $m_i$는 1이다. 정책 손실을 제거할 때만 $m_i=0$이다. 게임별 설정이나 점수 기반 반복 선택 없이 기존 matched_mean, SE 및 Transformer를 적용했다. 교사 증류를 사용하지 않았다. 이전 교차 대국 결과를 이미 본 뒤 설계한 개발 연구다.

- 실제 CUDA 훈련은 3개 신규 초기화 4109201∼4109203과 표적 3개를 교차했다. 각 조건은 AdamW 0.001, 배치 64, 기울기 노름 상한 1, 5 epoch로 255번씩 총 2,295번 갱신했다. 표적 순서는 초기화에 따라 순환했다.
- 같은 시드의 세 조건에서 초기 텐서 해시와 실제 갱신한 배치의 순서 해시가 일치했다. 각 epoch에서 모든 행이 한 번씩 등장했는지 검사했다. 체크포인트 9개를 다시 읽고 환경별 일반 평가 CE와 MSE를 비교했다. 동일 훈련량은 같은 행과 같은 갱신 횟수를 뜻한다. 경과 시간이나 에너지까지 통제하지 않았다.
- 이전 [8칸 개발 패널](../quartz-20270101/EIGHT.json)의 5환경 1,280개 국면을 동결 규칙 엔진으로 다시 읽었다. 훈련 데이터와 대칭 궤도가 겹치는 국면과 패널 내 중복 궤도는 각각 0개였다. 행동 가치가 두 가지 이상인 국면은 357개다. 검증용 입력에 정책·가치 표적을 포함하지 않았다. 이 패널은 이전 controller 연구에 쓰였고 게임 종류도 훈련과 겹친다.

## 결과

현재 차례의 정확해를 $Q^*(a)\in\{-1,0,1\}$, 합법 수의 최대값을 $V^*$라 두었다. 주 지표는 $V^*-Q^*(\arg\max_a p_a)$다. 동률이면 엔진의 합법 수 순서에서 처음 나오는 수를 택했다. 보조 지표는 $\sum_a p_a(V^*-Q^*(a))$와 $(v-V^*)^2$다. 환경 안의 평균을 먼저 구하고 오델로 두 규격의 평균을 하나의 계열로 묶었다. 네 계열을 동등하게 가중한 후 초기화 3개를 평균했다. 모든 오차는 낮을수록 좋다.

| 표적 | 시드 1 후회 | 시드 2 후회 | 시드 3 후회 | 평균 후회 | 분포 기대 후회 | 정확해 가치 MSE |
|---|---:|---:|---:|---:|---:|---:|
| 원 방문 | 0.291016 | 0.314453 | 0.300293 | 0.301921 | 0.299732 | 1.114872 |
| 마스크 | 0.309570 | 0.280762 | 0.311523 | 0.300618 | 0.300259 | 1.226093 |
| 방어 교정 | 0.287598 | 0.277344 | 0.293945 | 0.286296 | 0.299170 | 1.306864 |

| 표적 | 오델로 | 중력 사목 | 오목 7 | Hex |
|---|---:|---:|---:|---:|
| 원 방문 | 0.337891 | 0.210938 | 0.015625 | 0.643229 |
| 마스크 | 0.309245 | 0.233073 | 0.016927 | 0.643229 |
| 방어 교정 | 0.314453 | 0.231771 | 0.015625 | 0.583333 |

원 방문 대비 교정의 4계열 평균 후회 감소량은 0.015625다. Hex의 기여는 $(0.643229-0.583333)/4\simeq0.014974$다. 사후에 Hex를 뺀 3계열 평균은 원 방문 0.188151, 교정 0.187283으로 감소 폭이 0.000868이다. 이 조건에서는 한 시드가 개선되고 하나는 동률이며 하나는 악화했다. 균등 무작위 합법 수 선택의 사후 기대 후회 0.298922보다 교정의 첫 선택은 좋았지만 확률분포 전체의 기대 후회는 조금 높았다.

| 표적 | 일반 7계열 CE | 일반 7계열 가치 MSE | 인증 방어 CE | 방어 1위 |
|---|---:|---:|---:|---:|
| 원 방문 | 3.040738 | 0.995080 | 6.792942 | 0/18 |
| 마스크 | 3.006616 | 0.987932 | 6.003657 | 0/18 |
| 방어 교정 | 3.074283 | 0.966516 | 6.354799 | 0/18 |

일반 평가는 기존 별도 3,542개 행이고 그 가치는 자기대국 결과를 대상으로 한다. 인증 방어 6개를 각 시드로 평가했으므로 표의 18개는 독립 국면 수가 아니다. 중력 사목의 악화, 정확해 가치 오차의 증가, 방어 1위 실패를 다음 대조에 보존한다. 새 개시의 짝지은 대국과 Hex 제외 정확해를 함께 재검사하기 전 일반적인 우위는 주장하지 않는다.

## 실행과 감사

RTX 3070 Ti, Torch 2.11.0+cu128에서 성공 실행 총 53.98초, 훈련 구간 합계 32.47초였다. 훈련 중 최대 Torch 예약은 1,218 MiB, 프로세스 최대 RSS는 2,606,708 KiB였다. 첫 시도는 학습 시작 전에 인코더에 이미 있던 lane 인자를 중복 전달해 실패했다. 해당 입력 처리만 수정하고 같은 사전 고정 설계로 재개했다. 첫 로그를 보존했고 해당 구조의 회귀 검사를 추가했다.

사용자 장비의 quartz_v13_dev_run_20261230/paid01/train에 protocol.txt와 run 디렉터리가 있다. 재학습에는 동결 RC, 원 학습 장부, 인증 자료와 8칸 raw 패널도 필요하다. 아래 NEW는 protocol.txt와 같은 상위 경로 안의 존재하지 않는 새 디렉터리를 가리킨다. 감사기는 체크포인트 해시, 순서, 수별 정확해와 저장된 예측을 검증하고 지표를 재계산한다. 재훈련의 바이트 일치를 가정하지 않는다.

~~~bash
"$HOME/.local/bin/ctxc" resource run quartz-paid-fit --cores 2 --ram-mib 4500 --vram-mib 3000 --wait-s 240 -- ./venv/bin/python -B -m tools.v13.paid_train "$NEW"
./venv/bin/python -B -m tools.v13.paid_train_audit "$NEW"
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_paid_train.py
~~~

사전 고정 설계 원문은 아래 텍스트와 마지막 LF를 포함한다.

~~~text
Exploratory recurrence after January 1 crossed-play results. Fresh ReaderV13 triplets (4109201, 4109202, 4109203), matched_mean SE and transformer. Use checked fusion_reader.panel() with the same 3016 + 9 training records, three treatments (visit/mask/proof) on nine certified Omok faults only. Fixed 255 steps per fit, original AdamW 0.001 clip 1 batch 64 five epochs. Rotate treatment order. Log initial model and actual optimizer batch index order; no early stopping or model selection. Held-out native policy CE/value MSE on 3542 rows and six Omok certified faults. New primary endpoint relative to prior training work: mean exact optimal minus selected action value across four equally weighted families on the eight-empty 1280-state development panel. Exclude train orbits and repeated evaluation orbits by first occurrence per lane. Also report equal-family mean soft policy regret, value MSE vs optimal outcome, state counts, tuning-free argmax top action and pooled contrasts. Exact WDL labels are scoring only. This panel was used in unrelated controller analysis so this is post-hoc. No claim of MCTS strength, independent games or release.
~~~
