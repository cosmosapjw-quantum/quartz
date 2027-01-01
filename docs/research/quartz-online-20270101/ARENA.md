# P1-D · 훈련 표적과 MCTS 대국의 교차 검증

2027-01-01 KST · [이전 훈련](../quartz-paid-20270101/TRAIN.md) · [판정 자료](ARENA.json) · [대국](../../../tools/v13/online_arena.py) · [전 수순 검산](../../../tools/v13/online_arena_audit.py) · [별도 판독](../../../tools/v13/online_arena_reader.py) · [회귀 검사](../../../tests/test_v13_online_arena.py)

**원 방문분포를 유지한다.** 인증 방어 9개 행을 교정한 모델은 새 정확해 표본에서 첫 번째 추천 행동의 후회가 줄었지만 대국에서 원 방문 대비 62승 10무 90패였다. 마스크도 64승 16무 82패였다. 가치 오차 증가와 대국 열세가 함께 관측됐다. 가치 오차가 열세의 원인인지는 이 실험에서 식별할 수 없다.

## 주 실험

ReaderV13의 기존 9개 체크포인트를 재훈련 없이 사용했다. 각 초기화 4109201∼4109203에서 3,025개 동일 행, 첫 텐서 및 실제 배치 순서가 같았다. 대조군은 원 방문분포, 두 처치는 인증된 Omok 9행의 정책 손실 마스크와 방어 수 교정이다. 고정된 탐색기 양쪽 모두 QUARTZ와 계열 제외 Plastic CTM 관측기를 사용했다. 파일의 model_source가 fixed인 쪽도 실제 controller_mode는 quartz_prod이며 이 표지는 원 방문 모델을 구분하는 데만 쓴다. 양쪽의 실제 신경망 파일 해시와 관측기 해시, 제어 모드, 합법 수, 정책 확률 질량과 종국을 전 수순 검산했다. U와 CLIPR의 연장 정책은 대국에 개입시키지 않았다.

9환경에서 새로운 개시 세 개씩을 고정했다. 원 학습·검증 상태, 인증 평가 행, 원 학습용 개시 및 직전 교차 대국 개시와 겹치는 대칭 궤도를 배제했다. 체스는 항등변환만 검사한다. 새 개시 27개 각각에서 세 학습 초기화, 두 대조와 두 좌석을 교차했다. 탐색 시드는 6100000에 환경 순번의 10000배, 개시 순번의 1000배와 ply를 더한다. 같은 환경과 개시의 양쪽 좌석, 모든 처리와 초기화에 같은 난수 일정을 썼다. 서로 다른 착수 뒤에는 난수 소비가 달라질 수 있다. 두 대조에서 공유하는 개시 및 가중치 때문에 324판을 독립 시행으로 간주하지 않는다.

| 원 방문 모델의 상대 | 승 | 무 | 패 | 미완주 | 판당 승점률 | 7계열 균등 | Hex 제외 6계열 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 마스크 | 64 | 16 | 82 | 0 | 44.44% | 44.05% | 43.06% |
| 방어 교정 | 62 | 10 | 90 | 0 | 41.36% | 43.25% | 42.13% |

승점은 승리 1, 무승부 1/2, 패배 0이다. 미완주 C가 있으면 하한에 0, 상한에 1을 반영한다. 각 환경에서 먼저 집계한 뒤 오델로 두 규격과 오목 두 규격을 각각 한 계열 안에서 평균했다. 이 합산의 범위는 통계적 신뢰구간을 뜻하지 않는다. 좌석 쌍 승점의 합이 1보다 큰 쌍·같은 쌍·작은 쌍은 마스크에서 13·44·24, 교정에서 12·43·26이었다.

| 대조 | 초기화 1 | 초기화 2 | 초기화 3 | 오델로 | 오목 | Hex |
|---|---:|---:|---:|---:|---:|---:|
| 마스크 | 45.83% | 47.62% | 38.69% | 52.78% | 38.89% | 50.00% |
| 방어 교정 | 36.90% | 50.60% | 42.26% | 31.94% | 37.50% | 50.00% |

세 초기화 열은 각 초기화 안에서 7계열을 균등하게 집계했다. 각 개시 순번에서 따로 집계해도 두 처치의 7계열 평균은 모두 50% 미만이었다. 이는 개시 세 개씩의 개발 대조에서 얻은 관측이다.

## 작업량과 검산

| 대조와 모델 | 착수 | 시뮬레이션 | CUDA 호출 | 실제 입력 행 |
|---|---:|---:|---:|---:|
| 마스크 | 3,935 | 572,830 | 6,820 | 51,185 |
| 상대 원 방문 | 3,940 | 574,020 | 6,927 | 54,496 |
| 교정 | 3,848 | 555,128 | 6,642 | 49,714 |
| 상대 원 방문 | 3,851 | 562,545 | 6,877 | 54,102 |

가상 시계에서 수당 8 ms, 최대 10블록을 공통 적용했다. 견본이 실제로 소비한 연산량은 다르다. 실시간 8 ms 적합성과 동일 비용의 강도는 미확정이다. 게임 중 실제 CUDA 워커가 받은 배치를 집계했으며 탐색기의 gpu_blocks와 별도로 보존했다. 15,574수에서 훈련 상태와의 대칭 중복은 0개였다. 총 2,264,523 시뮬레이션, 27,266회 호출과 209,497개 입력 행이 기록됐다. 개시부터 종국까지 규칙 엔진으로 재생했으며 CUDA graph와 직접 추론을 구성 시 표본 대조한 최대 절대차는 2.69×10⁻⁷ 미만이었다. RTX 3070 Ti의 Torch 최대 예약량 1,342 MiB, 실행 명령 경과 145.66초다. 장치 전체의 점유율이나 에너지는 측정하지 않았다.

## 보조 실험

주 대국과 분리해 [새 8칸 패널](../quartz-paid-20270101/FRESH.json)의 오델로 6·8, 중력 사목, Hex 5, 오목 7에서 같은 9개 가중치의 판독을 평가했다. 기존 연구에 사용한 개발 패널이다. 학습 및 중복 대칭 궤도는 0개였고 1,280개를 전부 유지했다. 최고 확률 동률은 엔진 합법 수 순서로 처리했다. 가치 목표는 현재 차례의 최대 행동 가치다. 4계열 균등 평균을 초기화 3개에 대해 평균했다.

| 표적 | 첫 행동 후회 | Hex 제외 후회 | 분포 기대 후회 | 가치 MSE | Hex 제외 MSE |
|---|---:|---:|---:|---:|---:|
| 원 방문 | 0.302734 | 0.204861 | 0.302418 | 1.112224 | 1.135687 |
| 마스크 | 0.297689 | 0.200738 | 0.302644 | 1.236162 | 1.232941 |
| 방어 교정 | 0.283040 | 0.201172 | 0.301956 | 1.306786 | 1.343390 |

세 초기화 모두에서 교정의 전체 첫 행동 후회가 작았다. 감소량의 약 85.95%가 Hex의 기여였다. Hex를 빼면 교정은 두 초기화에서 개선되고 한 초기화에서 악화했다. 이 비교와 실제 대국은 표본, 평가 함수 및 게임 중 상태 분포가 다르다. 대국의 개선을 판독 지표만으로 판단하면 이번 순위 역전을 놓친다. 이후 검증은 같은 백본에서 실제 행동과 가치의 기여를 나누고 동일 비용을 확인해야 한다.

## 재생과 제한

기존 자료는 quartz_v13_dev_run_20261230의 paid01/train/run, paid01/fresh/new, online01/arena에 있다. 이전 훈련 기록과 동결 실행 파일이 필요하다. 실행 명령은 도중에 끊긴 대국의 미완성 임시 로그를 결과로 채택하지 않는다. 별도 판독 run은 새 경로에서만 수행한다. 원자료가 있으면 아래 검산만 수행한다.

~~~bash
./venv/bin/python -B -m tools.v13.online_arena_audit
./venv/bin/python -B -m tools.v13.online_arena_reader audit
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_online_arena.py
~~~

주 대국과 보조 판독의 원 프로토콜은 각각 protocol.txt와 supplement.txt에 보존했다. 아래 두 파일은 각 한 줄 및 끝 LF를 포함한다.

~~~text
P1-D development. Fresh opening source L02_dev_online_20270101, first 3 distinct eval openings per lane excluding primary training/test states, source opening orbits, heldout defense targets and previous deep arena openings. If exhausted use corresponding train bank as reserve before any gameplay. Frozen ReaderV13 4109201..3 all crossed with 9 lanes and 3 openings, both seats, mask vs visit and proof vs visit. Search seed base 6100000 + 10000 * lane index + 1000 * opening index, same per-ply schedule for both treatments, training seeds and seats. Existing QUARTZ+A, Plastic CTM, virtual 8ms cap 10 blocks. Retain cuts as C with score range [0,1]. Primary equal family win-equivalent score range. Remove Hex by renormalizing other families, report per seed, opening rank, seat and incomplete bounds. No rollout depth tuning or treatment selection. Exploratory only.
~~~

~~~text
After the primary arena evaluate all nine ReaderV13s unchanged against the 1280-state paid01/fresh exact panel. Exclude train and repeated orbits by prior rule. First highest policy, expected policy regret and squared value error, equally weighted families before averaging seeds. Report all and without Hex on identical allowed cases. No depth, model selection or new training. This is an unblinded development endpoint, separate from gameplay.
~~~
