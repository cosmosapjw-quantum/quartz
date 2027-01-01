# QUARTZ v1.3 × CLIPR-Net · 2027-01-01

[계획과 판정](../../superpowers/plans/quartz-v1.3-production-20270101/PLAN_KO.md) · [설계](DESIGN.md) · [수학적 근거](MATH.md) · [비용과 행동](COST.md) · [절대 이득](TRANSFER.md) · [신경 관측기](GAIN.md) · [조건부 배정](CONDITIONAL.md) · [학습 표적 대국](ARENA.md)

**개발 근거에 한정한다. C08과 production 승격은 보류한다.** 12월 30일의 [82노드 계획](../../superpowers/plans/quartz-v1.3-production-clipr-20261230/PLAN_KO.md)을 기준으로 실시간 비용, 재진입의 독립 기여, 미지 계열 전이와 개시 교란을 검증했다. 격리 환경 확보를 기다리지 않고 사용자의 RTX 3070 Ti에서 실행했다. 동시 부하가 실측에 개입할 수 있다. 이 경로에서는 실험 결과로 공식 승인 원장을 갱신하지 않는다.

## 연구 동기와 대조

[최초 저장소](https://github.com/cosmosapjw-quantum/quartz/tree/15f3a1986a00d548d3da56dab8233b336e931aee)의 적응 정지와 게임별 조정 배제, [현재 연구 명제](../../THESIS.md)의 단위 비용당 결정 손실을 보존한다. [CLIPR-Net](https://github.com/cosmosapjw-quantum/CLIPR_Net/tree/b9462d3ac57d0f0f0a5a61caf5db6283c8c800f9/studies/reopen)에서 증거에 따라 관계별 신뢰도를 변경하고 재진입시키는 방법을 가져왔다. 이 구현은 QUARTZ용 변형이다. GPU 평가기와 CPU 관측기는 정보를 제공하고 선택권은 수학식이 가진다. 선택된 연장에서 관측한 행동 변화만 두 쌍 뒤에 반영한다. 정확해는 오프라인 채점과 별도 관측기 훈련에 한정했다. 교사 증류, 게임별 파라미터 탐색, 점수에 따른 체크포인트 선택은 없었다. 고정 아키텍처와 훈련 횟수, 기존 예산, 장치별 비용 추정은 남아 있다.

| 질문 | 관측 | 판정 |
|---|---|---|
| 8 ms 실시간 응답을 보장하는가 | 앞선 GPU 비교에서 QUARTZ 초과 2→2. 새 키가 포함된 비용 보정에서는 0→0이며 시뮬레이션 4.5% 감소 | 비용식은 진단용. 지연과 품질을 공동 검증 |
| 관계 재진입이 우도 갱신보다 나은가 | 6칸 Gen2 48→46, Combo 50→50. 8칸 Gen2 32→32, Combo 35→39 | 일관된 증분 이득 없음 |
| 순위 보정이 무료 연장 여부를 결정해 주는가 | 고정 구매 수에서 상수 편향은 관측되지 않는다. 8칸 Combo의 순위 총후회 30, Gen2 34 | 절대 이득과 별개로 채점 |
| 작은 신경망의 사용 가치는 무엇인가 | 4개 계열 제외 CUDA 훈련. 8칸에서 연장 495·519번으로 항상 연장 대비 각각 후회 +4·+6 | 비용 교환이 있다. 실시간 투입 보류 |
| 정책 손실 마스크가 대국에 도움이 되는가 | 기존 54판에 신규 108판을 추가했다. 전체 70승 22무 68패 2미완주, 신규의 계열 균등 승점률 범위 47.62–50.00% | 이전 대각선 57.14%로 우위 주장 불가 |

9개 대국 환경은 삼목, 중력 사목, 오델로 6·8, 오목 7 및 Omok 15, Hex 5, Go 9, 체스다. 정확해 실험은 오델로 두 크기와 중력 사목, Hex 5, 오목 7의 다섯 환경을 썼다. 새 [6칸](panel.json) 1,909개 및 [8칸](EIGHT.json) 1,280개에서 행동 가치 16,339개를 독립 검산했다. 6칸 무피드백·우도·재진입·순위·방문 차이·교대 배정 19,584건을 [별도 구현](INDEPENDENT.json)으로 재현했다. 8칸은 [후속 설계](STREAM_PROTOCOL.md)에 따라 준비 검색 없이 실행했다. 두 경우 연장에 따른 실제 추가 GPU 평가가 없어 **공통 GPU 평가 뒤의 CPU 트리 연장**을 검증한 것이다. GPU가 다시 필요한 경계의 효과는 열려 있다.

## 이론과 구현의 추적

아래는 이 연구에서 다룬 문제의 대응표다. 정식 출하 노드의 승인 기록은 별도로 유지한다.

| 단계 | 이론 질문과 결과 | 구현 및 반증 |
|---|---|---|
| 01 | 원 명제와 자원 단위를 고정 | 설계와 이전 DAG, 동결 코드·원장 해시 비교 |
| 02 | 검색 기한과 서버 예약의 합성 | jan_latency, jan_tree 패치와 두 시계 대조 |
| 03 | 회수 비용이 지연에 미치는 항 | jan_drop, jan_profile 및 고정 비음수 비용식 |
| 04 | 실제 방문 지지와 방어 증명을 분리 | jan_defense의 금수·자기 즉승·필수 평가 재검사 |
| 05 | 변화 확률과 조건부 이득의 곱 | 정확해 두 패널과 삼목 84개 보정 표본 분리 |
| 06 | KL 주변합, 최악 후회와 상수 편향의 한계 | jan_transfer에서 좌우 반전과 외삽 악화 보존 |
| 07 | 우도와 재진입의 분리 | jan_replica와 jan_independent로 선택과 비용 검산 |
| 08 | 순서통계량과 유한 지평 Bellman식 | jan_rank, jan_stream과 불완전 베타 독립 계산 |
| 09 | 자유 중단과 표본 내 오차 분해 | jan_gain과 jan_conditional로 계열 차단, 정확한 부분집합 계수 계산 |
| 10 | 미완주 승점의 식별 구간과 승격 조건 | jan_arena에서 선후·개시 전수 교차, jan_plan에서 부정 사례와 복구 검사 |

## 재검산

저장소 루트와 기존 Python 연구 환경에서 실행한다. 마지막 명령은 의도적으로 실패해야 한다.

~~~bash
./venv/bin/python -B -m tools.v13.jan_plan --changed Z08
./venv/bin/python -B -m tools.v13.jan_conditional | cmp - docs/research/quartz-20270101/CONDITIONAL.json
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_jan*.py
./venv/bin/python -B -m tools.v13.jan_plan --require C08
~~~

실험 바이너리는 기존 계약의 소스 해시를 보존하도록 패치로 분리했다. 00237de0를 포함한 Git 이력, Rust 도구와 의존성 캐시가 있는 환경에서 다음처럼 재현한다. 출력 경로는 저장소 밖의 새 디렉터리여야 한다.

~~~bash
bash tools/v13/jan_build.sh tree "$BUILD_ROOT/tree" build
bash tools/v13/jan_build.sh drop "$BUILD_ROOT/drop" build
bash tools/v13/jan_build.sh charge "$BUILD_ROOT/charge" build
~~~

저장소에는 검증 가능한 요약, 전체 선택 마스크가 포함된 8칸 결과, 실행기, 테스트와 패치를 올렸다. 원자료, 동결 가중치, 이번 관측기 체크포인트 및 실행 파일은 사용자 장비에 둔다. 원자료 경로는 quartz_v13_dev_run_20261230/jan01이고 백업은 별도 볼륨의 quartz_v13_dev_20261230/jan01이다. 각 단계에 source.bundle, run.tar.gz, identity, SHA256SUMS가 있다. 증분 번들은 선행 이력이 필요하다. 대국 및 추론 재실행에는 로컬 자산도 필요하다. 원격 CI에서 기존 audit139.py 파싱과 대량 포맷 문제가 남아 있으며 일부 CPU 비용 회귀도 실행에 따라 달랐다. 검증 범위를 넘어서는 배포 판정은 보류한다.
