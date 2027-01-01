# QUARTZ v1.3 × CLIPR-Net · 추가 계산의 가치

2027-01-01 KST · [설계](DESIGN.md) · [직전 근거](../quartz-20270101/README.md) · [100노드 계획](../../superpowers/plans/quartz-v1.3-production-paid-20270101/PLAN_KO.md) · [수식과 반례](MATH.md)

**다음 실시간 기준 후보는 단기 루트의 U = 1−Q²다.** 현재 운영 설정은 유지한다. 160회 탐색의 첫 캐시 미스에 GPU 한 행을 추가하는 방법은 두 평가기의 개발 표본에서 양의 이득이 전혀 없었다. 이미 평가한 루트의 탐색을 48회에서 160회로 연장하는 방법에는 양의 이득과 음의 이득이 함께 있었다. 별도 표본에서 같은 연장 수의 균등 배정보다 U의 후회가 낮았다. CLIPR 결합의 독립 효과와 동일 시간 우위는 미확정이다.

[최초 동기](https://github.com/cosmosapjw-quantum/quartz/tree/15f3a1986a00d548d3da56dab8233b336e931aee)와 [현재 명제](../../THESIS.md)의 게임별 조정 없는 적응 정지를 기준으로 삼았다. [CLIPR의 관계 재진입](https://github.com/cosmosapjw-quantum/CLIPR_Net/tree/b9462d3ac57d0f0f0a5a61caf5db6283c8c800f9/studies/reopen)을 계산 가치 추정에 적용했다. 모델은 관측값을 제공하고 수학적 규칙이 결정한다. 정책 증류, 게임별 탐색, 결과에 따른 체크포인트 선택을 하지 않았다. 훈련 일정, 블록 길이, 쿼터와 이전 삼목 보정표는 고정 설계로 남아 있다. 전면적인 무모수성을 주장하지 않는다.

## 검증한 명제와 코드

| 단계 | 이론 및 반증 | 구현·판정 |
|---|---|---|
| 01 | 필수 작업의 기한과 선택 호출 허가를 분리 | [기한](DEADLINE.md). 8 ms 검사에서 명시된 생략을 허용하고 충분한 시간의 두 번째 전송 검사를 추가했다. 과거 실패의 직접 원인은 미확정이다 |
| 02 | 해제를 미루지 않고 전이표의 초기 할당을 줄인다 | [CPU](MEMORY.md) 2,208건, [CUDA](MEMGPU.md) 2,304건. 혼합 순서의 이득이 게임별 서버에서 재현되지 않았다 |
| 03 | 기존 평가를 공유하는 두 장기 분기의 효과를 분리 | [계측](PROBE.json), [신규 패널](PANEL.json), [6칸](SIX.json), [8칸](EIGHT.json). 평가기별 480개 구매 기회에서 행동 변경 38·60회, 개선 0·0회, 악화 0·2회 |
| 04 | 행동 변화와 조건부 이득을 분리하고 관측 가능한 사건만 공개 | [계열 제외 모형](MODEL.json), [오차](NUMERIC.json). KT보다 MSE 증가 |
| 05 | 고정 수량에서 7개 정책의 개입 효과와 비용을 직접 비교 | [기준](ALLOCATION.md), [실행](LIVE.json), [독립 재구성](INDEPENDENT.json). 결정 6,720건, 추가 호출 3,360건. Gen2 전부 14, Combo171 14∼16, 무구매 14·13 |
| 06 | 선택의 경로를 유지한 채 거절 항목의 절반을 추가 | [실제 보충](EXTRA.json). 기본 480회와 추가 240회 구매. 추가 관측을 주 정책에서 차단했다 |
| 07 | 지평과 단건·자식 동봉을 분리 | [후속 설계](SECONDARY.md), [단기](BURST.json), [동일 국면](MATCHED.json). 평가기별 추가 CPU 29,792회로 총후회 26→10, 32→11 |
| 08 | 분산 상계와 행동 변화율의 곱을 고정 예산으로 비교 | [사후 발견](CPU.md), [사전 기준](PREDICT.md), [독립 국면](FRESH.json), [재검사](PRODUCT.md). U의 방향은 재현했지만 결합 개선은 순서 의존적이다 |
| 09 | 연장 시 트리 연속성과 비용을 기록 | [단일 트리 실행](CONTINUE.md). 5,120개 응답을 대조했다. 적격 수 사전 집계와 가상 시계를 사용했다 |
| 10 | 학습 표적의 국소 변이가 판독과 가치에 미치는 영향 | [훈련](TRAIN.md). ReaderV13 9개를 2,295회 갱신했다. 방어 교정의 이득 약 96%가 Hex에 집중됐고 방어 1위는 0/18이었다 |

### 가격과 해석

운영 GPU의 필수 배치는 모든 조건에 공통이다. 160회에서 단일 행 워커 시간 중앙값은 Gen2 0.446 ms, Combo171 0.465 ms였다. 요청 왕복의 쌍별 차이 중앙값은 0.523 ms와 0.539 ms였다. 같은 국면에서 두 분기를 따로 실행했고 시스템 부하를 격리하지 않았다. 임의의 고정 8 ms 요청에 이 시간을 더해 초과율을 예측할 수 없다.

### 검증과 복구

기존 연구 환경의 루트에서 아래 명령으로 읽기 검증을 한다. 개별 원자료 재생에는 별도 실험 장부와 모델 파일이 필요하다. 로컬 원자료의 기준은 quartz_v13_dev_run_20261230/paid01, 별도 디스크의 증분 번들은 quartz_v13_dev_20261230/paid01이다. 각 단계의 source.bundle, run.tar.gz, identity는 SHA256SUMS로 연결한다. 공개 브랜치에 훈련 체크포인트와 원시 장부를 포함하지 않는다.

~~~bash
./venv/bin/python -B -m tools.v13.paid_plan --changed W05
./venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_paid*.py
~~~

실험 바이너리는 [기존 빌드](../../../tools/v13/jan_build.sh)의 tree 변형에 별도 패치를 적용한다. 아래 예시는 단일 트리다. 추가 잎의 경우 paid_leaf.patch, 단기 자식 동봉은 그 위에 paid_burst.patch, 메모리는 원 tree에 paid_memory.patch만 적용한다. 서로 다른 빌드의 대상 디렉터리를 분리한다.

~~~bash
repo=$PWD
bash tools/v13/jan_build.sh tree "$NEW" sources
cd "$NEW/src"
git apply --no-index --unidiff-zero "$repo/tools/v13/paid_continue.patch"
CARGO_TARGET_DIR="$NEW/target" cargo build --offline --locked --release --bin mcts_demo
~~~

현재 DAG는 개발 전용이다. 동결된 Rust 엔진 소스, 공식 실행기와 승인 원장은 그대로 유지한다. 해시 검증은 파일 일치성에 한정된다. 통계적 독립성이나 생산 환경의 실시간 이득은 별도 검증한다.
