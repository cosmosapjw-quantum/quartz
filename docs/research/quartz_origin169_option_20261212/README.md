# QUARTZ Origin169 — 계산의 후속 가치, 표현의 활용, 실제 추론 비용

2026-12-12 KST · **연구용 유지, 승격 보류(HOLD)**

[수렴 DAG와 13개 노드](DAG.md) · [로컬 에이전트 인계문](HANDOFF_KO.md) · [R01–R10, C01–C10 기록](LAB.md) · [최종 집계](result.json) · [입력 압축 파일](PANEL169.tar.gz)

## 결론과 다음 결정

가장 재현성이 높은 변화는 Rust의 GPU 요청 전송 경로에서 나왔다. 동일 입력의 직렬화·파이프 왕복 비용이 줄었다. 두 대국 생성 패널에서는 Origin168에서 보였던 signed 자료의 가치 학습 우위가 재현되지 않았다. 새 분산 헤드는 실제 출력에 영향을 주며 signed 자료의 손실을 낮췄다. 초반 두 블록만 보는 계산 규칙은 고정된 후속 계산보다 나은 이득을 보이지 않았다. 다음 독립 작업은 N00·N01 재확인 뒤 N03의 긴 지연부터 처리한다. 분산 헤드의 독립 학습 검증과 N11 근거 복원은 병행할 수 있다.

원격 연구 브랜치는 research/quartz-origin169-option-20261212이다. 출발점은 abdf8fa0e0d89fdb863a60477f92e8a709f7ebf3, 최초 README는 15f3a198이다. 후보마다 같은 규칙과 설정을 쓰고 기하·규칙 입력은 명시했다. 사용자별·게임별 최적화는 하지 않았다. CPU PlasticCTM은 관측기를 맡고 제어기는 명시적으로 계산을 선택한다. 시간 가격, 블록 수, 학습률 등 공통 상수는 존재한다. 기존 P2 결론은 해당 게임과 프로토콜에 한정한다. G_PROD_02, 04, 05, 06은 이번에도 재인증하지 않았다. 기존 production 기본 controller를 유지한다. 변경된 Rust 실행 경로는 coevol166 실험용이다.

## H1과 후보 변형

[수학적 유도와 반례](LAB.md) 및 [추정기](option169.py)를 참조한다. 첫 계산이 q0이고 후속 규칙 d가 중단 또는 q0/q1/q2를 선택할 때, 공통 첫 단계에 대한 차이의 추정량은 루트별로 $9\,\mathbf{1}[Q_1=0,Q_2=d(H'),d(H')\ne\mathrm{stop}]Y_2$다. 비변경 경로의 기여는 여기에 $1-S_1$을 곱한다. 두 번째 질의 전 정보만 사용하며 1/3씩 순차 무작위화와 일관된 후속 분포가 필요하다. 실제 중간 상태의 개별 평가 표본은 달라질 수 있다. 직접 관측의 합은 경로마다 소거되지 않는다. 고정 두 블록의 관측 효용과 실제 동일 시간 대전은 별도로 판정한다.

Origin166·168의 1672개 루트 중 q0 이후 590개로 조건부 이득을 적합했다. 새 2304개 루트의 9216블록 중 첫 두 블록만 주 검정에 사용했다. q0 817건 중 정책은 791번 q2, 26번 q0를 제안했고 한 번도 멈추지 않았다. 로그와 실제로 일치한 261건 중 226건의 첫 선택은 유지되었다. 추가 계산의 평균 증분은 +0.007533, 추가 비용은 553.0 µs이다. 2000회 층화 루트 재표집 구간은 [−0.02511, 0.04018]이다. 같은 q0 뒤 무조건 q2인 경우와 관측 이득 차이는 0이다. 비변경 경로가 전부인 점은 첫 계산의 순수 정보가치나 시간 효율을 입증하지 않는다. 전체 평가 루트가 서로 다른 판을 뜻하지 않는다.

- [옵션 결과](option.json)에는 각 게임군 결과, 종료 누락에 대한 범위, 대조 정책을 기록했다. 전체 첫 두 블록의 미확인 후속 평가 53개 중 주 비교의 유효 가중치에 들어간 미확인 항은 없었다.
- [하네스](mutation169.py)는 이전 1291계보와 168의 20단계 아이디어에서 제약된 특징 마스크·질의쌍·수축 강도를 갖는 1311개 후보를 실행했다. 기존 168 proposal mass를 가져오고 새 단계에 20/1311을 할당했다. 817개 상태에서 실제 선택 벡터는 276종이었다. 같은 행동 벡터에 몰린 가중치를 개수로 나누고 효용 및 상대 비용에 따른 지수 가중치를 반영했다. [개별 기록](descendants169.jsonl)의 상태는 해당 파생 규칙에만 귀속된다. 이름이 가리키는 과거 전체 구현이 재인증되는 것은 아니다.
- 가중 비복원으로 선택한 64개를 추가 1152루트에서 똑같이 가중해 시험하니 56개 행동 벡터가 나왔다. q2와의 +0.00675 차이는 단 하나의 루트에서 발생했고 미종료 경계는 [−0.01208, 0.02558]이다. 채택 근거가 부족하다. 64개가 같은 루트를 공유한다. 온전한 가중 스케줄러의 효과 추정과 구분한다.
- 학습의 다음 표본 제안은 common5, common4, CE 각각에서 exp((기준−후보)/(기준+후보))를 정규화했다. 새 모델의 자원 조건이 달라 이전 학습 가중치는 참조용으로 분리했다. 시스템 전역 정책은 바꾸지 않았다.

## H2와 H3의 실제 GPU 훈련

| 훈련 출처 / 헤드 | 공통 5군 가치 MSE | C4 제외 4군 | 7군 정책 CE | 훈련 후 추가 경로를 끈 5군 MSE |
|---|---:|---:|---:|---:|
| Fixed 평균 | 0.738391 | 0.691399 | 2.755825 | 0.738391 |
| Fixed 분산 | 0.734800 | 0.681401 | 2.674674 | 0.838658 |
| Fixed 평균 재투영 | 0.829159 | 0.777273 | 2.684547 | 0.823027 |
| Signed 평균 | 0.812158 | 0.774487 | 2.712622 | 0.812158 |
| Signed 분산 | 0.759656 | 0.723442 | 2.680963 | 0.873693 |
| Signed 평균 재투영 | 0.806781 | 0.777121 | 2.671741 | 0.829156 |

총 864판 중 694판 자연 종료. 패널별로 학습 자료를 각각 16판, 평가 자료를 각각 8판씩 9개 게임 설정에서 생성했다. 학습은 CPU 검색 자료와 CUDA 학습의 조합이다. 부모 실행 파일을 고정해 수집했다. 평가 자료에서 학습군과 차례·전체 평면·정렬된 합법수가 일치한 기록을 각각 1740개와 1637개 걷어냈다. 대칭 동일성은 추가 검사 대상이다. 각 출처의 정책·실제 종국 라벨 수와 평가 출처 비중을 맞췄다. 훈련당 패널별 4938/4959개 정책, 2952/2877개 가치 표본이다. 평가 2912/3084개 중 가치 라벨은 1674/2110개다. 체스는 둘째 패널에서, Go9는 양쪽에서 종국이 부족해 공통 가치 비교에서 제외했다. 학습 자료 생성의 시간 일치까지 보장하지 않는다.

공통 5군은 TicTacToe, Othello, Connect Four, Hex, Gomoku다. 설정 내 평균, 게임군 내 설정 평균, 게임군 동일 평균을 순서대로 취했다. 2개 생성 패널 안에 2개 학습 초기화를 중첩했다. 16회 사전 비교에 같은 수의 학습 파라미터로 평균을 재투영하는 대조군 8회를 추가했다. 재투영은 한 시드에서 큰 손실이 있어 평균 하나로 단정하지 않는다. 24장의 체크포인트를 각각 검증했다. 입력 라벨은 자체 검색 방문 분포와 실제 종국 보상이다. 외부 엔진의 정책·가치 또는 teacher–student distillation은 쓰지 않았다.

[학습 코드](training169.py)에서 K=16, 폭 192, Transformer 두 층, local SE, direct readout과 168의 직교 반사를 사용한다. 1,320,292개 파라미터에는 미사용 및 동결 경로가 포함된다. 추가 경로는 $W\in\mathbb R^{192\times192}$를 0에서 시작한다. 분산의 좌표 평균으로 나눈 상대 분산을 가치 입력에 더한다. 평균 재투영 대조군은 같은 W에 절댓값 평균으로 정규화한 평균 벡터를 넣는다. 배치 64, FP32, AdamW 0.001, 5 epochs. RTX 3070 8GiB에서 주 실험의 PyTorch 최대 예약량은 682 MiB였다. 초기 동일성은 작은 TicTacToe 예시에서 검사했다.

Signed 평균의 5군 MSE는 패널별 0.86380/0.76052, 분산 헤드는 0.78567/0.73364다. Fixed 평균 0.71856/0.75822와 분산 0.71125/0.75835의 차이는 더 작고 방향이 일정하지 않았다. 새 분산 경로를 끄면 같은 모델의 손실이 커졌지만, 기하 구조의 보편적 우수성이나 다른 분포로의 전이는 미확정이다. 평가 패널을 재사용한 대조군은 탐색용이다.

## H4의 실행 경로와 지연

[측정 자료](result.json)에서 A는 signed_switch + PlasticCTM, B는 Fixed다. 두 controller는 각 대전에서 동일한 GPU 평가기를 쓴다. CPU fallback과 초기 GPU frontier가 포함된다. 작은 모델은 168의 128100개 파라미터 체크포인트, 큰 모델은 169의 패널 0·시드 1691·Fixed 분산 체크포인트다. 시간 비교는 같은 모델 내에서 읽는다. 각 열의 승패는 A 관점이다.

| 모델·경로 | A 평균 ms | B 평균 ms | 승/패/종료 무승부/미종료 |
|---|---:|---:|---:|
| 소형 기존 포맷·일반 추론 | 39.793 | 38.509 | 10/17/3/6 |
| 소형 기존 포맷·CUDA graph | 28.997 | 29.569 | 7/21/2/6 |
| 소형 버퍼·일반 추론 | 18.542 | 18.293 | 11/18/1/6 |
| 소형 버퍼·CUDA graph | 8.687 | 8.759 | 11/16/2/7 |
| 대형 기존 포맷·CUDA graph | 22.671 | 23.601 | 12/14/2/8 |
| 대형 버퍼·CUDA graph | 7.035 | 7.228 | 12/14/2/8 |

각 조건에서 9개 설정 × 2개 시작 국면 × 색상 교환으로 36판, 전체 216판이다. 시작 국면이 조건 간 반복되므로 216개의 독립 대국으로 합치지 않는다. 실제 검색이 방문하는 국면과 계산량, 프로세스 부하가 달라질 수 있다. 일부 실행은 CPU 컴파일과 겹쳤다. 실험별 동적 시간 배분의 차이가 있어 승률 판정은 보류한다.

GPU worker의 동일 입력 비교에서 최대 출력 차이는 소형 3.204e−7, 대형 5.514e−7이다. 고정 입력 12개에 대한 소형 모델의 게임 설정별 p50의 중앙값은 처음 3.323 → 0.520 ms였다. CUDA graph와 고정 버퍼 입력 처리의 결합 효과다. 별도의 [고정 입력 파이프 측정](wire.json)은 기존·새 포맷을 교대로 2회 예열 후 각각 12회 반복했다. 같은 JSON 바이트에 대해 체스 38.753 → 0.579 ms, Omok15 64.778 → 0.669 ms였다. 이 수치는 직렬화, 파이프 전송과 길이 응답까지 포함하며 GPU 계산은 제외한다. Rust counting sink의 97384 → 1은 쓰기 함수 호출 수로, 운영체제 syscall 수와 동일하다고 가정하지 않는다.

[대형 GPU 상세 기록](buffer_wide.json)의 move_times169는 [개시 쌍, 색상 교환 여부, ply, A 여부, 배정 µs, 실측 ns] 순서다. p95는 A 13.104, B 12.591 ms다. 8 ms 초과는 A 261/542, B 276/541이고 동적 배정 초과는 139/542와 298/541이다. signed는 남은 시간 은행의 명목 배정에 9/5를 적용할 수 있다. 큰 모델의 양쪽 평균이 모두 8ms 아래인 설정은 6/9개다. 체스·Omok15·Go9가 미달했다.

외부 런타임 디렉터리의 전체 8종(OpenSpiel, Pons, Stockfish, GNU Go, MoHex, Rapfi Search, Rapfi NNUE, NN7)으로 [19개 조합](external.json)을 재검사했다. 합법성·규칙 75건과 GNU Go 기권 1건이다. 외부 점검은 동결된 참조 모델과 규칙을 대상으로 했고 학습과 새 모델의 대전 성적에 합치지 않았다.

## 재현 및 인계

일반적인 검증은 저장소 루트에서 다음 두 명령으로 수행한다. 추정 결과의 비용 분위수에서 BLAS 병렬 합산 순서에 따른 3e−13 µs 차이가 한 곳 발생해 단일 스레드를 사용했다. 현재 패키지에서는 같은 호스트에서 3개 결과가 바이트 단위로 재현된다. 라이브러리·CPU가 다르면 해시와 수치 차이를 별도로 조사한다.

```bash
z=docs/research/quartz_origin169_option_20261212
venv/bin/python -B "$z/verify169.py"
```

두 패키지는 168의 98개와 169의 91개 입력을 담는다. 169에는 자가대국·기본 후속 계산·추가 검증 90개 gzip 파일과 새 대형 대전 평가기 한 개가 있다. 24개 학습 체크포인트와 두 버전의 실행 바이너리는 외장 디스크 RAW169에 있다. SHA-256과 자료 목록은 [PANEL169.json](PANEL169.json), [panels.json](panels.json), [audit.json](audit.json) 및 [result.json](result.json)을 참조한다. CPU 재생은 GPU 재훈련과 동일한 작업이 아니다.

전체 실험을 다시 실행하려면 별도 검증용 worktree와 빈 실행 디렉터리를 사용한다. 스크립트가 소스 인접 결과를 갱신한다. 아래는 이 호스트의 기존 지점과 순서다. CUDA 사용 전후 인계문의 점유 관리 지시를 따른다. 외부 엔진은 원래 설치와 Origin159/166 자산이 필요하다. 신규 실험에서는 새 시드와 별도 자료 경로를 등록한다.

```bash
set -euo pipefail
z=docs/research/quartz_origin169_option_20261212
export OPENBLAS_NUM_THREADS=1
export Q169_RUN="$(mktemp -d "$PWD/../q169-rerun.XXXXXX")"
export Q169_PREV=/home/cosmosapjw/quantum/research/quartz_origin168_switch_20261212_run
export Q169_OLD=/home/cosmosapjw/quantum/research/quartz_origin166_coevol_arch_run_20261208
cp "$Q169_PREV/target/release/mcts_demo" "$Q169_RUN/baseline"
export CARGO_BUILD_JOBS=5 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export CARGO_TARGET_DIR="$Q169_RUN/buffer_target"
cargo build --locked --offline --release
cargo test --locked --offline --release
venv/bin/python -B "$z/test169.py"
venv/bin/python -B "$z/option169.py" --test
venv/bin/python -B "$z/generate169.py"
venv/bin/python -B "$z/option169.py"
venv/bin/python -B "$z/challenge169.py"
venv/bin/python -B "$z/mutation169.py"
venv/bin/python -B "$z/training169.py"
venv/bin/python -B "$z/control169.py"
export Q169_BIN="$CARGO_TARGET_DIR/release/mcts_demo" Q169_PROFILE=1
venv/bin/python -B "$z/infer169.py"
venv/bin/python -B "$z/wide169.py"
venv/bin/python -B "$z/wire169.py"
venv/bin/python -B docs/research/quartz_origin168_switch_20261212/external168.py --repo "$PWD" --out "$PWD/$z/external.json" --roots 4
```

기존 관측값의 집계는 원래 실행 디렉터리와 입력이 모두 있는 상태에서 `aggregate169.py`로 수행했다. 이전 전송 경로까지 재구성할 때는 별도 worktree에서 C08 `ed289815`의 Rust를 빌드해 `$Q169_RUN/target/release/mcts_demo`로 지정하고 Q169_BIN과 Q169_PROFILE을 해제한 자식 셸에서 infer169와 wide169를 실행한다. 현재 전송 경로의 Rust는 C09 `c55c5aeb`다. 실제 빌드 로그, 종료 코드 확인 파일, 원 모델별 설정, 실측 결과를 새 실행에 맞게 보존한다. 전체 빌드의 검증 결과는 900개 통과, 0개 실패, 89개 제외였다. 154개의 기존 바이너리 빌드 경고도 기록했다.

## 문헌과 적용 범위

- [Hay 외, Selecting Computations](https://www.auai.org/uai2012/papers/123.pdf), [Sezener & Dayan, Static and Dynamic Values of Computation in MCTS](https://proceedings.mlr.press/v124/sezener20a.html). 두 단계 메타결정과 조기 중단 반례의 근거.
- [Mattar & Daw, 2018](https://doi.org/10.1038/s41593-018-0232-z), [Sagiv 외, 2025](https://doi.org/10.1016/j.neuron.2025.09.021), [Russek 외, 2025](https://doi.org/10.1111/cogs.70119). 미래 필요도에 따른 replay와 선택 전 정보에 기반한 시간 배분. 게임군 수요를 동일하게 두었다. 신경생물학적 동일성을 가정하지 않았다.
- [Jiang & Li, 2016](https://proceedings.mlr.press/v48/jiang16.html). 순차 정책 평가의 비교 문헌이며 여기서는 직접적인 단계별 역확률 가중 추정을 사용했다.
- [Okabe 외, 2018](https://www.isca-archive.org/interspeech_2018/okabe18_interspeech.html), [Shiri 외, Quick-CapsNet](https://arxiv.org/abs/2510.07600). 평균과 산포의 동시 활용 및 슬롯 압축에 관한 설계 동기다. 상대 분산 readout과 Quartz 결합은 이 연구의 변형이다.
