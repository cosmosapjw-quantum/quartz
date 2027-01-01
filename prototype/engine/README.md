# QUARTZ 1.3.0-alpha.2

Linux x86-64용 통합 시험판. Rust MCTS, 내장 전술 증명, CPU Plastic CTM 관측기, CLIPR-Net 가중치 세 개, CUDA 그래프 실행 코드 및 Rust 소스가 들어 있다. 기존 프로그램을 교체하지 않고 압축을 푼 디렉터리에서 실행한다. 외부 ZIP 해시를 먼저 확인한다. 실험 바이너리의 glibc 요구 버전은 2.39 이상이다. Python 3.12로 시험했다.

~~~bash
sha256sum -c SHA256SUMS
chmod +x bin/mcts_demo
bin/mcts_demo --version
python3 -B -m tools.v13.alpha_runtime --game gomoku7 --moves '[0,7,1,8,2,16]' --trace
python3 -B -m tools.v13.alpha_runtime --game hex5 --moves '[5,12]'
~~~

첫 국면은 행동 3으로 즉승한다. 증명이 탐색을 생략하면 gq4.skipped가 참이고 방문분포는 비어 있다. 두 번째 명령은 가상 4블록의 CPU 탐색이다. 두 명령은 표준 라이브러리만 쓴다. CPU 탐색에는 신경망이 없다.

## GPU

PyTorch 2.11.0+cu128, NumPy, RTX 3070 Ti에서 시험했다. 호환되는 CUDA 환경과 Python 패키지는 사용자가 설치한 것을 쓴다. --model로 OO, CC, PR 중 하나를 고른다. OO는 원 표적, CC는 교정 표적, PR은 추가 규칙 증명으로 조건화한 표적이다. 세 모델 모두 동일한 첫 초기화 4109201의 소규모 연구용 체크포인트다. PR에는 추가 교정 4건이 있으며, 기력 우위를 보장하지 않는다. 관측기는 게임 계열별로 해당 계열을 제외하고 학습한 모델을 자동 선택한다.

~~~bash
python3 -B -m tools.v13.alpha_runtime --model CC --game gomoku7 --moves '[0,17,4,3]'
printf '%s\n' '[]' '[5,12]' | python3 -B -m tools.v13.alpha_runtime --model PR --game hex5 --stream
~~~

한 번 로드한 후 여러 국면을 처리하려면 --stream을 사용한다. 매 줄에 초기 상태부터의 전체 합법 수순을 JSON 배열로 넣는다. 게임 도중부터 잘라낸 수순은 허용하지 않는다. 실제 요청 예산은 8 ms, 기존 유보량은 1.25 ms다. client_ns는 연결 후 한 번의 직렬화·전송·응답 해석에 걸린 시간이다. 로딩·그래프 예열·캐시 초기화는 따로 수행한다. 마감이 보장되지는 않는다. --reference는 원래의 전체 추론 코드를 쓴다.

| 게임 | 수 표현 | 내장 증명 |
|---|---|---|
| gomoku7 | 7×7, 네 돌 연속, 행 우선 | 지원 |
| hex5 | 5×5, 교환 규칙 없음 | 지원 |
| gravity_connect4 | 0–6 열 | 지원 |
| othello6, othello8 | 행 우선, 패스 36 또는 64 | 지원 |
| tictactoe, gomoku15_omok | 행 우선 | 미지원 |
| chess | UCI 문자열 배열 | 미지원 |
| go9_cn | 행 우선, 패스 81 | 미지원 |

선택형 실행기는 지원 게임에서 --gate veto로 동작한다. --gate proof는 루트 증명만 사용하며 --gate off는 원래 탐색을 실행한다. Rust --server 자체의 기본 경로는 gq4를 명시할 때만 활성화된다. 원 방문분포와 최종 행동을 분리한다. gq4.first는 미결 상태에서 원 제안이고 chosen_idx는 최종 행동이다. 단기 반박을 피한 수에도 이후 패배 가능성이 있다. --trace는 구간 배열을 포함하므로 실행 시간 측정 때는 끈다.

## 소스 빌드와 복귀

Git, Rust 1.100.1, Cargo.lock에 필요한 로컬 crate 캐시가 필요하다. 배포 파일의 해시를 확인한 다음 아래처럼 원본을 보존한 채 별도 위치에 빌드한다.

~~~bash
out=$(mktemp -d)
bash src/alpha2/build.sh "$out" test
"$out/release/mcts_demo" --version
~~~

설치는 별도 시스템 변경을 하지 않는다. 원래 호출 경로로 돌아가고 프로세스를 닫으면 복귀가 끝난다. 이 배포판은 독립 검증을 통과한 정식 기본 엔진으로 승격하지 않았다. 훈련 자료, PyTorch와 CUDA 자체, 전체 과거 기보는 포함하지 않는다.
