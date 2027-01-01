# QUARTZ 1.3.0-alpha.4

Linux x86-64 개발용 선택 배포판이다. Python 3.12, glibc 2.39, CUDA 사용 시 PyTorch 2.11.0+cu128과 NumPy가 기준 환경이다. 외부 ZIP과 .sha256을 같은 폴더에 놓고 체크섬을 대조한 뒤 빈 폴더에 압축을 푼다. 다음 명령은 압축을 푼 번들 디렉터리에서 실행한다.

~~~bash
sha256sum -c SHA256SUMS
python3 -B -S -m tools.v13.a4_runtime --game gomoku7 --moves '[0,7,1,8,2,16]' --trace
python3 -B -m tools.v13.a4_runtime --model TR --game hex5 --moves '[5,12]' --exact-first
python3 -B -m tools.v13.a4_runtime --model TR --game hex5 --moves '[5,12]' --guard
~~~

첫 번째 착수 명령은 CPU 단독 4블록 탐색이며 action은 3이다. CUDA 모델을 지정하면 요청당 8 ms 예산에 1.25 ms 유보를 적용한다. --stream은 한 줄에 전체 합법 수순의 JSON 배열 하나씩 받아 순차 처리한다. 첫 수부터 남김없이 전송한다. --moves와 함께 쓰지 않는다.

| 환경 | 수순 | 종반 증명 |
|---|---|---|
| othello6, othello8 | 행 우선 번호, 패스 36 또는 64 | 지원 |
| gravity_connect4 | 열 번호 0–6 | 지원 |
| hex5, gomoku7 | 행 우선, 교환 없음·4연속 | 지원 |
| tictactoe, gomoku15_omok | 행 우선 | 미지원 |
| chess | UCI 문자열 | 미지원 |
| go9_cn | 행 우선, 패스 81 | 미지원 |

모델을 생략하면 CPU에서 실행한다. OO는 기존 alpha.2 가중치다. CC, PR, TR은 공통 3,187행과 신규 334행으로 학습한 첫 시드 4109201의 가중치다. 신규 국면에서 CC는 원 방문분포, PR은 최적 행동으로 조건화한 분포, TR은 열등한 확률 질량을 최적 집합으로 균등 이동한 분포를 쓴다. --stat은 Plastic CTM 대신 통계 신호를 공급한다. 제어기는 비신경 방식이다. --gate는 지원 환경에서 veto가 기본이며 proof 또는 off로 변경할 수 있다. 미지원 환경은 off만 허용한다.

## 종반과 비용

개발 후보 FAST는 --model TR --exact-first 조합이다. 지원 규칙에서 빈칸이 1~8개이면 신경망을 호출하기 전에 Rust로 모든 행동의 종국 가치를 푼다. 최적 행동 중 가장 작은 번호를 택한다. 이때 model과 response는 null이다. exact.value는 착수자 기준 승·무·패를 1·0·−1로 나타낸다. 최초 요청이 이 경우라면 PyTorch 자체가 필요 없다.

~~~bash
h='[2,1,3,4,4,4,4,1,2,3,2,2,1,3,3,5,2,2,0,1,6,6,6,6,6,4,1,4,3,3,1,5,6,5,5]'
printf '%s\n' "$h" "$h" | python3 -B -S -m tools.v13.a4_runtime --model TR --game gravity_connect4 --exact-first --stream
~~~

같은 직렬 스트림에서 동일한 규칙·착수자·전체 이력을 반복하면 기존 증명을 재사용한다. 이 예의 두 번째 응답은 exact.cache_hit이 참이고 exact.nodes는 0이다. 최초 계산의 노드 수는 exact.source_nodes에 보존한다. 별도 대국의 시간 비교에는 새 스트림을 쓴다. --exact-endgame은 기본 탐색을 마친 뒤 추가 시간을 사용해 종반을 검사한다. 최종 action과 원래 response.chosen_idx가 다를 수 있다. 두 옵션은 동시에 선택할 수 없다.

## 중단 복구와 시간 해석

--guard는 CUDA 요청에만 별도 선택한다. 추가 Rust 규칙 서버로 합법 수를 구하고, 제시간에 유효한 응답이 확보되지 않으면 가장 작은 합법 번호로 복귀한다. 이때 fallback, reason, submitted, restart, overdue를 확인한다. 대체 행동은 기력이나 최적성이 보장되지 않는다. restart가 참이면 응답 출력 뒤 해당 엔진과 GPU 소켓을 정리하고 다음 탐색 요청에서 새로 연결한다. --exact-first가 먼저 해결한 요청에는 이 절차가 적용되지 않는다. --guard와 사후 검사 --exact-endgame은 병용할 수 없다.

client_ns는 준비된 서비스에서의 처리 시간이다. 보호 모드에서는 합법 수 준비 시간도 포함한다. 프로세스 시작, 모델 초기화, 캐시 초기화, 서비스 교체 시간과 터미널 입출력은 제외한다. 호스트 스케줄링과 규칙 서버 대기 등으로 실제 마감 시간을 초과할 수 있다.

## 재현과 복귀

manifest.json의 inherited_base_commit은 상속한 연구 브랜치 출발점이다. 실제 번들의 런처와 각 파일은 runtime_sha256 및 files로 확인한다. 동봉한 Rust MCTS 실행 파일의 버전은 alpha.2이고 번들의 버전은 alpha.4다. Rust 1.100.1과 Cargo.lock에 맞는 오프라인 캐시에서 다음과 같이 별도 빌드한다. 솔버는 컴파일 입력 경로가 달라지면 panic 문자열 때문에 바이트가 달라질 수 있다.

~~~bash
out=$(mktemp -d)
bash src/alpha2/build.sh "$out" test
{ cat prototype/gq4/src/lib.rs; echo; cat prototype/engine3/endings.rs; } > "$out/solver.rs"
rustc --edition=2021 -O "$out/solver.rs" -o "$out/endings"
~~~

--model OO --reference는 alpha.2 가중치와 기존 전송 경로를 재현한다. 이전 CC, PR, TR 또는 이전 런처를 재현할 때에는 원본 alpha.3을 별도 폴더에 설치해 사용한다.
