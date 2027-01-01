# QUARTZ 1.3.0-alpha.3

Linux x86-64, glibc 2.39 이상에서 시험하는 개발 배포판이다. 빈 디렉터리에 풀고 외부 ZIP 체크섬과 내부 SHA256SUMS를 확인한다. 독립 설치한다. CPU 실행은 Python 3.12 표준 라이브러리와 동봉한 Rust 엔진을 사용한다. CUDA는 별도 설치한 PyTorch 2.11.0+cu128 및 NumPy 환경에서 시험했다.

~~~bash
sha256sum -c SHA256SUMS
python3 -B -m tools.v13.a3_runtime --game gomoku7 --moves '[0,7,1,8,2,16]' --trace
python3 -B -m tools.v13.a3_runtime --game hex5 --model TR --moves '[5,12]'
printf '%s\n' '[]' '[5,12]' | python3 -B -m tools.v13.a3_runtime --game hex5 --model OO --reference --stream
~~~

첫 호출의 action은 3이다. 모델을 생략하면 CPU 전용 4블록 탐색이다. 신경망 사용 시 모형을 명시한다. OO는 이전 배포 가중치다. CC, PR, TR은 동일한 3,187행과 초기값 4109201로 학습한 모델이다. 새 행에서 각각 원 방문분포, 조건화, 증명 기반 하한 수송을 사용한다. 강도 우위가 확정되지 않았다. 관측기는 Plastic CTM이며 --stat은 통계 기반 신호만 사용한다. 제어기는 신경망과 독립이다. --reference는 alpha.2의 입력 전송 경로다. 계열마다 별도 튜닝하지 않는다.

| 게임 | 이력 인코딩 | 증명 |
|---|---|---|
| othello6, othello8 | 행 우선, 패스 36 또는 64 | 지원 |
| gravity_connect4 | 열 번호 0–6 | 지원 |
| hex5, gomoku7 | 행 우선, 각각 교환 없음·4연속 | 지원 |
| tictactoe, gomoku15_omok | 행 우선 | 미지원 |
| chess | UCI 문자열 | 미지원 |
| go9_cn | 행 우선, 패스 81 | 미지원 |

--stream의 줄마다 최초 상태부터의 전체 합법 수순을 준다. 지원 게임에서 기본 --gate veto는 내장 반박을 포함하며 --gate proof는 루트 증명만 사용한다. --gate off로 끈다. GPU 요청은 8 ms 예산, 1.25 ms 유보다. 지연 상한을 보장하지 않는다. client_ns는 초기화와 예열 이후 단일 엔진 요청의 직렬화부터 응답 해석까지다.

선택 사항인 --exact-endgame은 지원 게임에서만 사용한다. 빈칸 8개 이하일 때 응답 이후 별도 Rust 프로세스에서 모든 합법 행동의 미니맥스 가치를 계산한다. 이 시간은 8 ms 외부다. 지연 제한이 있을 때에는 끈다. 최종 반환값은 action이며 원 응답 response.chosen_idx와 방문분포를 보존한다. 원래 행동이 최적인 경우 유지한다. 추가 소요 시간은 exact.extra_ns, 현재 선수 기준 WDL 가치 증가량은 exact.delta다.

## 빌드 및 복귀

Rust 1.100.1, Git과 Cargo.lock에 지정한 로컬 의존성 캐시를 사용한다. 기존 alpha.2 Rust MCTS 엔진을 같은 소스에서 다시 빌드했다. alpha.3 버전은 manifest.json에 기재한다.

~~~bash
out=$(mktemp -d)
bash src/alpha2/build.sh "$out" test
{ cat prototype/gq4/src/lib.rs; echo; cat prototype/engine3/endings.rs; } > "$out/solver.rs"
rustc --edition=2021 -O "$out/solver.rs" -o "$out/endings"
~~~

이 디렉터리를 사용하지 않고 기존 alpha.2 경로에서 실행하면 되돌릴 수 있다. 현재 번들에서 --model OO --reference를 쓰면 같은 가중치와 전송 방식을 사용한다. 이전 CC, PR 이력 재현에는 원본 ZIP을 사용한다.

## 종반에서 신경망 호출 생략

--exact-first를 선택하면 지원 환경에서 빈칸이 8개 이하일 때 Rust 완전탐색을 먼저 실행한다. 새 프로세스에서 첫 요청이 이 경우라면 GPU 모델도 로드하지 않는다. action은 최적 수 중 가장 작은 번호이고 exact.value는 현재 선수 기준 WDL이다. 모델과 탐색 응답은 null이다. 동률에서 원래 탐색과 다른 수를 둘 수 있다. 그 외에는 기존 탐색을 쓴다. --exact-endgame과 동시에 선택할 수 없다. client_ns는 준비된 솔버 요청과 응답 해석·행동 선택을 포함하며 프로세스 시작은 제외한다. 마감 시간을 보장하지 않는다.

~~~bash
python3 -B -m tools.v13.a3_runtime --model TR --game gravity_connect4 --exact-first --moves '[2,1,3,4,4,4,4,1,2,3,2,2,1,3,3,5,2,2,0,1,6,6,6,6,6,4,1,4,3,3,1,5,6,5,5]'
~~~
