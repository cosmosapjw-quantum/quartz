# A7TIME 표준 체스 UCI와 시계 측정

[실행 모듈](../../../tools/v13/a7_uci.py)과 [GUI 실행기](../../../tools/v13/a7_uci.sh)는 `position startpos moves …`의 전체 수순을 받는다. [UCI 2006](https://backscattering.de/chess/uci/)의 일반 시계·중단·준비·새 대국 명령을 지원한다. FEN, Chess960, ponder, 무제한 분석, depth와 nodes는 이 어댑터의 지원 범위 밖이다.

## 사용법

감독형 워크스테이션에서 실행기 경로를 GUI에 등록한다. a7_uci.sh의 기본 모델은 A6 C2이고 서버는 A7 수정본이다. a7.sh engine은 검증한 F2와 A7 서버를 함께 고정한다. 변경할 때는 `QUARTZ_A7_WEIGHTS`와 `QUARTZ_A7_SHA256`, 필요하면 `QUARTZ_A7_BINARY`와 `QUARTZ_A7_BINARY_SHA256`를 각각 함께 설정한다. 새 파일 사용 시 이전 검증의 적용 범위가 달라진다. 로컬 GPU 잠금과 자원 점검은 기존 실행기를 거친다.

~~~bash
tools/v13/a7_uci.sh
~~~

`uci` 이후 `uciok`, `ucinewgame`과 `isready` 이후 `readyok`를 받아 초기화와 캐시 재설정을 확인한다. 국면을 지정하고 `go wtime 60000 btime 60000 winc 1000 binc 1000 movestogo 20`을 보낸 뒤 `bestmove`를 받고 다음 국면을 전송한다. 각 go에서 한 번만 응답한다. 긴급 반환은 사전 계산한 합법수 중 사전식 첫 수이며 `info string emergency`로 구분한다. 새 국면 또는 새 대국으로 교체되거나 stop이 오면 이전 요청을 한 번 마감한다. 실행 중인 Rust 호출의 잔여 처리는 직렬 워커가 맡고 지연 응답을 버린다. GPU 커널을 중간에 취소하지 않으므로 다음 요청이 대기할 수 있다. 종료된 국면이나 거부된 입력은 0000이다.

## 시간 계약

모든 입력 시계의 단위는 ms다. 현재 좌석 시계 T, 증분 I, 다음 시한까지 남은 내 수 n에 대해 이번 배분량은 min(T, (T + (n−1)I)/n)이다. 현재 수가 끝난 뒤의 증분을 먼저 소비할 수 없다. n을 모르면 남은 시각 T를 상한으로 쓰고 검색은 기존 요청 한 번으로 제한한다. `go movetime t`는 t가 상한이다. 인자 없는 `go`는 최대 4개 가상 블록이다.

기존 8 ms Rust 요청과 1.25 ms 여유를 배분량에 넣을 수 없으면 신경망을 실행하지 않고 긴급 반환한다. A6의 `go movetime 8`과 달리 A7에서 같은 명령은 긴급 경로다. 어댑터 내부 경과 시간은 go 처리부터 출력 준비까지다. [시계 검사기](../../../tools/v13/a7_clock.py)는 부모가 position과 go를 전송하기 직전부터 bestmove 한 줄을 수신할 때까지를 재고, 명령 파싱·검산·파이프 비용도 포함한다. 별도 GUI의 렌더링 비용과 네트워크는 측정하지 않는다. 운영체제 지연 때문에 절대 시한 준수는 보장되지 않는다.

[체스 규칙 6.9와 9조](https://handbook.fide.com/chapter/e012023)를 따라 기존 자동 종국을 먼저 검사한다. 세 번 반복 또는 50수 무승부의 청구는 GUI와 심판이 맡는다. 시계 검사기는 기물 부족이 확인되면 시간패 예외 무승부로 보고, 상대 메이트 가능성을 합법적인 협조 수순으로 검증하면 시간패로 기록한다. 두 조건이 모두 확인되지 않으면 FLAG_NEEDS_ARBITER를 남긴다. 이 분기를 무승부나 유효 대국으로 자동 변환하지 않는다. 예제의 0 ms 초기 배치에는 f2f3 e7e5 g2g4 d8h4가 있다.

일반 초기 배치에서 폰 전진은 최대 16×6번이고 포획은 최대 30번이다. 이 사건 사이에는 75수 자동 종료에 의해 최대 150 ply가 가능하며 마지막 구간 한 개를 더하면 19,050 ply가 보수적 입력 상한이다. 이력 1,024개는 체스 종료 조건이 아니다. A7은 1,024를 넘는 수순도 다시 검증해 원래 순서 그대로 전송한다. 기존 A6 훈련 자료의 길이 제한과 판정은 변경하지 않았다.

## 재현과 측정 범위

A6 환경을 읽은 뒤 A7 작업 트리로 돌아와 실행한다. 최종 명령만 GPU가 필요하다. 새 출력 파일을 지정한다.

~~~bash
export PYTHONPATH="$V5/py:$PWD"
CUDA_VISIBLE_DEVICES='' A7_UCI_CPU_RUST=1 venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_v13_a7_uci.py
CUDA_VISIBLE_DEVICES='' nice -n 15 taskset -c 12 venv/bin/python -B -m tools.v13.a7_uci_replay /tmp/a7-new-clock-probe.json
timeout 420 venv/bin/python -B -m tools.v13.a7_clock --gpu
~~~

[첫 기록](UCI_CPU.json)과 [별도 재생](UCI_REPLAY.json)에서 논리 CPU 12 하나에 모의 엔진 1개와 동시 4개를 각각 배치했다. 총 80개 go에서 응답 중복이나 누락은 없었다. 60개는 잔여 시간 안에 응답했고 10개는 자동 5회 반복, 10개는 의도적으로 0 ms를 입력한 시간패였다. 긴급 반환은 총 20개로 stop 10개와 8 ms 제한 10개다. 4개를 함께 실행한 경우 첫 국면의 전체 경과 시간 범위는 105.641–183.772 ms였다. 여기에는 모의 엔진 프로세스의 최초 chess 모듈 로딩이 들어간다. 같은 조건의 stop 응답은 1.659–4.364 ms였다. 이 수치는 모의 엔진의 명령 처리 계측에 한정된다.

같은 두 실행에서 A6 WIRE의 실제 Rust 규칙과 인코더를 별도로 호출했다. 1,023, 1,024, 1,025 ply 재생에서 합법수는 각각 33, 32, 30개였고 인덱스와 비종국 판정이 python-chess 1.11.2와 모두 일치했다. 긴 수순에 대한 실제 CUDA 검색 성능과 일반적인 봉쇄형 사국의 판정 완전성은 이 시험으로 확인되지 않는다.
