# QUARTZ A6 표준 체스용 UCI 어댑터

[실제 프로세스 기록](UCI.json) · [실행 모듈](../../../tools/v13/a6_uci.py) · [로컬 실행기](../../../tools/v13/a6_uci.sh)

이 버전은 A6 개발 워크스테이션의 감사된 Rust 규칙·탐색 바이너리, Plastic CTM 관측기, CLIPR-Net과 CUDA를 사용한다. Stockfish 프로세스를 실행하지 않는다. 기본 가중치는 동결 G1이다. 이번 M을 시험하려면 다음과 같이 실행한다.

```bash
cd "$HOME/quantum/research/quartz_v13_dev_20261230"
bash tools/v13/a6_uci.sh M
```

GUI에는 위 실행기 절대 경로를 지정할 수 있다. 인자를 생략하면 G1을 읽는다. 실행기가 로컬 자원 확인과 공유 GPU 잠금을 거치며, 첫 `isready`에서 CUDA 초기화와 워밍업을 수행한다. 표준 출력은 UCI 응답 전용이다. 직접 실행 시 `python -B -m tools.v13.a6_uci --checkpoint PATH --sha256 SHA256`에 검증된 ReaderV13 파일과 지문을 함께 전달한다. 여기에는 이미 설정된 로컬 런타임 및 GPU 자원 할당이 필요하다. 가중치와 바이너리는 로컬에 있다. 이 저장소만으로 다른 PC에서 동일한 서비스를 즉시 실행할 수는 없다.

## 지원 범위

```text
uci
ucinewgame
isready
position startpos moves e2e4
go
position startpos moves f2f3 e7e5 g2g4
go movetime 8
quit
```

`go`는 최대 4개 가상 블록이다. `go movetime 8`의 8 ms는 Rust 요청 예산이다. 위치 검산, 전송, 파이썬 처리 비용은 별도로 발생한다. 각 탐색에 앞서 마지막으로 확정된 전체 수순을 지정한다. 1,024 ply까지의 표준 체스 초기 배치 이력을 사용하며 캐슬링은 킹 도착 칸을 쓴다. 5회 반복 및 75수는 자동 종료이고 선택적 무승부 청구는 하지 않는다. 잘못된 수순은 이전 국면을 무효화한다. 종국 또는 거절된 탐색 요청에는 이유와 `bestmove 0000`을 출력한다. 워커 오류는 진단 후 프로세스를 종료한다.

FEN, Chess960, 무제한 분석, ponder, 일반 시계 배분, depth, nodes 등은 지원하지 않는다. 이력 없는 FEN에서는 반복 판정과 신경망 과거 평면을 복원할 수 없다. 동기식 1회 요청으로 실행하므로 `stop`으로 진행 중인 탐색을 즉시 취소할 수 없다. 일반 대회 시계나 무인 장시간 운용에는 이 제한을 고려해야 한다.

## 확인한 결과

`A6_UCI_CPU_RUST=1 CUDA_VISIBLE_DEVICES="" python -B -m pytest -q -p no:cacheprovider tests/test_v13_a6_uci.py`에서 40개가 통과했다. 이 중 로컬 통합 시험은 실제 Rust 규칙과 인코더를 사용하며 신경망 응답은 대용 객체로 제공한다. 캐슬링, 앙파상, 나이트 승격, 음성 요청, 잘못된 정책과 지문을 포함했다. python-chess가 표준 체스에서 `e1h1`까지 캐슬링으로 해석하는 사례를 재현하고 실제 합법수 열거에 들어 있는 `e1g1`만 받도록 수정했다.

별도로 M 체크포인트를 사용한 실제 CUDA 자식 프로세스에서 4건 모두 합법적인 수를 반환했다. 초기 국면과 백 캐슬링 뒤 각 64회 탐색, `1.e4` 뒤 176회 탐색, 즉시 메이트 `d8h4`는 탐색 없이 확정했다. 종국, 잘못된 FEN, 지원하지 않는 depth 요청도 확인했다. 벽시계 1건의 Rust 클라이언트 계측은 7.648 ms, 어댑터 계측은 8.573 ms였다. 표본 1건으로 지연 분포나 실시간 보장을 추정하지 않는다.

실제 프로세스 시험 명령은 `bash "$V5/gpu.sh" tools.v13.a6_uci_smoke`다. 전용 결과 파일 `$V6/uci/SMOKE.json`을 배타적으로 생성하므로 다시 측정할 때는 기존 결과를 보존하고 새 출력 경로를 준비한다. 이 시험은 파이썬 모듈을 직접 실행했고 로컬 GUI 실행기의 셸 문법과 출력 필터는 따로 검사했다.
