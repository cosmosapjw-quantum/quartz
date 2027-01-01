# QUARTZ GQ4 1.3.0-alpha.1

Linux x86-64용 선택형 전술 증명 모듈. QUARTZ v1.3 개발 엔진과 함께 검증한 프로토타입이다. Python 표준 라이브러리와 Rust 실행 파일로 구성된다. 학습 모델과 MCTS 서버는 포함하지 않는다. 예제는 실제 개발 대국의 저장된 제안과 방문확률을 사용하므로 GPU 없이 실행된다.

## 실행

Linux x86-64, glibc 2.34 이상, Python 3.10 이상을 권장한다. 먼저 별도 디렉터리에 압축을 풀고 그 디렉터리로 이동한다. 전달된 외부 ZIP의 SHA-256도 비교한다.

~~~bash
sha256sum -c SHA256SUMS
chmod +x bin/proto_gate
python3 -B demo.py
GQ4_BIN="$PWD/bin/proto_gate" python3 -B -m unittest discover -s tests
~~~

첫 제안 39가 상대에게 강제 승리를 허용한다. 후보를 순서대로 확인해 처음 반박되지 않은 수 8을 선택한다. 다른 Linux 환경에서 소스부터 빌드할 수 있다. 실험 호스트는 rustup의 1.100.1 도구 체인을 사용했다. 동일 호스트에서 이 이름으로 지정한 빌드의 바이트 일치를 확인했다. 같은 버전을 가리키는 stable 별칭에서는 동작이 일치했으나 바이너리 해시가 달랐다. 외부 crate 의존성은 없다. 원본 Git 디렉터리에서 실행하는 경우 아래 방법을 사용한다.

~~~bash
export CARGO_TARGET_DIR="$PWD/target"
cargo test --locked --release --offline
cargo build --locked --release --offline
GQ4_BIN="$PWD/target/release/proto_gate" python3 -B -m unittest discover -s tests
python3 -B demo.py --gate "$PWD/target/release/proto_gate"
~~~

## MCTS 연결

~~~python
from adapter import Gate

def choose(gate, game, history, engine):
    def search():
        reply = engine(game, history)
        return reply["chosen_idx"], reply["visit_probs"]
    return gate.choose(game, history, search, veto=True)

with Gate("./bin/proto_gate", timeout=2.0) as gate:
    result = choose(gate, "gomoku7", [], lambda game, moves:
                    {"chosen_idx": 17, "visit_probs": [(17, 1.0)]})
    print(result.action, result.skipped)
~~~

호출부에서 예시 함수를 자기 엔진의 동기 호출로 바꾼다. 한 스트림당 프로세스 한 개를 유지한다. history에는 초기판부터의 합법 행동을 순서대로 넣는다. 현재 선수·이력·보드가 같은 상태의 제안만 허용한다. 증명으로 결정되면 search를 호출하지 않는다. 미결이면 한 번 호출한다. 방문확률은 합이 1인 중복 없는 합법 행동과 확률의 쌍이다. 누락 수에는 0을 부여한다. 제안을 우선하고 나머지는 방문확률 내림차순, 동률은 작은 행동 번호가 먼저다. 모든 수가 반박되면 제안을 보존한다. 원래 방문분포는 수정하지 않는다. 제안과 실행된 행동을 구별해 저장한다.

veto=False는 호출 전 증명만 남긴다. 완전한 비활성화는 연결기를 우회하고 기존 엔진을 직접 호출하는 것이다. 호출 전 검사에서 모든 수가 확정 패배인 경우 첫 우월 조건을 만족한 수를 쓴다. 후속 검사에서 반박되지 않은 수의 무패를 보장하지 않는다. timeout은 양의 초 단위 응답 대기 한도다. 전체 수당 시한이나 MCTS 콜백 시간 제한은 호출자가 관리한다. 응답 시간이 초과되면 프로세스를 종료하고 예외를 낸다. 오류가 나면 해당 Gate를 닫고 오류와 원안을 기록한다. 콜백 재호출은 중복 계산이 될 수 있다. 실시간 기한은 보증하지 않는다.

| game | 행동 규약 |
|---|---|
| gomoku7 | 7×7, 네 돌 이상 연속, 행 우선 0–48 |
| hex5 | 5×5, 선공 위아래, 후공 좌우, 교환 규칙 없음 |
| gravity_connect4 | 7열×6행, 열 번호 0–6 |
| othello6 / othello8 | 행 우선, 강제 패스 36 또는 64 |

## 직접 프로토콜과 제거

실행 파일은 표준입력 한 줄에 게임과 공백으로 구분한 행동 이력을 받는다. 출력은 JSON 배열 [선수, 계산 노드, 엔진 ns, 구간표]다. 각 구간은 [행동, 하한, 상한]이며 현재 선수 기준 효용은 −1, 0, 1이다. 비트보드 계산량은 노드 수로 환산하지 않는다. 잘못된 게임, 기보, 종국에는 error 객체를 반환한다. 행 길이는 개행 포함 2048바이트 이하이며 초과하면 연결이 닫힌다.

~~~bash
printf 'gomoku7 22 0 23 7\nhex5 1 2\n' | bin/proto_gate
~~~

시스템 파일을 설치하지 않으며 모델 가중치를 변경하지 않는다. 이전 호출 경로로 복귀한 뒤 프로세스를 닫고 전용 압축 해제 폴더를 정리하면 된다. 전체 QUARTZ 운영 릴리스와 독립적으로 버전을 관리한다.
