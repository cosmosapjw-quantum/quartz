# K02 · 탐색 평가, CPU 대체 계산과 실제 추론의 분리

[규약](LEDGER_PROTOCOL.md) · [원장 집계](LEDGER.json) · [재시작](LEDGER_BOUNDARY.json) · [신규 대국](ARENA.md) · [Rust 계측 패치](../../../tools/v13/proto_ledger.patch) · [실행기](../../../tools/v13/proto_ledger.py) · [검산](../../../tools/v13/proto_ledger_audit.py)

## 계수의 의미

[원래 P2 규약](../quartz_p2_native_20261201/PREREG_HELDOUT.json)의 A1은 신경망 캐시를 끈다. 기존 대국에서 evaluator_calls와 CPU FP32 전방 행이 같은지 확인했다. Q는 트리 반복 중 evaluator를 직접 전달하므로 MctsEngine의 CountingEvaluator를 거치지 않는 요청이 있다. 또한 모델 선인출이 탐색 평가와 독립적으로 일어난다. 이 때문에 기존 Q 원장의 ec는 실제 행을 재는 데만 썼다.

동결된 cfc44f48의 복사본에서 CacheBackedEval이 받은 총 요청 T를 계측했다. 신경망 캐시 적중 H, ShortRollout 실행 F, 종국 직접 반환 E에 대해 T=H+F+E다. 별도로 선인출 요청 P는 해당 배치에서 절약된 캐시 조회 수와 실제 전송 행 N의 합과 일치해야 한다. Rust 배치열, 소켓 기록, PyTorch 입력을 행별 개수로 맞췄다. 여기서는 패딩이 없어 슬롯 수가 N과 같다. 각 착수에서 캐시를 초기화하고 엔진의 전체 키가 같은 선인출 행을 트리 적중 시점에 표시했다. 표시된 행 U와 잔여 N−U를 구분했다. 잔여 행도 제어기에서 유용할 수 있으므로 삭제할 수 있다는 결론은 없다.

VETO·REPLICA·K04 총 424판의 4,072수를 원장에 연결했다. 그중 Q에서 생략되지 않은 1,044수 모두 동일 상태·시드에서 원래 RC와 계측본을 따로 실행했다. 원안, 모의 수, 방문분포, 루트 값, 실제 행, 배치열이 일치했다. 보존 기보의 원안과 비용을 전부 대조했고 GQ4에는 원 방문분포도 남아 있어 재검산했다. A1 비용은 실제 대국의 원본 기록을 썼다. 계측 바이너리는 직렬 가상 시계 전용이며 시간 측정이나 배포에 사용하지 않는다.

## 비용 결과

개시의 두 좌석을 함께 4,000회 복원 표집했다. 모든 수를 분모로 삼아 각각 수당 계수를 A1 수당 evaluator_calls로 나눴다. 표는 점추정 / 단측 95% 상한이다. T는 CPU 대체 계산도 한 건으로 센다. 사후 민감도 비교로 T+N−U는 트리가 쓰지 않은 선인출까지, T+N은 사용한 선인출까지 중복 청구한다. 이 둘은 시간 단위 비용이 아니다.

| 개시와 후보 | 트리 T | 실제 행 N | T+N−U | T+N |
|---|---:|---:|---:|---:|
| VETO GQ4 | .4270 / .4601 | .1797 / .1960 | .5198 / .5557 | .6067 / .6486 |
| REPLICA GQ4 | .4818 / .5137 | .1867 / .2023 | .5762 / .6144 | .6685 / .7119 |
| K04 GQ4 | .3877 / .4221 | .1839 / .1986 | .4759 / .5143 | .5716 / .6176 |
| K04 GQ | .4682 / .5110 | .2187 / .2365 | .5756 / .6234 | .6868 / .7443 |

K04 GQ4의 505수에서 증명 생략 267수와 실제 탐색 238수를 확인했다. T=10,342이고 바깥 계수는 238이다. 캐시 적중 2,554회와 CPU 대체 7,788회가 합계와 맞는다. 627배치 4,906행 중 트리에서 적중한 행은 2,554개, 잔여는 2,352개다. A1은 487수 25,724행이다. 원래 표집의 승점 하한은 .6146이다. 10,000회 별도 표집과 비용 상한이 약간 다른 이유는 표집 방법과 시드가 다르기 때문이다. 개발 표본에서의 계수 분리를 확인했으며 기존 독립 확인 결과로 사용하지 않는다.

## 재시작과 예산 경계

[별도 실행기](../../../tools/v13/proto_ledger_boundary.py)로 K04에서 중복 없는 17개 상태의 두 서버를 새로 시작해 정순과 역순에서 가상 상한 1·2·3·4·10블록을 시험했다. 원본과 계측본의 170개 대조가 일치했다. 1·2블록은 모두 16·32회였다. 3·4·10블록에서는 같은 13건이 각각 48·64·160회, 다른 4건이 40·56·152회였다. 3→10블록에서 두 집단 모두 112회 늘었고 전방 행 총수는 각각 269행이었다. 블록 상한과 실제 모의 수를 구분해야 한다. 이 대조에서 트리 내부 전체 상태의 바이트 일치나 일시중단 후 이어쓰기의 동치는 조사하지 않았다.

## 재현

원본 작업 디렉터리에서 별도 소스 사본으로 빌드한다. 아래 명령은 기존 워크스테이션의 자산과 새 비어 있는 외장 경로를 사용한다. 저장소 내 패치와 실행기만으로는 체크포인트나 기보 원자료가 복원되지 않는다.

~~~bash
source "$HOME/quantum/research/quartz_v13_dev_run_20261230/proto01/env.sh"
source "$E/arena/env.sh"
export B2=$(mktemp -d "$B2/ledger-repro.XXXXXXXX")
mkdir "$B2/proto_ledger" "$B2/data"
git archive cfc44f482d289cf658dd95fa85b8377ccb7c77d9 -- Cargo.toml Cargo.lock rust-toolchain.toml src | tar -xf - -C "$B2/proto_ledger"
(cd "$B2/proto_ledger" && git apply "$U/tools/v13/proto_ledger.patch" && "$X" resource run qr-ledger-build --cores 2 --ram-mib 3100 --vram-mib 0 --wait-s 180 -- cargo build -j 2 --offline --release --locked --bin mcts_demo)
for k in veto replica k04
do
  "$X" resource run "qr-ledger-$k" --cores 2 --ram-mib 3100 --vram-mib 0 --wait-s 180 -- "$P" -B -m tools.v13.proto_ledger "$k" "$B2/data"
done
"$P" -B -m tools.v13.proto_ledger_audit "$B2/data"
"$X" resource run qr-ledger-boundary --cores 2 --ram-mib 3100 --vram-mib 0 --wait-s 180 -- "$P" -B -m tools.v13.proto_ledger_boundary "$B2/data"
~~~
