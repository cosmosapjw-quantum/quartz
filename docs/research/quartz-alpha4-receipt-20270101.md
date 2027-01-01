# QUARTZ alpha.4 · 설치본의 CUDA 복구 및 통합 검증

2027-01-01 KST · [실행 및 결과](quartz-alpha4-20270101/README.md) · [배포 지문과 복귀](quartz-alpha4-20270101/DELIVERY.md) · [후속 계획](../superpowers/plans/quartz-v1.3-production-alpha4-20270101/PLAN_KO.md)

## GPU에서 늦은 작업을 버리는 비용

기존 [고장 주입 실험](quartz-alpha4-20270101/FAULT.md)과 별개로 공개 ZIP을 내려받아 설치한 디렉터리에서 RTX 3070 Ti, TR, 틱택토 빈 판, --guard --stream 조합을 시험했다. TR 가중치 SHA-256은 f1f75deead2010d4519c2ebd70ce9f412f1908bd350e44923dce1a0dfd9b20d3이다. 5회 연속 요청 중 두 번째만 실제 전송 뒤 수신을 12 ms 늦추고 TimeoutError를 발생시켰다. 이 주입은 늦은 작업의 폐기 경로를 검사한다. 운영체제나 GPU가 자연적으로 지연될 확률을 추정하지 않는다.

|요청|세션|클라이언트 측정 ms|선택 행동|처리|
|---:|---:|---:|---:|---|
|1|1|8.000106|0|무주입 초과, 합법 대체 수, 세션 폐기|
|2|2|15.215376|0|지연 주입, 합법 대체 수, 세션 폐기|
|3|3|6.661307|2|정상 채택|
|4|3|5.798984|5|정상 채택|
|5|3|5.442313|5|정상 채택|

두 번째 요청 구간에서 실제 GPU 평가 10행이 관찰됐다. 세 번째 요청은 새 프로세스에서 처리했다. 두 번째 응답을 내보낸 시점부터 세 번째 응답을 내보내기까지 **265.143287 ms**가 걸렸다. 여기에는 이전 세션의 폐기와 새 세션 준비가 포함된다. 최초 요청을 생성하고 최초 응답을 받을 때까지도 기동을 포함해 1,401.465609 ms가 걸렸다. 요청 내부의 시간만 측정하면 복구 비용을 누락한다. 고장 가드는 선택 기능이며 [324판](quartz-alpha4-20270101/REVIEW.md)에서는 사용하지 않았다. A5DEADLINE에서 새 스트림의 응답 간격을 따로 기록한다.

## 검증 범위

- 코드 및 DAG 커밋 f997110c64c3222e17114253ddbb8c6504f92a90, 트리 ec03a56b489f84b6a3dfc5bb7f949d548dc9abeb를 별도 체크아웃에서 확인했다. 현지 가상환경과 Rust 실행 파일을 연결하고 전체 Python 시험에서 GPU를 숨겼다. 157.00초에 2,038개 통과, 10개 건너뜀, 하위 시험 3개 통과였다. alpha.4 전용 시험은 별도 실행에서 117개가 통과했다.
- 142개 노드의 통합 검증은 통과했고 C08 진입은 차단됐다. 기본 모형을 바꾸지 않았다. 이 기록 작성 전 증분 187개로 빈 저장소에서 해당 커밋과 트리를 복구해 git fsck를 실행했다. alpha.4 단계 15개의 보존 파일 155개도 원자료와 대조했다.
- [독립 설치 검사](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53136672513)와 [변경분 검사 및 공개 Python 시험](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53136672500)은 [종전 전체 저장소 검사](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53136672558)와 분리한다. 후자의 Rust 시험은 통과했으나 Python 작업은 Ruff 단계에서 멈췄다. docs/research/quartz_origin139_priced_learning_20261203/audit139.py 147행의 구문 오류와 재정렬 대상 1,486개가 보고됐다. 해당 파일의 Git 객체는 alpha.3 종료 시점과 같은 0923ec8a580f08a171d184787257acd41ac29e94다. 과거 원본은 변경하지 않았다.

## 재현용 계측 코드

검증된 설치 디렉터리에서 아래 코드를 별도 파일에 저장해 CUDA 환경의 Python 3.12로 실행한다. PYTHONPATH를 비우고 CUBLAS_WORKSPACE_CONFIG=:4096:8을 적용했다. 시각, PID, 행동 및 무주입 기한 초과 여부는 재실행마다 달라질 수 있다. 실제 시도마다 전체 JSON을 보존한다.

~~~python
"""Start from the extracted Linux bundle with CUDA and trusted weights."""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import monotonic_ns, sleep
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from tools.v13 import a4_runtime as cli, a4_fault as fault
from tools.v13.a3_worker import Captured
import torch

assert torch.cuda.is_available() and Path.cwd() == cli.ROOT
manifest = json.loads(Path("manifest.json").read_text())
assert manifest["version"] == "1.3.0-alpha.4"
frames = []
connections = []
accepted = []
issued = []
dispatch = fault._exchange
run = Captured.run_rows
connect = cli.connect


def metered(self, rows, *args, **kwargs):
    result = run(self, rows, *args, **kwargs)
    frames.append([monotonic_ns(), len(rows)])
    return result


def logged(*args):
    start = monotonic_ns()
    s = connect(*args)
    connections.append(dict(pid=s.proc.pid, start=start, ready=monotonic_ns()))
    return s


def inject(client, wire, cutoff):
    # Delay receiving an actual answer once. The service still receives the request.
    if len(accepted) == 1:
        client._write_all_deadline(wire, cutoff)
        sleep(0.012)
        raise TimeoutError("test: late delivery")
    return dispatch(client, wire, cutoff)


class Sink(io.StringIO):
    def write(self, s):
        if s.strip():
            r = json.loads(s)
            t = monotonic_ns()
            if "error" in r:
                raise RuntimeError(r)
            assert r["action"] in range(9)
            if r["response"] is not None:
                assert r["response"]["evaluator_sha256"] == manifest["models"]["TR"]
            accepted.append(
                dict(
                    pid=connections[-1]["pid"],
                    elapsed_ns=t - issued[-1],
                    returned_ns=t,
                    **{
                        k: r[k]
                        for k in [
                            "action",
                            "reason",
                            "fallback",
                            "restart",
                            "submitted",
                            "client_ns",
                            "overdue",
                        ]
                    },
                )
            )
        return len(s)


def lines():
    for _ in range(5):
        issued.append(monotonic_ns())
        yield "[]\n"


args = ["a4_runtime", "--guard", "--stream", "--game", "tictactoe", "--model", "TR"]
with (
    patch.object(sys, "argv", args),
    patch.object(sys, "stdin", lines()),
    patch.object(fault, "_exchange", inject),
    patch.object(cli, "connect", logged),
    patch.object(Captured, "run_rows", metered),
    redirect_stdout(Sink()),
):
    cli.main()
assert len(accepted) == 5
bad = accepted[1]
assert (
    bad["reason"] == "timeout"
    and bad["restart"]
    and bad["fallback"]
    and bad["submitted"]
)
assert all(x["pid"] != bad["pid"] for x in accepted[2:])
n = sum(v for t, v in frames if issued[1] <= t <= bad["returned_ns"])
out = dict(
    sha=manifest["models"]["TR"],
    gpu=torch.cuda.get_device_name(),
    connections=connections,
    replies=accepted,
    frames=frames,
    rows_during_delayed_request=n,
    next_reply_ns=accepted[2]["returned_ns"] - bad["returned_ns"],
)
print(json.dumps(out))
~~~
