# A4FAULT · 8 ms 직렬 요청의 오류 격리와 재시작

[코드](../../../tools/v13/a4_fault.py) · [검사](../../../tests/test_v13_a4_fault.py) · [측정 요청과 세대별 비용](FAULT.json)

## 계약과 검증 범위

전용 Rust 프로세스 하나에 동시에 하나의 착수 요청만 보낸다. CPU 규칙 전용 세션이 합법 수와 표현을 구한다. 호출자는 현재 국면에서 이미 계산한 대체 수를 지정할 수 있다. 없으면 가장 작은 합법 인덱스를 사용한다. 합법 집합이 없거나 규칙 조회 자체가 실패하면 수를 만들지 않는다. 대체 수에 대한 기력 또는 미니맥스 보장은 없다.

시간 기준은 단조 시계다. 8 ms에서 기존 클라이언트의 select 최소 대기 단위인 100 μs를 남기고 대기를 중단한다. 입력은 비차단 방식으로 보낸다. QZ173의 내부 세대·호출 번호 검사는 Rust가 맡는다. 바깥쪽 JSON에는 별도 세대 필드가 없어 응답이 불확실해진 세션은 재사용할 수 없다. 오류·시간 초과·남은 출력·잘못된 착수·평가기 불일치가 있으면 해당 프로세스를 폐기하고 원 응답을 null로 남긴다. 다시 보내거나 방문분포를 합성하지 않는다. 종료 대기와 다음 프로세스 준비는 그 결정 바깥에서 수행한다.

호출자는 응답의 restart가 참이면 현재 세션과 전용 워커를 닫고 새로 준비해야 한다. 계산한 시간이 8 ms를 초과할 수 있다. 특히 Linux 스케줄러의 재개 지연, 합법 수 준비, 응답 파싱과 프로세스 정리는 실시간 보장 대상이 아니다. 이 방식은 단일 소유자가 동기적으로 사용하는 경우만 시험했다.

## 실제 고장 주입

alpha.3의 Rust 실행 파일과 기존 OO를 CPU 단일 스레드로 실행했다. 서버와 워커는 실제 Unix QZ173을 사용했다. 게임별 규칙 조회를 9환경에서 확인했다. 고장은 오목 7의 시작 국면, 관측기 stat, 증명 끔, 공통 시드 8124517에서만 주입했다. 매번 한 가상 블록으로 예열한 뒤 Rust 캐시를 비웠다. CPU 하나에 낮은 우선순위를 적용한 공유 환경이다. 본 대국과 분리했다.

세대마다 Rust와 소켓 워커를 다시 만들었다. 첫 프레임의 평가 전 16 ms 지연, 평가 후 전송 직전 16 ms 지연, 소켓 단절, 직전 호출 번호, 직전 연결 세대, Rust 프로세스 종료를 순서대로 두 번씩 주입했다. 각 고장 뒤 정상 요청 하나를 새 세대에서 실행했다. 아래 시간은 규칙 조회 직전부터 결정 반환 직후까지다.

|처리군|요청|신경 응답 채택|합법 대체|물리 평가 행|채택한 논리 블록|8 ms 초과|중앙값 ms|최대 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|고장|12|0|12|10|0|6|7.824|14.485|
|새 세대 정상 요청|12|4|8|12|4|6|8.067|9.213|

고장 12회 모두 직전 요청의 결과를 거부했다. 두 종류의 상관키 오류 4건이 모두 검출됐다. 물리적으로 평가된 22행 가운데 폐기한 요청의 18행도 계산 원장에 남겼다. 세대와 연결 번호, 호출 번호를 묶은 22개 키에 중복이 없었다. 원 응답을 잃은 경우 Rust 내부의 실제 반영량은 미상이므로 logical은 null이다. 채택된 의사결정에 기여한 논리 블록만 0으로 센다. 새로 만든 정상 세대의 8회도 지연이나 통신 제한으로 대체 수를 반환했다.

추가로 워커를 별도 Python 프로세스에서 실행한 뒤 예열·캐시 초기화 직후 종료하고 새 워커 및 Rust 프로세스로 재시작했다. 첫 요청은 5.155 ms 만에 대체 수를 반환했다. 새 프로세스에서 한 가상 블록의 신경 평가를 완료했지만 실시간 요청은 26.934 ms 뒤 타임아웃으로 폐기했다. 이 별도 실험은 규칙 조회를 먼저 해 두었다. 두 번째 워커 추적은 예열을 포함한 시점별 관측이다. 미완료 물리 작업을 0으로 간주하지 않고 위 표에 합산하지 않는다.

**판정** — 오류가 포함된 행동을 차단하고 합법 수를 유지하는 기능은 확인했다. 공유 호스트의 마감 준수와 재시작 직후의 신경 응답 가용성은 미해결이다. 지연 판을 정상 승점으로 재분류하지 않는다.

## 재현

저장소 루트에서 아래를 실행하면 22개 테스트가 합법 수, 지연, 오류, 재사용 거부, 세대별 실제 측정의 원장 재구성을 확인한다. 로컬 fault 증분 백업에는 원본 실험 스크립트와 stdout, 원자료가 있다. 원본 주입 프로그램은 아래에 보존한다. 매 실행의 PID와 측정 시간은 달라진다.

~~~bash
venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_v13_a4_fault.py
export V3=/path/to/alpha03
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# $V3/install 아래에는 alpha.3 배포본 한 개가 풀려 있어야 한다.
nice -n 8 taskset -c 20 venv/bin/python -B /path/to/inject.py attempt1
nice -n 8 taskset -c 23 venv/bin/python -B /path/to/worker_restart.py
~~~

<details>
<summary>inject.py</summary>

~~~python
from pathlib import Path
from contextlib import ExitStack, closing
from collections import Counter
import json, os, struct, hashlib, time, tempfile, sys
from tools.v13 import a4_fault as a, a3_ledger as l, worker_v13 as w
from tools.v13.models_v13 import ReaderV13
from tools.v13.alpha_reader import Inference
from tools.v13.alpha_runtime import request, probe, check_file, ENV, FAMILY
from tools.v13.client_v13 import PersistentServerV13, ServerProtocolError
import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
dest = Path(__file__).parent
pkg = next(Path(os.environ["V3"]).glob("install/*/bin/mcts_demo")).parents[1]
binary, bid = check_file(pkg, "bin/mcts_demo")
path, mid = check_file(pkg, "weights/OO.pt")
net = ReaderV13()
net.load_state_dict(
    torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
)
model = Inference(net.eval())
lane = "gomoku7"
shape = probe(binary, lane)
req = request(lane, [], True, "off", 8124517, False)


def one(index, mode, tmp, rules):
    with ExitStack() as stack:
        sock = tmp / "probe"
        server = l.endpoint(stack, sock, lane, shape, model, mid)
        client = stack.enter_context(closing(PersistentServerV13(binary, env=ENV)))
        cfg = client.send(
            dict(
                cmd="configure_prod",
                lane=lane,
                gpu_spec="bin_io_fast_unix:" + str(sock),
                observer_path="stat",
                evaluator_path=str(path),
                require_evaluator=True,
                clear_cache=True,
            )
        )["response"]
        assert cfg.get("configured") and cfg["evaluator_sha256"] == mid, cfg
        # One virtual block to warm reader and socket, then clear Rust caches.
        warm = request(lane, [], False, "off", 8124517, False)
        warm.update(require_evaluator=True, virtual_clock_blocks=1)
        assert client.send(warm)["response"]["evaluator_loaded"]
        assert client.send(dict(cmd="configure_prod", clear_cache=True))["response"][
            "configured"
        ]
        rx0, tx0 = len(server.rx), len(server.done)
        flush = server._flush_peer_tx
        extract = server._try_extract_frame
        injected = []

        def alter(peer):
            tx = server._peers[peer]["tx"]
            if (
                not injected
                and tx.startswith(w.V13_RESP_MAGIC)
                and mode in ("late", "drop", "epoch", "seq")
            ):
                injected.append(mode)
                if mode == "late":
                    time.sleep(0.016)
                if mode == "drop":
                    server._drop_peer(peer)
                    return
                if mode in ("epoch", "seq"):
                    off = 24 if mode == "epoch" else 32
                    old = struct.unpack_from("<Q", tx, off)[0]
                    struct.pack_into("<Q", tx, off, old - 1)
            flush(peer)

        def extract_slow(st):
            frame = extract(st)
            if frame and mode == "before" and not injected:
                injected.append(mode)
                time.sleep(0.016)
            return frame

        server._flush_peer_tx = alter
        server._try_extract_frame = extract_slow
        if mode == "exit":
            injected.append(mode)
            client.proc.kill()
            client.proc.wait(timeout=2)
        start = time.monotonic_ns()
        legal = rules.read(lane, [])
        t = time.monotonic_ns()
        res = a.guarded(client, req, legal, started_ns=start, expected_evaluator=mid)
        observed = time.monotonic_ns() - start
        assert res["action"] in legal and res["move_str"] == legal[res["action"]]
        if res["restart"]:
            try:
                a.guarded(client, req, legal)
            except ServerProtocolError:
                pass
            else:
                raise AssertionError("accepted stale service")
        r = res.pop("response")
        res["accepted"] = r is not None
        started = client.proc.pid
    rx = server.rx[rx0:]
    tx = server.done[tx0:]
    assert len(rx) == len(tx)
    assert len({(z["epoch"], z["seq"]) for z in rx}) == len(rx)
    assert all(
        all(zz[k] == v for k, v in z.items()) for z, zz in zip(rx, tx, strict=True)
    )
    return dict(
        generation=index,
        mode=mode,
        injections=injected,
        probe_ns=t - start,
        observed_ns=observed,
        result=res,
        logical=r["gpu_blocks"] if r else None,
        rx=rx,
        tx=tx,
        pid=started,
    )


with tempfile.TemporaryDirectory() as tmp, a.LegalProbe(binary) as rules:
    for k in FAMILY:
        m = ["e2e4"] if k == "chess" else []
        row = rules.read(k, m)
        assert row
    records = []
    for mode in ("before", "late", "drop", "seq", "epoch", "exit") * 2:
        for case in (mode, "fresh"):
            r = one(len(records) + 1, case, Path(tmp), rules)
            records.append(r)
            print(
                r["generation"],
                case,
                r["injections"],
                r["result"]["reason"],
                r["observed_ns"],
                len(r["rx"]),
                r["logical"],
                flush=True,
            )
out = dest / (sys.argv[1] + ".json")
out.write_text(json.dumps(records, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


inj = [r for r in records if r["mode"] != "fresh"]
fresh = [r for r in records if r["mode"] == "fresh"]
assert all(
    r["injections"] == [r["mode"]]
    and r["result"]["fallback"]
    and r["result"]["restart"]
    and not r["result"]["accepted"]
    for r in inj
)


def aggregate(group):
    return dict(
        n=len(group),
        accepted=sum(r["result"]["accepted"] for r in group),
        reasons=Counter(r["result"]["reason"] or "ok" for r in group),
        physical_rows=sum(x["evaluated"] for r in group for x in r["tx"]),
        observed_ns=[r["observed_ns"] for r in group],
        late=sum(r["observed_ns"] > 8000000 for r in group),
    )


report = dict(
    scope="development_only",
    eligible_for_confirmation=False,
    eligible_for_release=False,
    source=sha(a.__file__),
    trace=sha(out),
    injector=sha(__file__),
    engine=bid,
    reader=mid,
    device="cpu",
    faults=aggregate(inj),
    recovery=aggregate(fresh),
    probe_lanes=list(FAMILY),
    budget_us=req["budget_us"],
)
print(report)
(dest / (sys.argv[1] + "-summary.json")).write_text(json.dumps(report, indent=2) + "\n")
~~~

</details>

<details>
<summary>worker_restart.py</summary>

~~~python
from pathlib import Path
from contextlib import ExitStack, closing
import json, os, time, tempfile, sys, subprocess
from tools.v13 import a4_fault as a
from tools.v13.alpha_runtime import request, probe, check_file, ENV
from tools.v13.client_v13 import PersistentServerV13

pkg = next(Path(os.environ["V3"]).glob("install/*/bin/mcts_demo")).parents[1]
binary, bid = check_file(pkg, "bin/mcts_demo")
path, mid = check_file(pkg, "weights/OO.pt")
lane = "gomoku7"
if len(sys.argv) > 1:
    import torch
    from tools.v13 import a3_ledger as l
    from tools.v13.models_v13 import ReaderV13
    from tools.v13.alpha_reader import Inference

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = ReaderV13()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    model = Inference(net.eval())
    with ExitStack() as stack:
        server = l.endpoint(
            stack, Path(sys.argv[1]), lane, probe(binary, lane), model, mid
        )
        print("ready", flush=True)
        for cmd in sys.stdin:
            if cmd.strip() == "done":
                break
            print(json.dumps(server.done), flush=True)
    sys.exit(0)
with tempfile.TemporaryDirectory() as tmp, a.LegalProbe(binary) as rules:
    sock = Path(tmp) / "worker"
    legal = rules.read(lane, [])
    q = request(lane, [], True, "off", 8124517, False)
    records = []
    for gen in (1, 2):
        with subprocess.Popen(
            [sys.executable, "-B", __file__, str(sock)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as worker:
            assert worker.stdout.readline().strip() == "ready"
            with closing(PersistentServerV13(binary, env=ENV)) as client:
                cfg = client.send(
                    dict(
                        cmd="configure_prod",
                        lane=lane,
                        gpu_spec="bin_io_fast_unix:" + str(sock),
                        observer_path="stat",
                        evaluator_path=str(path),
                        require_evaluator=True,
                        clear_cache=True,
                    )
                )["response"]
                assert cfg.get("configured") and cfg["evaluator_sha256"] == mid
                warm = request(lane, [], False, "off", 8124517, False)
                warm.update(require_evaluator=True, virtual_clock_blocks=1)
                r = client.send(warm)["response"]
                assert r["evaluator_loaded"] and r["evaluator_sha256"] == mid
                assert client.send(dict(cmd="configure_prod", clear_cache=True))[
                    "response"
                ]["configured"]
                if gen == 1:
                    worker.kill()
                    assert worker.wait(timeout=4) == -9
                start = time.monotonic_ns()
                res = a.guarded(
                    client, q, legal, started_ns=start, expected_evaluator=mid
                )
                wall = time.monotonic_ns() - start
                assert res["action"] in legal
                if gen == 1:
                    assert (
                        res["fallback"] and res["restart"] and res["response"] is None
                    )
                else:
                    print("trace", file=worker.stdin, flush=True)
                    trace = json.loads(worker.stdout.readline())
                    assert trace and len(trace) == len(
                        {(r["epoch"], r["seq"]) for r in trace}
                    )
                    print("done", file=worker.stdin, flush=True)
                r = res.pop("response")
                records.append(
                    dict(
                        generation=gen,
                        worker=worker.pid,
                        engine=client.proc.pid,
                        warmup=True,
                        wall_ns=wall,
                        result=res,
                        logical=r["gpu_blocks"] if r else None,
                        trace=trace if gen == 2 else None,
                    )
                )
                print(gen, worker.pid, res, flush=True)
    assert len(set(r["worker"] for r in records)) == 2
    Path(__file__).with_name("worker_restart.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
~~~

</details>
