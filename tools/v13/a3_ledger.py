"""Serial QUARTZ virtual-time graph replay and QZ173 request accounting.

The worker uses the actual reader on CPU. No barrier is installed in the clock
benchmark. Under injected faults only, late worker output may follow the move.
"""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time

from .alpha_runtime import ENV, FAMILY, check_file, probe, request
from .client_v13 import PersistentServerV13

COMPARE = (
    "chosen_idx",
    "observer_sha256",
    "evaluator_sha256",
    "root_value",
    "visit_probs",
    "blocks",
    "focus_blocks",
    "gpu_blocks",
    "late_dropped",
    "optional_skipped",
    "sims_total",
    "early_stopped",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def reconcile(resp, worker):
    """One serial move, zero or more correlated QZ173 transmissions."""
    fields = ("epoch", "seq", "hash", "deadline", "rows")

    def counts(row, names):
        require(
            all(type(row[k]) is int and row[k] >= 0 for k in names), "invalid counter"
        )

    counts(resp, ("blocks", "gpu_blocks", "late_dropped"))
    event = []
    plans = []
    for e in resp["a3"]:
        kind = e["kind"]
        if kind in ("block", "end"):
            event.append(e)
            continue
        if kind == "plan":
            n, m = e["requested"], e["miss"]
            require(type(n) is type(m) is int and 0 <= m <= n and n > 0, "counts")
            plans.append(
                dict(
                    total=n,
                    saved=n - m,
                    rows=m,
                    status="cache" if m == 0 else "missing",
                )
            )
        elif kind == "sent":
            counts(e, fields)
            require(plans and plans[-1]["status"] == "missing", "unexpected send")
            p = plans[-1]
            require(p["rows"] == e["rows"], "miss count")
            p.update(
                epoch=e["epoch"],
                seq=e["seq"],
                hash=e["hash"],
                deadline=e["deadline"],
                status="dropped",
            )
        else:
            require(
                type(e.get("seq")) is int
                and kind == "commit"
                and plans
                and plans[-1]["status"] == "dropped"
                and plans[-1]["seq"] == e["seq"],
                "unexpected commit",
            )
            plans[-1]["status"] = "committed"
    calls = [p for p in plans if p["rows"]]
    require(len(calls) == len(worker), "open or extra batch")
    require(
        len({(w["epoch"], w["seq"]) for w in worker}) == len(worker), "duplicate call"
    )
    for p, w in zip(calls, worker):
        counts(w, fields + ("evaluated", "done_ns"))
        require(
            p["status"] != "missing" and all(p[k] == w[k] for k in fields),
            "wire identity",
        )
        require(
            type(w["expired"]) is bool
            and w["evaluated"] == (0 if w["expired"] else p["rows"]),
            "dispatch",
        )
        if p["status"] == "dropped":
            require(
                p["deadline"] > 0 and (w["expired"] or w["done_ns"] >= p["deadline"]),
                "unexplained drop",
            )
            p["status"] = "expired" if w["expired"] else "late"
        else:
            require(
                not w["expired"]
                and (not p["deadline"] or w["done_ns"] < p["deadline"]),
                "expired commit",
            )
        require(
            type(w["payload"]) is str
            and len(w["payload"]) == 64
            and len(bytes.fromhex(w["payload"])) == 32,
            "payload hash",
        )
        p["payload"] = w["payload"]
        p["evaluated"] = w["evaluated"]
    c = Counter(p["status"] for p in plans)
    require(c["cache"] + c["committed"] == resp["gpu_blocks"], "logical")
    require(c["late"] + c["expired"] == resp["late_dropped"], "drops")
    c.update(
        moves=1,
        logical=resp["gpu_blocks"],
        sent=len(calls),
        blocks=resp["blocks"],
        requested=sum(p["total"] for p in plans),
        saved=sum(p["saved"] for p in plans),
        wire_rows=sum(p["rows"] for p in calls),
        evaluated=sum(w["evaluated"] for w in worker),
        committed_rows=sum(p["rows"] for p in calls if p["status"] == "committed"),
    )
    require(c["requested"] == c["saved"] + c["wire_rows"], "conservation")
    return dict(graph=event, ledger=plans, counts=dict(c))


def compare(a, b):
    for i, (x, y) in enumerate(zip(a["graph"], b["graph"], strict=True)):
        require(x == y, f"graph event {i} block {x['block']}")
    require(a["decision"] == b["decision"], "proposal or visits")
    require(a["ledger"] == b["ledger"], "transaction difference")


class Pauses:
    """Acknowledge each graph digest after suspending the Rust search thread."""

    def __init__(self, path):
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(path))
        self.server.listen(1)
        self.acks = []
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while True:
            conn, _ = self.server.accept()
            with conn:
                wire = conn.recv(36, socket.MSG_WAITALL)
                if not wire:
                    return
                block, sha = struct.unpack("<I32s", wire)
                time.sleep(0.001)
                self.acks.append((block, list(sha)))
                conn.sendall(sha)

    def close(self):
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(self.server.getsockname())
        self.thread.join(timeout=3)
        self.server.close()
        require(not self.thread.is_alive(), "pause cleanup")


def endpoint(stack, path, lane, shape, model, digest):
    import torch
    from . import worker_v13 as w
    from worker170 import LANE_ID, batch, _predict

    class CPU(torch.overrides.TorchFunctionMode):
        # model168.batch specifies the target device explicitly.
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if func is torch.as_tensor:
                kw = dict(kw, device="cpu")
            return func(*args, **kw)

    class Reader:
        lane_id, n, ch = LANE_ID[lane], len(shape["planes"]), 1
        fault, deadline = None, 0

        def delay(self, phase):
            if self.fault == phase and self.deadline:
                time.sleep(max(0, self.deadline - time.monotonic_ns()) / 1e9 + 0.005)

        @torch.inference_mode()
        def run_rows(self, rows, vectorized):
            with CPU():
                b = batch([dict(x, lane=lane) for x in rows])
            y = _predict(model, b).numpy()
            self.delay("late")
            return y, 0, 0

    class Traced(w.SocketGpuServerV13):
        def _try_extract_frame(self, st):
            f = super()._try_extract_frame(st)
            if f:
                cmd, key, epoch, seq, dl, items = w.parse_v13_request(
                    f[1], self.worker.lane_id, self.worker.n
                )
                if cmd != 2:
                    require(key == self.weights_key and epoch == st["epoch"], "wire")
                    self.rx.append(
                        dict(
                            epoch=epoch,
                            seq=seq,
                            hash=w.compute_input_order_hash(items),
                            deadline=dl,
                            rows=len(items),
                            payload=hashlib.sha256(f[1][w.V13_HDR_SIZE :]).hexdigest(),
                        )
                    )
                    self.worker.deadline = dl
                    self.worker.delay("expired")
            return f

        def _queue_send(self, peer, payload):
            if payload.startswith(w.V13_RESP_MAGIC):
                _, _, status, n, key, epoch, seq, h = struct.unpack_from(
                    w.V13_RESP_HDR_FMT, payload
                )
                row = self.rx[len(self.done)]
                require(
                    key == self.weights_key
                    and (epoch, seq, h) == (row["epoch"], row["seq"], row["hash"]),
                    "reply",
                )
                self.done.append(
                    dict(
                        row,
                        expired=bool(status & 2),
                        evaluated=n,
                        done_ns=time.monotonic_ns(),
                    )
                )
            return super()._queue_send(peer, payload)

    srv = stack.enter_context(
        closing(Traced(Reader(), str(path), int(digest[:16], 16), digest))
    )
    srv.done, srv.rx = [], []
    return srv


def exercise(binary, package, model, lane, arm):
    path, digest = check_file(package, "weights/OO.pt")
    obs, obs_sha = check_file(package, "weights/" + FAMILY[lane] + ".bin")
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        sock = tmp / "worker"
        env = dict(ENV)
        if arm == "resume":
            pauses = stack.enter_context(closing(Pauses(tmp / "barrier")))
            env["A3_PAUSE"] = str(tmp / "barrier")
        shape = probe(binary, lane)
        worker = endpoint(stack, sock, lane, shape, model, digest)
        engine = stack.enter_context(closing(PersistentServerV13(binary, env=env)))
        config = engine.send(
            dict(
                cmd="configure_prod",
                lane=lane,
                gpu_spec="bin_io_fast_unix:" + str(sock),
                observer_path=str(obs),
                evaluator_path=str(path),
                require_evaluator=True,
                clear_cache=True,
            )
        )["response"]
        require(
            config.get("configured")
            and config["observer_sha256"] == obs_sha
            and config["evaluator_sha256"] == digest,
            str(config),
        )
        outputs = []
        cases = (
            ["cold", "warm", "cold2", "warm2"]
            if arm != "faults"
            else ["expired", "retry", "late", "retry"]
        )
        for i, case in enumerate(cases):
            if i % 2 == 0:
                require(
                    engine.send(dict(cmd="configure_prod", clear_cache=True))[
                        "response"
                    ]["configured"],
                    "reset",
                )
            worker.worker.fault = case
            wall = case in ("expired", "late")
            moves = []
            if i >= 2 and arm != "faults":
                moves = ["e2e4"] if lane == "chess" else [shape["legal"][0]]
            req = request(lane, moves, False, "off", 720331 + i // 2, False)
            req.update(require_evaluator=True)
            if wall:
                req = request(lane, [], True, "off", req["seed"], False)
                req.update(budget_us=200000)
            floor = len(worker.done)
            count = len(pauses.acks) if arm == "resume" else 0
            z = engine.send(req)
            resp = z["response"]
            require(resp.get("evaluator_loaded"), str(resp))
            data = dict(
                lane=lane,
                arm=arm,
                case=case,
                request=req,
                request_id=z["seq"],
                decision={k: resp[k] for k in COMPARE},
            )
            if arm != "stock":
                sends = sum(e["kind"] == "sent" for e in resp["a3"])
                cutoff = time.monotonic() + 2
                while len(worker.done) < floor + sends and time.monotonic() < cutoff:
                    time.sleep(0.001)
                wire = worker.done[floor:]
                data.update(reconcile(resp, wire), wire=wire, events=resp["a3"])
                if not wall:
                    graph = data["graph"]
                    require(
                        graph
                        and graph[-1]["kind"] == "end"
                        and graph[-1]["block"] == resp["blocks"]
                        and [g["block"] for g in graph[:-1]]
                        == list(range(1, resp["blocks"] + 1))
                        and graph[-2]["sha"] == graph[-1]["sha"],
                        "endpoint",
                    )
                    if arm == "resume":
                        expected = [(x["block"], x["sha"]) for x in graph[:-1]]
                        require(
                            pauses.acks[count:] == expected and expected, "pause trace"
                        )
                        data["acks"] = len(expected)
                if wall:
                    require(data["counts"].get(case, 0) > 0, case)
                if case == "retry":
                    lost = next(
                        p
                        for p in outputs[-1]["ledger"]
                        if p["status"] in ("expired", "late")
                    )
                    require(
                        any(
                            p["status"] == "committed"
                            and p["hash"] == lost["hash"]
                            and p["payload"] == lost["payload"]
                            and p["epoch"] > lost["epoch"]
                            and p["rows"] == lost["rows"]
                            for p in data["ledger"]
                        ),
                        "missing retransmit",
                    )
            outputs.append(data)
        require(
            len(worker.rx)
            == len(worker.done)
            == len({(w["epoch"], w["seq"]) for w in worker.rx}),
            "open or duplicated frames",
        )
        return outputs


def audit_trace(path):
    """Rebuild paid work from raw paired events. Detect truncation or reordered joins."""
    groups = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [
        (lane, case) for lane in FAMILY for case in ("cold", "warm", "cold2", "warm2")
    ]
    require(len(groups) == len(expected) + 4, "incomplete witness")
    counts = dict(virtual_per_arm=Counter(), faults=Counter())
    for i, group in enumerate(groups):
        virtual = i < len(expected)
        if virtual:
            ref, x, y = group
            lane, case = expected[i]
            require(
                [d["arm"] for d in group] == ["stock", "continuous", "resume"], "arms"
            )
            require(
                x["request"] == y["request"] == ref["request"]
                and x["decision"] == ref["decision"],
                "unmatched",
            )
            compare(x, y)
            for side in (x, y):
                graph = side["graph"]
                require(
                    [g["kind"] for g in graph] == ["block"] * 4 + ["end"]
                    and [g["block"] for g in graph] == [1, 2, 3, 4, 4]
                    and graph[-1]["sha"] == graph[-2]["sha"]
                    and side["decision"]["blocks"]
                    == side["request"]["virtual_clock_blocks"]
                    == 4,
                    "graph sequence",
                )
                require(
                    all(g["nodes"] > 0 and len(bytes(g["sha"])) == 32 for g in graph),
                    "digest",
                )
            require(y["acks"] == 4, "pause count")
            counts["virtual_per_arm"].update(x["counts"])
            counts["virtual_per_arm"].update(acks=y["acks"])
        else:
            (x,) = group
            lane = "gomoku7"
            case = ["expired", "retry", "late", "retry"][i - len(expected)]
            require(x["arm"] == "faults", "fault arm")
            if case != "retry":
                require(
                    x["counts"].get(case, 0) == 1 and not x["graph"], "fault coverage"
                )
            else:
                lost = next(
                    p
                    for p in groups[i - 1][0]["ledger"]
                    if p["status"] in ("expired", "late")
                )
                require(
                    any(
                        p["status"] == "committed"
                        and p["epoch"] > lost["epoch"]
                        and p["payload"] == lost["payload"]
                        for p in x["ledger"]
                    ),
                    "no recovery",
                )
            counts["faults"].update(x["counts"])
        for item in group:
            require(
                (item["lane"], item["case"]) == (lane, case)
                and item["request"]["game"] == lane,
                "request label",
            )
            if item["arm"] != "stock":
                rebuilt = reconcile(
                    dict(item["decision"], a3=item["events"]), item["wire"]
                )
                require(
                    all(rebuilt[k] == item[k] for k in rebuilt),
                    "reconciliation mismatch",
                )
    return counts


def run(package, binary, dest):
    import torch
    from .models_v13 import ReaderV13
    from .alpha_reader import Inference

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path, digest = check_file(package, "weights/OO.pt")
    stock, stock_sha = check_file(package, "bin/mcts_demo")
    net = ReaderV13()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    model = Inference(net.eval())
    total = Counter()
    faults = Counter()
    with dest.open("x") as fp:
        for lane in FAMILY:
            print(lane, flush=True)
            plain = exercise(stock, package, model, lane, "stock")
            normal = exercise(binary, package, model, lane, "continuous")
            resumed = exercise(binary, package, model, lane, "resume")
            for ref, x, y in zip(plain, normal, resumed, strict=True):
                require(ref["decision"] == x["decision"], "instrumentation drift")
                compare(x, y)
                total.update(x["counts"])
                total.update(acks=y["acks"])
                print(json.dumps([ref, x, y], allow_nan=False), file=fp, flush=True)
        trials = exercise(binary, package, model, "gomoku7", "faults")
        for trial in trials:
            faults.update(trial["counts"])
            print(json.dumps([trial], allow_nan=False), file=fp)
    require(
        total["cache"] > 0 and faults["late"] > 0 and faults["expired"] > 0, "coverage"
    )
    require(
        audit_trace(dest) == dict(virtual_per_arm=total, faults=faults),
        "independent recount",
    )
    print(
        json.dumps(
            dict(
                virtual_per_arm=total,
                faults=faults,
                torch=torch.__version__,
                reader=digest,
                stock=stock_sha,
                instrumented=hashlib.sha256(binary.read_bytes()).hexdigest(),
                trace=hashlib.sha256(dest.read_bytes()).hexdigest(),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit", type=Path)
    cli.add_argument("package", type=Path, nargs="?")
    cli.add_argument("binary", type=Path, nargs="?")
    cli.add_argument("trace", type=Path, nargs="?")
    args = cli.parse_args()
    targets = (args.package, args.binary, args.trace)
    if args.audit and not any(targets):
        print(json.dumps(audit_trace(args.audit), sort_keys=True))
    elif all(targets) and not args.audit:
        run(*targets)
    else:
        cli.error("supply package binary trace, or --audit trace")
