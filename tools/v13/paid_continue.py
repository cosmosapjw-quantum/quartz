"""Execute pre-counted forward quotas on the retained tree, then check against replay."""

from contextlib import ExitStack, closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque, Counter
import json
import os
import socket
import sys
import tempfile
import time
from . import paid_product as a
from .paid_product import r, c, j, v, require, digest, DEV
from .paid_leaf import t, d, Trace, prev

N = 1102
MODES = ("uncertainty", "reentry_product")


class Controller:
    def __init__(self, mode, n):
        require(mode in MODES and n > 0 and not n % 2, "mode or horizon")
        self.mode, self.n, self.i, self.b = mode, n, 0, n // 2
        self.due = deque()
        self.pending = None
        cal = c.calibration()
        self.bank = v.Gain()
        for x in cal:
            self.bank.release(v.features(x), v.changed(x), v.delta(x))
        self.cut = j.opportunity([self.score(x)[0] for x in cal], n)

    def score(self, x):
        u = c.uncertainty(x["short"])
        if self.mode == "uncertainty":
            return u, None
        prob = self.bank.forecast(v.features(x))
        return u * float(self.bank.w @ prob), prob

    def request(self, x):
        require(
            self.i <= self.n
            and self.pending is None
            and set(x) == {"moves", "legal", "short"},
            "sequence",
        )
        while self.due and self.due[0][0] <= self.i:
            _, p, y = self.due.popleft()
            self.bank.update(p, y)
        s, prob = self.score(x)
        buy = self.i < self.n and j.buy(self.n - self.i, self.b, s, self.cut)
        self.pending = (x, prob, buy)
        return dict(i=self.i, b=self.b, buy=bool(buy), score=s, observed=self.bank.n)

    def finish(self, action):
        x, p, buy = self.pending
        base = x["short"]["chosen_idx"]
        require(action in x["legal"] and (buy or action == base), "unpaid change")
        if buy:
            self.b -= 1
            if p is not None:
                self.due.append((2 * (self.i // 2 + 2), p, action != base))
        self.i += 1
        self.pending = None


def play(sess, k, x, pool, sock, ctrl):
    srv, gs = sess.rc_srv, sess.rc_gs
    sess._reset_game(srv)
    req = d.request(k, x["moves"], d.A, x["seed"], True, "virtual")
    job = pool.submit(t.measure, srv, gs, req)
    client = prev.wait_channel(sock, job)
    prefix = ticket = None
    dt = 0
    if client is not None:
        with client:
            client.settimeout(4)
            with client.makefile("rb") as f:
                prefix = json.loads(f.readline(65536))
            require(
                set(prefix) == set(t.FIELDS) | {"seed"}
                and prefix["seed"] == x["seed"]
                and prefix["sims_total"] == 48
                and prefix["chosen_idx"] in x["legal"],
                "short",
            )
            start = time.perf_counter_ns()
            ticket = ctrl.request(
                dict(
                    short={q: prefix[q] for q in a.FIELDS},
                    moves=x["moves"],
                    legal=x["legal"],
                )
            )
            dt = time.perf_counter_ns() - start
            client.sendall(b"1" if ticket["buy"] else b"0")
    got = job.result()
    z = got["response"]
    require(
        z["evaluator_sha256"] == sess.ckpt_sha
        and z["observer_sha256"] == sess.obs_sha
        and z["clock"] == "virtual"
        and z["controller_mode"] == d.A
        and z["gpu_blocks"] == 1
        and z["chosen_idx"] in x["legal"],
        "origin",
    )
    require(
        z["sims_total"] == (16 if ticket is None else (160 if ticket["buy"] else 48)),
        "duration",
    )
    if ticket is not None:
        ctrl.finish(z["chosen_idx"])
    return dict(
        prefix=prefix,
        ticket=ticket,
        decision_ns=dt,
        actual={f: z[f] for f in t.FIELDS},
        keys=gs.worker.extra["keys"],
        work=got["work"],
        rtt=got["rtt_ns"],
    )


def inputs():
    require(digest(r.PANEL) == r.PIN, "fresh panel")
    lanes = {k: [] for k in c.LANES}
    for x in map(json.loads, r.PANEL.read_text().splitlines()):
        k = x["lane"]
        i = len(lanes[k])
        lanes[k].append(
            dict(
                i=i,
                seed=5401000 + 1000 * c.LANES.index(k) + i,
                moves=x["moves"],
                legal=x["legal"],
            )
        )
    for i in range(256):
        for k in c.LANES:
            yield k, lanes[k][i]


def run(dest):
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    root = r.p.ROOT / "continue"
    exe = Path(os.environ["B2"]) / "continue/target/release/mcts_demo"
    base = Path(os.environ["BIN"])
    require(
        digest(exe) == (root / "build.sha").read_text().split()[0]
        and digest(base) == r.p.BASE,
        "build",
    )
    inv = d.load_assets()
    dest.mkdir()
    out = dict(
        **DEV,
        device=torch.cuda.get_device_name(),
        source=digest(Path(__file__)),
        binary=digest(exe),
        baseline=r.p.BASE,
        panel=r.PIN,
        models={},
    )
    for m in c.MODELS:
        cp = d.MODELS[m]
        shared = load_checkpoint_file(d.ASSETS / "models" / cp)
        log = dest / (m + ".jsonl")
        with (
            tempfile.TemporaryDirectory() as td,
            socket.socket(socket.AF_UNIX) as sock,
            ThreadPoolExecutor(1) as pool,
            ExitStack() as stack,
            log.open("x") as f,
        ):
            path = str(Path(td) / "quota")
            prev.o.bind_serial(sock, path)
            sessions = {}
            for k in c.LANES:
                obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
                sess = stack.enter_context(
                    closing(
                        PairedArenaSession(
                            lane=k,
                            rc_bin=exe,
                            ref_bin=base,
                            ref_protocol="v13",
                            ckpt_path=d.ASSETS / "models" / cp,
                            obs_path=d.ASSETS / "observers" / obs,
                            shared_model=shared,
                            warmup_requests=0,
                            rc_env={"QUARTZ_TREE_PROBE": path},
                        )
                    )
                )
                require(
                    sess.ckpt_sha == inv["models"][cp]
                    and sess.obs_sha == inv["observers"][obs],
                    "weights",
                )
                sess.rc_gs.worker = Trace(sess.rc_gs.worker)
                sessions[k] = sess
            ctrl = {mode: Controller(mode, N) for mode in MODES}
            for ix, (k, x) in enumerate(inputs()):
                rows = {
                    s: play(sessions[k], k, x, pool, sock, ctrl[s])
                    for s in (MODES if ix % 2 else MODES[::-1])
                }
                t.log(f, dict(k=k, i=x["i"], rows=rows))
            require(
                all(x.i == N + 1 and x.b == 0 for x in ctrl.values()),
                "opportunity count",
            )
        out["models"][m] = dict(raw=digest(log), checkpoint=inv["models"][cp])
        print(m, flush=True)
        del sessions, shared, sess
    out["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "manifest.json").write_text(json.dumps(out, indent=2) + "\n")


def audit(dest):
    meta = json.loads((dest / "manifest.json").read_text())
    orig = r.p.ROOT / "replica"
    path = r.PROTOCOL.with_name("PRODUCT.json")
    ref = json.loads(path.read_text())
    require(
        meta["source"] == digest(Path(__file__))
        and meta["panel"] == r.PIN
        and ref["meta"]["binary"] == meta["baseline"],
        "source",
    )
    output = dict(**DEV, meta=meta, product=digest(path), results={})
    for m in c.MODELS:
        log = dest / (m + ".jsonl")
        targets = ref["results"][m]
        require(
            digest(log) == meta["models"][m]["raw"]
            and meta["models"][m]["checkpoint"]
            == ref["meta"]["models"][m]["checkpoint"],
            "logs",
        )
        records = {}
        for k in c.LANES:
            fn = orig / "records" / (m + "-" + k + ".jsonl")
            require(
                digest(fn) == ref["meta"]["models"][m]["lanes"][k]["raw"], "endpoints"
            )
            records[k] = list(map(json.loads, fn.read_text().splitlines()))
        data = {s: Counter() for s in MODES}
        for (k, x), row in zip(
            inputs(), map(json.loads, log.read_text().splitlines()), strict=True
        ):
            require(row["k"] == k and row["i"] == x["i"], "order")
            pair = records[k][row["i"]]
            for s, z in row["rows"].items():
                counts = data[s]
                tx = z["ticket"]
                mask = targets["orders"]["forward"][s]["mask"] + "0"
                paid = bool(tx and tx["buy"])
                if tx:
                    i = counts["tickets"]
                    require(
                        i == tx["i"]
                        and int(mask[i]) == paid
                        and t.same(z["prefix"], pair["short"]["actual"]),
                        "prefix or decision",
                    )
                    counts.update(
                        tickets=1, buys=int(paid), decision_ns=z["decision_ns"]
                    )
                got = pair["long" if paid else "short"]
                require(
                    got["actual"] == z["actual"]
                    and got["keys"] == z["keys"]
                    and got["work"] == z["work"],
                    "response",
                )
                counts.update(
                    calls=1,
                    rows=z["work"]["real_rows"],
                    slots=z["work"]["slots"],
                    sims=z["actual"]["sims_total"],
                    rtt=z["rtt"],
                )
        for s, z in data.items():
            require(
                z["tickets"] == N + 1
                and z["buys"] == N // 2
                and all(z[k] == v0 for k, v0 in targets["work"].items()),
                "work",
            )
            z["regret"] = targets["orders"]["forward"][s]["loss"]
        output["results"][m] = data
    return output


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    if not (dst / "manifest.json").exists():
        run(dst)
    (dst.parent / "continue.json").write_text(json.dumps(audit(dst), indent=2) + "\n")
