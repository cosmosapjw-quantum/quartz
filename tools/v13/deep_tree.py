"""A Rust MCTS search pauses after 32 simulations. Only the funded tree resumes.

This development harness sends one bit per live root. Frozen reference searches
are run separately after all six controllers have submitted their decisions.
"""

import json
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
from . import fusion_value as v
from . import dev_replay as d
from .dev_equal import Meter, NATIVE

BASE = "39f764c8750e17d6efb8877f4c5215b21950d4b6"
AREA = d.OUT / "deeper"
BIN = AREA / "tree-build/release/mcts_demo"
PATCH = Path(__file__).with_suffix(".patch")
LANE = "tictactoe"
FIELDS = (
    "blocks",
    "sims_total",
    "gpu_blocks",
    "visit_probs",
    "root_value",
    "chosen_idx",
)


def same(a, b):
    return all(a[k] == b[k] for k in FIELDS)


class Online:
    def __init__(self, goal, cal, nn):
        d.require(goal in v.KEYS, "unknown method")
        self.goal = goal
        self.bank = v.Gain()
        for r in cal:
            self.bank.release(v.features(r), v.changed(r), v.delta(r))
        self.nn = nn
        self.waiting = []

    def decide(self, group):
        d.require(
            len(group) == 2 and all("long" not in r and "short" in r for r in group),
            "two prefixes only",
        )
        if len(self.waiting) >= 2:
            q, y = self.waiting.pop(0)
            self.bank.update(q, y)
        j, q, s = v.choose(self.bank, self.goal, group, self.nn)
        return dict(j=j, q=q.tolist(), scores=s)

    def publish(self, ticket, group, actual):
        j = ticket["j"]
        d.require(same(group[1 - j]["short"], actual[1 - j]), "stopped root mutated")
        self.waiting.append(
            (
                np.array(ticket["q"]),
                group[j]["short"]["chosen_idx"] != actual[j]["chosen_idx"],
            )
        )


def cases(test, k, t):
    return [
        dict(
            i=r["i"],
            moves=v.transform(r["moves"], k),
            legal=v.transform(r["legal"], k),
            seed=301251000 + k * 1000 + r["i"],
        )
        for r in test[2 * t : 2 * t + 2]
    ]


def verify_prefix(z, r):
    d.require(
        z["seed"] == r["seed"]
        and z["sims_total"] == 32
        and z["blocks"] == 2
        and z["gpu_blocks"] > 0
        and z["chosen_idx"] in r["legal"]
        and set(dict(z["visit_probs"])) <= set(r["legal"]),
        "invalid prefix",
    )


def log(f, record):
    f.write(d.encode(record) + "\n")
    f.flush()


def measure(srv, gs, req):
    gs.worker.start(NATIVE)
    pos, expired = len(gs.batch_sizes), gs.expired_skips
    got = srv.send(req, timeout_ms=12000)
    meter = gs.worker.finish(gs.batch_sizes[pos:])
    z = got["response"]
    d.require(
        "error" not in z
        and z["late_dropped"] == 0
        and gs.expired_skips == expired
        and meter["uniform_rows"] == 0
        and meter["real_rows"] > 0,
        "invalid or synthetic measurement " + str(z)[:200],
    )
    got["work"] = {
        k: meter[k]
        for k in ("real_rows", "slots", "uniform_rows", "requests", "graphs")
    }
    return got


def frozen(session, row, b):
    session._reset_game(session.rc_srv)
    req = d.request(LANE, row["moves"], d.A, row["seed"], True, "virtual")
    req["virtual_clock_blocks"] = b
    got = measure(session.rc_srv, session.rc_gs, req)
    z = got["response"]
    d.require(
        z["blocks"] == b
        and z["sims_total"] == 16 * b
        and z["gpu_blocks"] > 0
        and z["chosen_idx"] in row["legal"]
        and z["evaluator_sha256"] == session.ckpt_sha
        and z["observer_sha256"] == session.obs_sha,
        "frozen endpoint",
    )
    return dict(work=got["work"], rtt_ns=got["rtt_ns"], **{k: z[k] for k in FIELDS})


def probe_pair(session, listener, pool, rows, policy, trace, tag):
    with ExitStack() as stack:
        future = []
        streams = []
        group = []
        for row, srv in zip(rows, (session.rc_srv, session.ref_srv), strict=True):
            session._reset_game(srv)
            req = d.request(LANE, row["moves"], d.A, row["seed"], True, "virtual")
            gs = (session.rc_gs, session.ref_gs)[len(future)]
            future.append(pool.submit(measure, srv, gs, req))
            try:
                channel = stack.enter_context(listener.accept()[0])
            except TimeoutError as exc:
                if future[-1].done():
                    raise RuntimeError(str(future[-1].result())[:450]) from exc
                raise
            channel.settimeout(4)
            f = stack.enter_context(channel.makefile("rb"))
            prefix = json.loads(f.readline(8192))
            verify_prefix(prefix, row)
            streams.append(channel)
            group.append(dict(row, short=prefix))
        start = time.perf_counter_ns()
        ticket = policy.decide(group)
        elapsed = time.perf_counter_ns() - start
        log(trace, dict(tag=tag, ticket=ticket, group=group, decide_ns=elapsed))
        j = ticket["j"]
        streams[1 - j].sendall(b"0")
        streams[j].sendall(b"1")
        actual = []
        for h, fut in enumerate(future):
            z = fut.result()
            resp = z["response"]
            d.require("error" not in resp, str(resp)[:200])
            d.require(
                resp["blocks"] == (10 if j == h else 2)
                and resp["sims_total"] == 16 * resp["blocks"]
                and resp["gpu_blocks"] > 0,
                "wrong work",
            )
            d.require(
                resp["chosen_idx"] in rows[h]["legal"]
                and resp["observer_sha256"] == session.obs_sha
                and resp["evaluator_sha256"] == session.ckpt_sha
                and resp["controller_mode"] == d.A
                and resp["clock"] == "virtual",
                "response drift",
            )
            actual.append(
                dict(work=z["work"], rtt_ns=z["rtt_ns"], **{k: resp[k] for k in FIELDS})
            )
        policy.publish(ticket, group, actual)
        log(trace, dict(tag=tag, actual=actual))


def audit(path, controls, cal, test, nn):
    raw = iter(map(json.loads, path.read_text().splitlines()))
    ref = iter(map(json.loads, controls.read_text().splitlines()))
    out = []
    prefix = final = 0
    cost = {
        m: dict(
            real_rows=0,
            slots=0,
            uniform_rows=0,
            calls=0,
            restart_rows=0,
            restart_slots=0,
            restart_calls=0,
        )
        for m in v.KEYS
    }
    for k in range(8):
        replay = {m: Online(m, cal, nn) for m in v.KEYS}
        score = {m: 0 for m in (*v.KEYS, "all_short", "all_long", "oracle")}
        sims = {m: 0 for m in v.KEYS}
        gpu = {m: 0 for m in v.KEYS}
        picks = {m: [] for m in v.KEYS}
        for t in range(42):
            rows = cases(test, k, t)
            refs = next(ref)
            d.require(
                refs["tag"] == [k, t] and refs["rows"] == rows, "reference alignment"
            )
            sh, lo = refs["short"], refs["long"]
            ra = [
                v.ttt_regret(r["moves"], a["chosen_idx"])
                for r, a in zip(rows, sh, strict=True)
            ]
            rb = [
                v.ttt_regret(r["moves"], b["chosen_idx"])
                for r, b in zip(rows, lo, strict=True)
            ]
            score["all_short"] += sum(ra)
            score["all_long"] += sum(rb)
            score["oracle"] += min(ra[0] + rb[1], ra[1] + rb[0])
            for m in order(k, t):
                x, y = next(raw), next(raw)
                d.require(
                    x["tag"] == y["tag"] == [k, t, m] and "actual" not in x,
                    "causal ledger",
                )
                c = replay[m]
                group = x["group"]
                ticket = c.decide(group)
                d.require(ticket == x["ticket"], "mismatched decision")
                j = ticket["j"]
                picks[m].append(j)
                for h in range(2):
                    z = group[h]
                    a = y["actual"][h]
                    d.require(
                        dict(rows[h], short=z["short"]) == z
                        and same(z["short"], sh[h]),
                        "prefix discordance",
                    )
                    d.require(
                        same(a, lo[h] if h == j else sh[h]), "endpoint discordance"
                    )
                    d.require(
                        a["work"] == (lo[h] if h == j else sh[h])["work"],
                        "worker batches drifted",
                    )
                    for fld in ("real_rows", "slots", "uniform_rows"):
                        cost[m][fld] += a["work"][fld]
                    cost[m]["calls"] += len(a["work"]["requests"])
                    for r in [sh[h], lo[h]] if h == j else [sh[h]]:
                        cost[m]["restart_rows"] += r["work"]["real_rows"]
                        cost[m]["restart_slots"] += r["work"]["slots"]
                        cost[m]["restart_calls"] += len(r["work"]["requests"])
                    prefix += 1
                    final += 1
                    sims[m] += a["sims_total"]
                    gpu[m] += a["gpu_blocks"]
                    score[m] += v.ttt_regret(z["moves"], a["chosen_idx"])
                c.publish(ticket, group, y["actual"])
        d.require(set(sims.values()) == {42 * 192}, "simulation accounting")
        out.append(dict(k=k, regret=score, sims=sims, gpu_blocks=gpu, picks=picks))
    d.require(next(raw, None) is None and next(ref, None) is None, "extra records")
    return dict(
        results=out,
        work=cost,
        matched_prefix=prefix,
        matched_endpoint=final,
        totals={m: sum(z["regret"][m] for z in out) for m in out[0]["regret"]},
        sims={m: sum(z["sims"][m] for z in out) for m in v.KEYS},
        gpu_blocks={m: sum(z["gpu_blocks"][m] for z in out) for m in v.KEYS},
    )


def order(k, t):
    b = (k * 42 + t) % len(v.KEYS)
    return v.KEYS[b:] + v.KEYS[:b]


def check_patch():
    rel = "src/mcts/coevol166.rs"
    before = subprocess.check_output(["git", "show", BASE + ":" + rel])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "kernel.rs"
        p.write_bytes(before)
        subprocess.run(["patch", "-s", "--fuzz=0", str(p), str(PATCH)], check=True)
        d.require(
            p.read_bytes() == (AREA / "tree-src" / rel).read_bytes(), "rust source"
        )
        return d.digest(p)


def main():
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    source = check_patch()
    d.require(d.digest(d.BIN) == d.BINARY, "frozen control")
    model = d.MODELS["Gen2-174"]
    obs = "obs_lofgo_no_tictactoe_plastic_ctm.bin"
    inv = d.load_assets()
    nn, head = v.lookup()
    x = v.streams(v.INPUT)[LANE]
    cal, test = x[::2], x[1::2]
    d.require(
        len(cal) == len(test) == 84
        and len({v.canonical(r["moves"]) for r in x}) == 168,
        "orbit overlap",
    )
    out = Path(tempfile.mkdtemp(dir=AREA / "p1e"))
    print(out, flush=True)
    shared = load_checkpoint_file(d.ASSETS / "models" / model)

    def session(binary, env):
        ses = PairedArenaSession(
            lane=LANE,
            rc_bin=binary,
            ref_bin=binary,
            ref_protocol="v13",
            ckpt_path=d.ASSETS / "models" / model,
            obs_path=d.ASSETS / "observers" / obs,
            shared_model=shared,
            warmup_requests=0,
            rc_env=env,
            ref_env=env,
        )

        for gs in (ses.rc_gs, ses.ref_gs):
            gs.worker = Meter(gs.worker)
        return ses

    path = out / "live.jsonl"
    control = out / "frozen.jsonl"
    start = time.perf_counter_ns()
    with tempfile.TemporaryDirectory() as td, socket.socket(socket.AF_UNIX) as listener:
        sock = str(Path(td) / "tree")
        listener.bind(sock)
        listener.settimeout(6)
        listener.listen(2)
        with (
            closing(session(BIN, {"QUARTZ_TREE_PROBE": sock})) as sess,
            ThreadPoolExecutor(2) as pool,
            path.open("x") as f,
        ):
            d.require(
                sess.obs_sha == inv["observers"][obs]
                and sess.ckpt_sha == inv["models"][model],
                "assets",
            )
            for k in range(8):
                bank = {m: Online(m, cal, nn) for m in v.KEYS}
                for t in range(42):
                    for m in order(k, t):
                        probe_pair(
                            sess,
                            listener,
                            pool,
                            cases(test, k, t),
                            bank[m],
                            f,
                            [k, t, m],
                        )
                print("live", k, flush=True)
    elapsed = time.perf_counter_ns() - start
    with closing(session(d.BIN, {})) as sess, control.open("x") as f:
        for k in range(8):
            for t in range(42):
                rows = cases(test, k, t)
                short = [frozen(sess, r, 2) for r in rows]
                long = [frozen(sess, r, 10) for r in rows]
                log(f, dict(tag=[k, t], rows=rows, short=short, long=long))
            print("frozen", k, flush=True)
    report = dict(
        **d.DEV,
        base=BASE,
        source=d.digest(Path(__file__)),
        patch=d.digest(PATCH),
        kernel=source,
        binary=d.digest(BIN),
        control=d.BINARY,
        observer=inv["observers"][obs],
        checkpoint=inv["models"][model],
        relation_model=head,
        input=v.RAW,
        device=torch.cuda.get_device_name(),
        live=d.digest(path),
        frozen=d.digest(control),
        live_ns=elapsed,
        requests=4032,
        reference_requests=1344,
        calibration=[r["i"] for r in cal],
        evaluation=[r["i"] for r in test],
        **audit(path, control, cal, test, nn),
    )
    (out / "tree.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["totals"], report["sims"], report["gpu_blocks"], flush=True)


if __name__ == "__main__":
    main()
