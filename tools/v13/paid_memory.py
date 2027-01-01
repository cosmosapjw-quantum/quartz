"""Synchronous pooled-bucket arena sizing, paired CPU-only audit."""

from contextlib import ExitStack
import argparse
import json
import os
from pathlib import Path
from time import monotonic_ns

from . import jan_latency as j
from .dev_replay import DEV, PersistentServerV13, digest, encode, require, verify

ENV = dict(QUARTZ173_PROD="1", Q170_CACHE_FAST="1", QUARTZ164_TT_PROFILE="1")
BASE = "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"


def profile(text):
    reports = [
        json.loads(line)["quartz164_tt_profile"]
        for line in text.splitlines()
        if line.startswith('{"quartz164_tt_profile":')
    ]
    require(len(reports) == 1, "profile count")
    p = reports[0]
    require(
        0 < p["peak_bytes"] <= p["cap_bytes"] and 0 < p["hits"] <= p["puts"], "pool"
    )
    return p


def memory(s):
    text = Path(f"/proc/{s.proc.pid}/status").read_text()
    return {
        x.split(":")[0]: int(x.split()[1])
        for x in text.splitlines()
        if x.startswith(("VmRSS:", "VmHWM:"))
    }


def timings(rows):
    residual = []
    for side in (0, 1):
        replies = [t["pair"][side]["reply"] for t in rows]
        r = [
            round(1e6 * v["request_wall_ms"]) - round(1e6 * v["wall_ms"])
            for v in replies
        ]
        require(min(r) >= 0, "negative residual")
        residual.append(j.stats(r))
    return dict(
        server_less_search_ns=residual,
        rtt_after_minus_before_ns=j.stats(
            [a["pair"][1]["rtt_ns"] - a["pair"][0]["rtt_ns"] for a in rows]
        ),
    )


def coverage(rows, inputs, clock):
    require(len(rows) == 4 * len(inputs), "incomplete")
    for idx, r in enumerate(rows):
        rep, i = divmod(idx, len(inputs))
        order = [0, 1] if (rep + i) % 2 == 0 else [1, 0]
        require(
            r["clock"] == clock
            and r["rep"] == rep
            and r["i"] == i
            and r["order"] == order
            and r["req"] == j.request(inputs[i], clock)
            and len(r["pair"]) == 2,
            "wrong key or ordering",
        )


def collect(paths, out):
    require(digest(paths[0]) == BASE and digest(paths[1]) != BASE, "binaries")
    require(
        not any(k.startswith(("QUARTZ", "Q170")) for k in os.environ),
        "unexpected override",
    )
    out.mkdir()
    orig = j.fixtures()
    with ExitStack() as stack, (out / "raw.jsonl").open("x") as ledger:
        servers = []
        info = []

        def finish(s, w):
            w["last_kib"] = memory(s)
            t = monotonic_ns()
            rc, err = s.close()
            w.update(close_ns=monotonic_ns() - t, rc=rc, stderr=err)

        for p in paths:
            t = monotonic_ns()
            srv = PersistentServerV13(p, env=ENV)
            i = dict(launch_ns=monotonic_ns() - t, binary=digest(p))
            info.append(i)
            stack.callback(finish, srv, i)
            servers.append(srv)
        for clock in ("virtual", "wall"):
            for rep in range(4):
                for ix, x in enumerate(orig):
                    req = j.request(x, clock)
                    order = [0, 1] if (ix + rep) % 2 == 0 else [1, 0]
                    pair = [None, None]
                    for side in order:
                        pair[side] = j.observe(req, servers[side])
                    ledger.write(
                        encode(
                            dict(
                                clock=clock,
                                rep=rep,
                                i=ix,
                                order=order,
                                req=req,
                                pair=pair,
                            )
                        )
                        + "\n"
                    )
                    j.compare(pair, clock)
                for side, s in enumerate(servers):
                    info[side].setdefault(clock + "_kib", []).append(memory(s))
    (out / "lifecycle.json").write_text(encode(info) + "\n")
    require([digest(p) for p in paths] == [w["binary"] for w in info], "build drift")


def audit(out):
    info = json.loads((out / "lifecycle.json").read_text())
    require(
        len(info) == 2 and info[0]["binary"] == BASE and info[1]["binary"] != BASE,
        "identity",
    )
    for w in info:
        require(w["rc"] == 0, "server failure")
        w["pool"] = profile(w.pop("stderr"))
    result = dict(
        **DEV,
        source=digest(Path(__file__)),
        patch=digest(Path(__file__).with_suffix(".patch")),
        inputs=j.SOURCE,
        raw=digest(out / "raw.jsonl"),
        lifecycle=digest(out / "lifecycle.json"),
        env=ENV,
        servers=info,
        binaries=[i["binary"] for i in info],
    )
    data = list(map(json.loads, (out / "raw.jsonl").read_text().splitlines()))
    result["requests"] = 2 * len(data)
    inputs = j.fixtures()
    for clock in ("virtual", "wall"):
        rows = [w for w in data if w["clock"] == clock]
        coverage(rows, inputs, clock)
        for w in rows:
            for x in w["pair"]:
                verify(w["req"], x["reply"], None, None)
                require(
                    x["reply"]["evaluator_kind"] == "none_seeded_rollout"
                    and x["rtt_ns"] > 0,
                    "evaluator",
                )
        result[clock] = dict(**j.summarize(rows, clock), **timings(rows))
        result[clock]["by_round"] = [
            j.summarize([r for r in rows if r["rep"] == rep], clock) for rep in range(4)
        ]
        result[clock]["by_role"] = {
            k: j.summarize([r for r in rows if r["req"]["controller_mode"] == k], clock)
            for k in (j.d.A, j.d.B)
        }
        result[clock]["by_game"] = {
            k: j.summarize([r for r in rows if r["req"]["game"] == k], clock)
            for k in j.d.GAMES
        }
    require(result["requests"] == 2208, "extra cases")
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path)
    a.add_argument("--run", nargs=2, type=Path)
    x = a.parse_args()
    if x.run:
        collect(x.run, x.directory)
    print(json.dumps(audit(x.directory), indent=2))
