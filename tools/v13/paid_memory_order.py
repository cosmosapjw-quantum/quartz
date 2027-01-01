"""Post hoc change of request order only. Keep both pair members and every fixture."""

from contextlib import ExitStack
import argparse
import json
from pathlib import Path
from . import paid_memory as p


def ordered(rows, grouped):
    return sorted(rows, key=lambda r: r["req"]["game"]) if grouped else rows


def replay(paths, paired, out):
    archive = p.audit(paired)
    p.require([p.digest(b) for b in paths] == archive["binaries"], "build")
    source = [
        r
        for r in map(json.loads, (paired / "raw.jsonl").read_text().splitlines())
        if r["clock"] == "virtual"
    ]
    out.mkdir()
    results = dict(
        **p.DEV,
        source=p.digest(Path(__file__)),
        post_hoc=True,
        inputs=archive["raw"],
        binaries=archive["binaries"],
        arms=[],
    )
    for idx, grouped in enumerate((False, True, True, False)):
        requests = ordered(source, grouped)
        rows = []
        servers = [None, None]
        reports = [None, None]

        def close(s, side):
            mem = p.memory(s)
            rc, err = s.close()
            p.require(rc == 0, "close")
            reports[side] = dict(peak_kib=mem["VmHWM"], pool=p.profile(err))

        with ExitStack() as stack:
            for side in [0, 1] if idx < 2 else [1, 0]:
                srv = p.PersistentServerV13(paths[side], env=p.ENV)
                stack.callback(close, srv, side)
                servers[side] = srv
            for r in requests:
                pair = [None, None]
                for side in r["order"] if idx < 2 else reversed(r["order"]):
                    pair[side] = p.j.observe(r["req"], servers[side])
                    p.j.compare([r["pair"][side], pair[side]], "virtual")
                rows.append(dict(pair=pair, i=r["i"], rep=r["rep"]))
        trace = out / f"{idx}.jsonl"
        trace.write_text("".join(p.encode(z) + "\n" for z in rows))
        result = dict(
            grouped=grouped,
            servers=reports,
            raw=p.digest(trace),
            **p.j.summarize(rows, "virtual"),
        )
        results["arms"].append(result)
        print(
            grouped,
            [r["pool"]["cap_evicts"] for r in reports],
            [result[k]["rtt_ns"]["total"] for k in ("before", "after")],
            flush=True,
        )
    (out / "order.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("paired", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("paths", nargs=2, type=Path)
    x = a.parse_args()
    replay(x.paths, x.paired, x.out)
