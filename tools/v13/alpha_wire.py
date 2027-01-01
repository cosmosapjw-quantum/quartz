"""Exercise the two combined optimizations in the downloaded program."""

from contextlib import ExitStack
import gc
import gzip
import json
import os
from pathlib import Path
from time import monotonic_ns
from prototype.gq4.adapter import Gate
from .alpha_runtime import connect, check_file
from .alpha_bench import LANES, arm_order, response, summarize
from .alpha_package import NAME, REPORT, verify
from . import dev_replay as d
from .dev_replay import require, digest


def test_case(s, gate, q, native):
    raw = {}

    def callback():
        nonlocal raw
        raw = response(s, q)
        return raw["chosen_idx"], raw["visit_probs"]

    require(
        response(s, dict(cmd="configure_prod", clear_cache=True))["configured"], "reset"
    )
    start = monotonic_ns()
    if native:
        raw = response(s, q)
        a = raw["chosen_idx"]
        skip, first = raw["gq4"]["skipped"], raw["gq4"]["first"]
    else:
        c = gate.choose(q["game"], q["moves"], callback)
        a, skip, first = c.action, c.skipped, c.first
    dt = monotonic_ns() - start
    v = raw.get("sims_total", 0)
    require(0 <= v <= 64 and (not skip or v == 0), "work")
    require(
        skip or (raw["evaluator_loaded"] and raw["controller_mode"] == d.A), "reader"
    )
    return dt, dict(
        action=a,
        skipped=skip,
        first=first,
        sims=v,
        gpu=raw.get("gpu_blocks", 0),
        visits=d.fingerprint(raw.get("visit_probs", [])),
        root=raw.get("root_value"),
    )


def trial(root, g, li, gate, stream):
    with ExitStack() as st:
        srv = [connect(st, root, g, "OO", v) for v in [False, True]]
        ops = response(
            srv[0], dict(cmd="sample_openings", lane=g, n_pairs=48, seed=6619000 + li)
        )["openings"]
        require(len(ops) == 48, "inputs")

        def requests(i):
            a = d.request(
                g, ops[i]["moves"], d.A, 6620000 + 100 * li + i, True, "virtual"
            )
            a["virtual_clock_blocks"] = 4
            return (a, dict(a, gq4="veto"))

        for i in range(4):
            for k in (0, 1):
                test_case(srv[k], gate, requests(i)[k], k)
        passes = []
        for p in (0, 1):
            clocks = [[], []]
            sims = gpu = skip = 0
            for i in range(48):
                j = 47 - i if p else i
                pair = requests(j)
                outcomes = {}
                for k in arm_order(p, i, 48):
                    ns, z = test_case(srv[k], gate, pair[k], k)
                    clocks[k].append(ns)
                    outcomes[k] = z
                print(
                    json.dumps(
                        [g, p, j, ops[j]["moves"], *[x[-1] for x in clocks], outcomes]
                    ),
                    file=stream,
                    flush=True,
                )
                require(
                    outcomes[0] == outcomes[1], f"difference in {g} {p} {j}: {outcomes}"
                )
                sims += z["sims"]
                gpu += z["gpu"]
                skip += z["skipped"]
            passes.append(
                dict(
                    ipc=summarize(clocks[0]),
                    native=summarize(clocks[1]),
                    sims=sims,
                    blocks=gpu,
                    skip=skip,
                )
            )
        return dict(openings=d.fingerprint(ops), passes=passes)


def main():
    base = Path(os.environ["V2"])
    root = base / "remote" / NAME
    meta = verify(root.parent / (NAME + ".zip"))
    for f in meta["files"]:
        check_file(root, f)
    old = d.OUT / "proto01/speed/proto_gate"
    require(
        digest(old)
        == "66df71a4e94faf23cda9b9a78151a27586fa3b96a668277cbbd8ade8c20e0c83",
        "baseline",
    )
    log = base / "wire/data.jsonl.gz"
    data = {}
    with gzip.open(log, "wt") as f, Gate(old) as gate:
        for i, g in enumerate(LANES):
            data[g] = trial(root, g, i, gate, f)
            print(g, data[g]["passes"][0], flush=True)
            gc.collect()
    totals = {
        k: sum(r[k]["sum"] for game in data.values() for r in game["passes"])
        for k in ("ipc", "native")
    }
    res = dict(
        **d.DEV,
        engine=meta["files"]["bin/mcts_demo"],
        OO=meta["models"]["OO"],
        protocol=digest(REPORT / "WIRE_PROTOCOL.md"),
        source=digest(Path(__file__)),
        archive=digest(root.parent / (NAME + ".zip")),
        raw=digest(log),
        lanes=data,
        ns=totals,
    )
    print(totals)
    (base / "wire/WIRE.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
