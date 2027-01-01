"""Supplemental post hoc 8 ms games isolating early exact proof. Not part of A3CLOCK."""

from contextlib import ExitStack, closing
from collections import Counter
import gc
import gzip
import json
from pathlib import Path
import tempfile
from time import monotonic_ns
from . import a3_clock as c, a3_runtime as rt, a3_package as pkg, dev_replay as d
from .dev_replay import require, digest


def run():
    from . import dev_learning as learn
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = c.a.ROOT / "install" / pkg.NAME
    dest = c.a.ROOT / "live"
    raw = dest / "games.gz"
    plan = c.p.read(c.a.DOC / "opens.json")["clock"]
    paths = c.assets()
    inv = d.load_assets()
    report = []
    with ExitStack() as stack:
        enc = stack.enter_context(closing(learn.PlanesEncoder(d.BIN)))
        solver = rt.solver(stack, root)
        log = stack.enter_context(gzip.open(raw, "xt", compresslevel=1))
        for k in c.p.NATIVE:
            obs = d.ASSETS / "observers" / f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"
            osh = inv["observers"][obs.name]
            with ExitStack() as st:
                tmp = Path(st.enter_context(tempfile.TemporaryDirectory()))
                probe = dict(enc.read(k, []), lane=k, ply=0)
                services = {
                    name: c.service(
                        st, k, name, probe, tmp, paths, obs, osh, name == "TR"
                    )
                    for name in ("TR", "ref")
                }
                for i, op in enumerate(plan[k]):
                    for side in (1, -1):
                        for fast in (
                            (True, False) if (i + (side == 1)) % 2 else (False, True)
                        ):
                            for srv in services.values():
                                require(
                                    srv[0].send(
                                        dict(cmd="configure_prod", clear_cache=True)
                                    )["response"]["configured"],
                                    "cache",
                                )
                            h = list(op["moves"])
                            state = enc.read(k, h)
                            trace = []
                            counter = Counter()
                            while not state["finished"]:
                                require(
                                    state["legal"]
                                    and len(h) < learn.SELFPLAY_MAX_PLIES[k],
                                    "terminal",
                                )
                                mine = state["player"] == side
                                actor = "TR" if mine else "ref"
                                req = c.play.request(
                                    k, h, c.seed(k, i) + len(h), "veto"
                                )
                                start = monotonic_ns()
                                dec = rt.before(solver, k, h) if mine and fast else None
                                overhead = monotonic_ns() - start
                                if dec is None:
                                    got = c.play.send(services[actor], req)
                                    q = got["response"]
                                    require(
                                        q["evaluator_sha256"] == paths[actor][1]
                                        and q["observer_sha256"] == osh
                                        and q["budget_us"] == 8000
                                        and q["gq4"]["mode"] == "veto",
                                        "configuration",
                                    )
                                    action = q["chosen_idx"]
                                    elapsed = got["e2e_ns"] + overhead
                                    gpu = q["gpu_blocks"]
                                    rows = got["work"]["real_rows"]
                                    sims = q["sims_total"]
                                else:
                                    got = dec
                                    action = dec["action"]
                                    elapsed = overhead
                                    gpu = rows = sims = 0
                                    require(
                                        [a for a, _, _ in dec["exact"]["values"]]
                                        == state["legal"],
                                        "solver",
                                    )
                                require(action in state["legal"], "action")
                                if mine:
                                    counter.update(
                                        turns=1,
                                        ns=elapsed,
                                        gpu=gpu,
                                        rows=rows,
                                        sims=sims,
                                        late=int(elapsed > 8000000),
                                        shortcut=int(dec is not None),
                                    )
                                trace.append([actor, action, elapsed, got])
                                h.append(action)
                                state = enc.read(k, h)
                            item = dict(
                                lane=k,
                                i=i,
                                side=side,
                                fast=fast,
                                score=(1 + side * state["outcome_p1"]) / 2,
                                **counter,
                            )
                            print(
                                d.encode(dict(summary=item, moves=h, trace=trace)),
                                file=log,
                            )
                            report.append(item)
                del services, srv
            gc.collect()
            torch.cuda.empty_cache()
            print(k, len(report), flush=True)
    require(len(report) == 60, "panel")
    out = dict(
        **d.DEV,
        post_hoc=True,
        bin=digest(c.play.native()),
        solver=digest(root / "bin/endings"),
        zip=digest(pkg.ZIP),
        raw=digest(raw),
        source=digest(Path(__file__)),
        results=report,
    )
    for key in (False, True):
        rr = [r for r in report if r["fast"] == key]
        costs = {
            m: sum(g[m] for g in rr)
            for m in ("turns", "ns", "gpu", "sims", "rows", "late", "shortcut", "score")
        }
        costs.update(
            late_games=sum(g["late"] > 0 for g in rr),
            timely=sum(g["score"] for g in rr if not g["late"]),
            wdl=[sum(g["score"] == v for g in rr) for v in (1, 0.5, 0)],
        )
        out["first" if key else "baseline"] = costs
        print(key, costs)
    (dest / "LIVE.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
