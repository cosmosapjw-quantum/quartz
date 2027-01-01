"""Single prospective candidate. Paired timed GPU play plus CPU-only replay."""

from collections import Counter
from contextlib import closing, ExitStack
import gzip
import json
from pathlib import Path
import tempfile
import numpy as np
from . import (
    a4_clock as c,
    a4_replay as replay,
    a4_review as cost,
    a5_train as tr,
    a5_value as v,
    dev_replay as d,
)
from .dev_replay import digest, require, fingerprint

ROOT = v.ROOT / "review"
OPS = v.DOC / "OPEN.json"
SEED = 8564001


def paths():
    pf = tr.DST / "4109201-TR-V1.pt"
    item = next(
        x
        for x in tr.read(tr.DST / "MODEL.json")["fits"]
        if x["arm"] == "TR-V1" and x["seed"] == 4109201
    )
    require(item["checkpoint"] == digest(pf) and item["verified_reload"], "candidate")
    return {"TR": (pf, digest(pf)), "ref": c.assets()["ref"]}


def setup(st, k, enc, assets, fastref=False):
    from . import dev_learning as learn

    tmp = Path(st.enter_context(tempfile.TemporaryDirectory()))
    obs = d.ASSETS / "observers" / f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"
    osh = d.load_assets()["observers"][obs.name]
    probe = dict(enc.read(k, []), lane=k, ply=0)
    require(
        digest(obs) == osh and digest(c.c.play.native()) == c.base.NATIVE, "identity"
    )
    services = {
        name: c.c.service(
            st, k, name, probe, tmp, assets, obs, osh, fastref or name != "ref"
        )
        for name in assets
    }
    return services, osh, learn


def schedule(k):
    for i in range(3):
        for side in (-1, 1) if (list(d.GAMES).index(k) + i) % 2 else (1, -1):
            yield i, "FAST", side


def play():
    import torch
    from . import dev_learning as learn

    tr.configure()
    torch.set_num_threads(1)
    assets = paths()
    ops = tr.read(OPS)
    require(fingerprint(ops) == tr.read(v.DOC / "VALUE.json")["openings"], "openings")
    with closing(learn.PlanesEncoder(d.BIN)) as enc, ExitStack() as st:
        folder = c.a.prev.ROOT / "install" / c.base.NAME
        require(digest(folder / "bin/endings") == digest(c.a.SOLVER), "solver")
        solver = c.rt.solver(st, folder)
        for k in d.GAMES:
            target = ROOT / (k + ".gz")
            binding = dict(
                source=digest(Path(__file__)),
                protocol=digest(v.DOC / "PROTOCOL.md"),
                model={k: h for k, (_, h) in assets.items()},
                openings=digest(OPS),
                gpu=torch.cuda.get_device_name(),
            )
            if target.with_suffix(".json").exists():
                info = tr.read(target.with_suffix(".json"))
                require(
                    info["binding"] == binding and digest(target) == info["raw"],
                    "resume",
                )
                continue
            with ExitStack() as live, gzip.open(target, "xt", compresslevel=1) as f:
                srvs, obs, _ = setup(live, k, enc, assets)
                for rank, arm, side in schedule(k):
                    g = c.game(
                        k, ops[k][rank], rank, side, arm, srvs, enc, solver, learn
                    )
                    f.write(d.encode(g) + "\n")
                    require(g["failure"] is None, "request failed")
            del srvs
            target.with_suffix(".json").write_text(
                d.encode(dict(binding=binding, raw=digest(target), obs=obs))
            )
            print(k, "done", flush=True)


def intervals(rows):
    index = {(r["lane"], r["rank"], r["seat"]): r for r in rows}
    require(len(index) == len(rows) == 54, "duplicates")
    rng = np.random.default_rng(SEED)
    stats = []
    for family in sorted(set(d.GAMES.values())):
        res = np.zeros((10001, 7))
        games = [k for k in d.GAMES if d.GAMES[k] == family]
        for k in games:

            def entry(i, s, k=k):
                row = index[k, i, s]
                lo = {"W": 1, "D": 0.5, "L": 0, "C": 0}[row["result"]]
                return [
                    lo,
                    lo + int(row["result"] == "C"),
                    lo * int(not row["late"]),
                    *[
                        n
                        for side in cost.SIDE
                        for n in (
                            row[side].get("logical_blocks", 0),
                            row[side].get("n", 0),
                        )
                    ],
                ]

            paired = np.array([[entry(i, s) for s in (1, -1)] for i in range(3)]).sum(1)
            res[0] += paired.sum(0)
            res[1:] += paired[rng.integers(0, 3, (10000, 3))].sum(1)
        require(np.all(res[:, [4, 6]] > 0), "empty seat")
        stats.append(
            np.column_stack(
                [
                    res[:, :3] / (6 * len(games)),
                    res[:, 3] / res[:, 4],
                    res[:, 5] / res[:, 6],
                ]
            )
        )
    a = np.mean(stats, axis=0)
    require(np.all(a[:, 4] > 0), "zero reference")
    ratio = a[:, 3] / a[:, 4]
    return dict(
        seed=SEED,
        score=a[0, 0],
        upper=a[0, 1],
        ratio=ratio[0],
        score_p05=np.quantile(a[1:, 0], 0.05),
        timely_p05=np.quantile(a[1:, 2], 0.05),
        ratio_p95=np.quantile(ratio[1:], 0.95),
    )


def audit():
    from . import dev_learning as learn, alpha_play_plan as ap
    from prototype.gq4 import adapter

    ops = tr.read(OPS)
    assets = paths()
    weights = {k: h for k, (_, h) in assets.items()}
    train, _, _ = ap.training()
    blocked = {
        k: {learn.symmetry_orbit_key_v174(k, x)[2] for x in rr}
        for k, rr in train.items()
    }
    for r in v.panel() + tr.read(c.a.prev.DOC / "rows.json"):
        if r["role"] == "train":
            blocked[r["lane"]].add(r["orbit"])
    rows = []
    times = []
    hashes = {}
    count = Counter()
    with (
        closing(learn.PlanesEncoder(d.BIN)) as enc,
        replay.LegalProbe(d.BIN) as rules,
        adapter.Gate(replay.prior.GATE) as gate,
    ):
        for k in d.GAMES:
            raw = ROOT / (k + ".gz")
            meta = tr.read(raw.with_suffix(".json"))
            b = meta["binding"]
            require(
                b["source"] == digest(Path(__file__))
                and b["model"] == weights
                and b["protocol"] == digest(v.DOC / "PROTOCOL.md")
                and b["openings"] == digest(OPS)
                and digest(raw) == meta["raw"]
                and meta["obs"]
                == d.load_assets()["observers"][
                    f"obs_lofgo_no_{d.GAMES[k]}_plastic_ctm.bin"
                ],
                "data",
            )
            hashes[k] = meta["raw"]
            seq = Counter()
            with gzip.open(raw, "rt") as fp:
                for g, order in zip(map(json.loads, fp), schedule(k), strict=True):
                    q, _ = replay.verify_game(
                        g,
                        k,
                        ops[k][order[0]],
                        order,
                        seq,
                        weights,
                        meta["obs"],
                        learn,
                        enc,
                        rules,
                        gate,
                        blocked[k],
                    )
                    count.update(q)
                    rows.append(cost.fold(g))
                    times.extend(t["ns"] for t in g["turns"])
    ci = intervals(rows)
    obs = cost.metric(rows)
    require(
        abs(obs["score"][0] - ci["score"]) < 1e-10
        and abs(obs["ratios"]["logical_blocks"] - ci["ratio"]) < 1e-10,
        "independent arithmetic",
    )
    result = dict(
        **d.DEV,
        weights=weights,
        raw=hashes,
        replay=count,
        turns=len(times),
        late=sum(t > 8000000 for t in times),
        p99ms=np.quantile(times, 0.99) / 1e6,
        metrics=obs,
        screen=ci,
        passed=bool(ci["score_p05"] > 0.45 and ci["ratio_p95"] <= 0.70),
        rows=rows,
    )
    (ROOT / "REVIEW.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
    print(ci, obs["wdlc"])


if __name__ == "__main__":
    play()
    audit()
