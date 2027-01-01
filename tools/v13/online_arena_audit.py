"""Recompute all games on the pinned engine and bound score under arbitrary cuts."""

from collections import Counter
from contextlib import closing
from itertools import groupby
from statistics import mean
from pathlib import Path
import gzip
import json
from . import online_arena as a, deep_train_audit as prior
from .dev_replay import A, B, DEV, GAMES, digest, fingerprint, load_assets, require


def summarize(g):
    lanes = {
        k: prior.tally([x for x in g if x["lane"] == k])
        for k in sorted({x["lane"] for x in g})
    }
    fam = {
        f: [
            mean(z["score"][i] for k, z in lanes.items() if GAMES[k] == f)
            for i in (0, 1)
        ]
        for f in sorted({GAMES[k] for k in lanes})
    }
    return dict(
        total=prior.tally(g),
        macro=[mean(z[i] for z in fam.values()) for i in (0, 1)],
        family=fam,
        lanes=lanes,
    )


def analyze(games):
    expected = {
        (s, k, j, m, seat)
        for s in a.SEEDS
        for k in GAMES
        for j in range(3)
        for m in a.TREATMENTS
        for seat in (1, -1)
    }
    require(
        len(games) == len(expected) == 324
        and {
            (x["training_seed"], x["lane"], x["rank"], x["treatment"], x["q_seat"])
            for x in games
        }
        == expected
        and all(
            x["seed"] == a.search_seed(x["lane"], x["rank"])
            and x["result"] in ("W", "D", "L", "C")
            for x in games
        ),
        "unmatched",
    )
    result = {}
    for m in a.TREATMENTS:
        g = [x for x in games if x["treatment"] == m]
        both = Counter()
        for k in GAMES:
            for j in range(3):
                for s in a.SEEDS:
                    pair = prior.tally(
                        [
                            x
                            for x in g
                            if (x["lane"], x["rank"], x["training_seed"]) == (k, j, s)
                        ]
                    )
                    both[
                        "C"
                        if pair["C"]
                        else "W"
                        if pair["W"] > pair["L"]
                        else "L"
                        if pair["L"] > pair["W"]
                        else "D"
                    ] += 1
        result[m] = dict(
            all=summarize(g),
            no_hex=summarize([x for x in g if GAMES[x["lane"]] != "hex"]),
            pairs={k: both[k] for k in "WDLC"},
            cuts=[
                {q: x[q] for q in ("lane", "rank", "training_seed", "q_seat", "turns")}
                for x in g
                if x["result"] == "C"
            ],
            strata={
                field: {
                    str(u): summarize([x for x in g if x[field] == u])["macro"]
                    for u in keys
                }
                for field, keys in (
                    ("training_seed", a.SEEDS),
                    ("rank", range(3)),
                    ("q_seat", (1, -1)),
                )
            },
        )
    return result


def verify_pair(learn, r, enc, orbit, inv, data, seed, k, j, m, z):
    s = a.search_seed(k, j)
    modes = {A: m, B: "visit"}
    h = {u: data["checkpoints"][f"{seed}-{u}.pt"] for u in modes.values()}
    obs = inv["observers"][f"obs_lofgo_no_{GAMES[k]}_plastic_ctm.bin"]
    op = data["ops"][k][j]
    bindings = z["bindings"]
    require(
        len(bindings) == 2
        and {b["arm"] for b in bindings} == {A, B}
        and all(
            b["reader"] == modes[b["arm"]]
            and b["sha"] == h[b["reader"]]
            and b["obs"] == obs
            and 0 <= b["graph_max_abs"] < 1e-4
            and 0 <= b["calls"] <= b["states"]
            for b in bindings
        ),
        "invalid bindings",
    )
    with gzip.open(a.ROOT / z["file"], "rt") as stream:
        groups = [
            (seat, list(rows))
            for seat, rows in groupby(
                map(json.loads, stream), key=lambda row: row["q_seat"]
            )
        ]
    require([seat for seat, _ in groups] == [1, -1], "incomplete stream")
    checked = []
    for (seat, rows), game in zip(groups, z["games"], strict=True):
        require(len(rows) == game["turns"] and len(rows) > 0, "turn count")
        ids = list(op["indices"])
        work = {A: Counter(), B: Counter()}
        overlap = 0
        for i, row in enumerate(rows):
            state = enc.read(k, ids)
            key = learn.symmetry_orbit_key_v174(k, state)[2]
            if i == 0:
                require(
                    key == op["opening_hash"] and key not in orbit[k], "opening leak"
                )
            overlap += int(key in orbit[k])
            arm = A if state["player"] == seat else B
            require(
                not state["finished"]
                and row["player"] == state["player"]
                and row["lane"] == k
                and row["seed"] == s
                and row["model_source"] == arm
                and row["ply"] == len(ids),
                "state mismatch",
            )
            reply = row["response"]
            off = r.validate_record(
                reply, h[modes[arm]], obs, state["legal"], state["player"]
            )
            work[arm].update(
                moves=1,
                off_support=int(off),
                zero_work=int(reply["blocks"] == 0),
                sims=reply["sims_total"],
                gpu_blocks=reply["gpu_blocks"],
            )
            ids.append(reply["chosen_idx"])
            nxt = enc.read(k, ids)
            require(
                nxt["finished"] == reply["next_is_terminal"]
                and (
                    nxt["finished"]
                    or nxt["player"]
                    == (-1 if reply["next_player"] == 2 else reply["next_player"])
                ),
                "bad transition",
            )
        final = enc.read(k, ids)
        if final["finished"] or (
            k == "gomoku15_omok"
            and len(ids) == 224
            and not final["legal"]
            and final["player"] == 1
            and final["outcome_p1"] == 0
        ):
            result = {1: "W", 0: "D", -1: "L"}[seat * final["outcome_p1"]]
        else:
            require(len(ids) == learn.SELFPLAY_MAX_PLIES[k], "truncated")
            result = "C"
        require(
            work == game["counts"] and result == game["result"],
            "score or work mismatch",
        )
        checked.append(dict(**game, overlap=overlap))
    return checked


def audit():
    from . import dev_learning as learn, dev_return as r

    data = a.preflight()
    require(data == json.loads((a.ROOT / "design.json").read_text()), "protocol")
    rows = prior.panel_training()
    require(fingerprint(rows) == data["training"], "training rows")
    orbits = {
        k: {learn.symmetry_orbit_key_v174(k, x)[2] for x in seq}
        for k, seq in rows.items()
    }
    inv = load_assets()
    games = []
    raw = {}
    workers = []
    work = {m: {u: Counter() for u in (m, "visit")} for m in a.TREATMENTS}
    with closing(learn.PlanesEncoder(a.BIN)) as enc:
        for s, k, j, m in a.schedule():
            name = f"{s}-{k}-{j}-{m}"
            z = a.loaded(name, a.descriptor(data, s, k, j, m))
            require(z is not None, "missing " + name)
            checked = verify_pair(learn, r, enc, orbits, inv, data, s, k, j, m, z)
            games.extend(checked)
            raw[name] = dict(
                pair=digest(a.ROOT / (name + ".json")),
                stream=z["sha"],
                gpu=z["gpu"],
                peak=z["peak_mib"],
            )
            workers.extend(z["bindings"])
            for b in z["bindings"]:
                w = work[m][b["reader"]]
                for game in checked:
                    w.update(game["counts"][b["arm"]])
                w.update(calls=b["calls"], states=b["states"])
    require(
        len({u["sha"] for u in workers if u["calls"] > 0}) == 9
        and all(v["calls"] > 0 for rec in work.values() for v in rec.values()),
        "no CUDA evaluation",
    )
    report = dict(
        **DEV,
        prior=a.PIN,
        binary=a.BINARY,
        runner=digest(Path(a.__file__)),
        audit=digest(Path(__file__)),
        engine=digest(Path(r.__file__)),
        design=data,
        raw=raw,
        games=games,
        summary=analyze(games),
        work=work,
        overlap=sum(g["overlap"] for g in games),
        max_graph_error=max(x["graph_max_abs"] for x in workers),
    )
    path = a.ROOT / "checked.json"
    rendered = (
        json.dumps(
            report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )
    if path.exists():
        require(path.read_text() == rendered, "audit drift")
    else:
        with path.open("x") as f:
            f.write(rendered)
    print(digest(path), flush=True)


if __name__ == "__main__":
    audit()
