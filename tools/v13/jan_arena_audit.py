"""CPU replay of old and new seat pairs and balanced marginal contrasts."""

from collections import Counter
from contextlib import closing
from itertools import groupby, permutations
from statistics import mean
from pathlib import Path
import gzip
import json
import sys
from . import jan_arena as a
from . import deep_train_audit as prior
from .dev_replay import A, B, DEV, GAMES, digest, fingerprint, load_assets, require

SEEDS = a.t.SEEDS


def summarize(g):
    lanes = {k: prior.tally([x for x in g if x["lane"] == k]) for k in GAMES}
    fam = {
        f: [mean(lanes[k]["score"][i] for k in GAMES if GAMES[k] == f) for i in [0, 1]]
        for f in sorted(set(GAMES.values()))
    }
    return dict(
        total=prior.tally(g),
        macro=[mean(z[i] for z in fam.values()) for i in [0, 1]],
        family=fam,
    )


def analyze(games):
    expected = {
        (s, k, j, r) for s in SEEDS for k in GAMES for j in range(3) for r in (1, -1)
    }
    require(
        len(games) == len(expected)
        and {(g["seed"], g["lane"], g["rank"], g["q_seat"]) for g in games} == expected
        and all(
            g["treatment"] == "mask" and g["result"] in ("W", "D", "L", "C")
            for g in games
        ),
        "unbalanced crossover",
    )
    diag = [g for g in games if SEEDS.index(g["seed"]) == g["rank"]]
    fresh = [g for g in games if SEEDS.index(g["seed"]) != g["rank"]]
    by_seed = [summarize([g for g in games if g["seed"] == s]) for s in SEEDS]
    by_rank = [summarize([g for g in games if g["rank"] == j]) for j in range(3)]
    by_seat = {
        str(r): summarize([g for g in games if g["q_seat"] == r]) for r in (1, -1)
    }
    matrix = [
        [
            summarize([g for g in games if g["seed"] == s and g["rank"] == j])["macro"]
            for j in range(3)
        ]
        for s in SEEDS
    ]
    assignments = {
        "".join(map(str, perm)): summarize(
            [g for g in games if g["rank"] == perm[SEEDS.index(g["seed"])]]
        )["macro"]
        for perm in permutations(range(3))
    }
    all_scores = summarize(games)
    require(
        all(
            abs(mean(x[i] for x in assignments.values()) - all_scores["macro"][i])
            < 1e-12
            for i in [0, 1]
        ),
        "marginal mismatch",
    )
    by_lane = {k: prior.tally([g for g in games if g["lane"] == k]) for k in GAMES}
    by_opening = {
        k: [
            prior.tally([g for g in games if g["lane"] == k and g["rank"] == j])[
                "score"
            ]
            for j in range(3)
        ]
        for k in GAMES
    }
    pairs = Counter()
    censored = []
    for k in GAMES:
        for s in SEEDS:
            for j in range(3):
                seat = [
                    g
                    for g in games
                    if g["seed"] == s and g["rank"] == j and g["lane"] == k
                ]
                score = prior.tally(seat)
                if score["C"]:
                    censored.append(
                        dict(
                            seed=s,
                            lane=k,
                            rank=j,
                            pair_score=score["score"],
                            outcomes={str(g["q_seat"]): g["result"] for g in seat},
                        )
                    )
                pairs[
                    "C"
                    if score["C"]
                    else "W"
                    if score["W"] > score["L"]
                    else "L"
                    if score["L"] > score["W"]
                    else "D"
                ] += 1
    return dict(
        all=all_scores,
        diagonal=summarize(diag),
        new=summarize(fresh),
        seeds=by_seed,
        ranks=by_rank,
        lanes=by_lane,
        openings=by_opening,
        seats=by_seat,
        matrix=matrix,
        permutations=assignments,
        pairs=dict(pairs),
        censored=censored,
    )


def verify_pair(learn, r, enc, orbit, inv, data, s, k, j, z):
    h = {m["treatment"]: m["ckpt_sha256"] for m in data["fits"] if m["seed"] == s}
    obs = inv["observers"][f"obs_lofgo_no_{GAMES[k]}_plastic_ctm.bin"]
    op = data["ops"][k][j]
    bindings = z["bindings"]
    require(
        len(bindings) == 2
        and {b["arm"] for b in bindings} == {A, B}
        and all(
            b["reader"] == a.MODES[b["arm"]]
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
                reply, h[a.MODES[arm]], obs, state["legal"], state["player"]
            )
            work[arm].update(
                moves=1,
                off_support=int(off),
                zero_work=int(reply["blocks"] == 0),
                sims=reply["sims_total"],
                gpu_blocks=reply["gpu_blocks"],
            )
            ids.append(reply["chosen_idx"])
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
        checked.append(dict(**game, overlap=overlap, rank=j))
    return checked


def audit(only_prior):
    from . import dev_learning as learn
    from . import dev_return as r

    data, old = a.preflight()
    require(old["audit_source"] == digest(Path(prior.__file__)), "audit engine changed")
    rows = prior.panel_training()
    require(fingerprint(rows) == data["training"], "training rows")
    orbits = {
        k: {learn.symmetry_orbit_key_v174(k, x)[2] for x in v} for k, v in rows.items()
    }
    inv = load_assets()
    games = []
    raw = {}
    workers = []
    with closing(learn.PlanesEncoder(a.BIN)) as enc:
        for i, dirname in enumerate(a.OLD):
            src = a.t.DEST / dirname
            archive = json.loads((src / "play.json").read_text())
            oldgames = prior.audit_raw(enc, learn, src, archive, data, orbits)
            require(
                oldgames == [x for x in old["games"] if x["seed"] == SEEDS[i]],
                "prior reconstruction",
            )
            games.extend(
                dict(**g, rank=i) for g in oldgames if g["treatment"] == "mask"
            )
            workers.extend(x for x in archive["bindings"] if x["treatment"] == "mask")
        require(len(games) == 54 and len(workers) == 54, "diagonal size")
        print("prior", summarize(games), flush=True)
        if only_prior:
            return
        for s, k, j in a.schedule():
            name = f"{s}-{k}-{j}"
            z = a.loaded(a.ROOT, name, a.descriptor(data, s, k, j))
            require(z is not None, "missing " + name)
            games += verify_pair(learn, r, enc, orbits, inv, data, s, k, j, z)
            raw[name] = dict(
                pair=digest(a.ROOT / (name + ".json")),
                stream=z["sha"],
                gpu=z["gpu"],
                peak=z["peak_mib"],
            )
            workers += z["bindings"]
    report = analyze(games)
    work = {}
    for arm, mode in a.MODES.items():
        w = Counter()
        for x in games:
            w.update(x["counts"][arm])
        for b in workers:
            if b["arm"] == arm:
                w.update(calls=b["calls"], states=b["states"])
        work[mode] = dict(w)
    out = dict(
        **DEV,
        prior=a.PIN,
        binary=a.BINARY,
        runner=digest(Path(a.__file__)),
        audit=digest(Path(__file__)),
        raw=raw,
        games=games,
        summary=report,
        work=work,
        overlap=sum(g["overlap"] for g in games),
        max_graph_error=max(x["graph_max_abs"] for x in workers),
    )
    path = a.ROOT / "checked.json"
    rendered = (
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    if path.exists():
        require(path.read_text() == rendered, "audit changed")
    else:
        with path.open("x") as f:
            f.write(rendered)
    print(json.dumps(report, sort_keys=True), work, digest(path))


if __name__ == "__main__":
    require(sys.argv[1:] in (["prior"], ["full"]), "prior | full")
    audit(sys.argv[1] == "prior")
