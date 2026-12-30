"""Recount raw streams against the frozen rules, independent of the match tallies."""

from collections import Counter
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import mean
import gzip
import json
import math
import sys
import tempfile
from . import deep_train as t
from . import deep_train_play as p
from .dev_replay import A, B, DEV, BIN, GAMES, digest, require, load_assets, fingerprint


def panel_training():
    """Reconstruct selected Q rows directly from raw trajectories, without calling prepare."""
    result = {}
    for lane in GAMES:
        result[lane] = []
        faults = []
        with gzip.open(t.f.PANEL / (lane + ".jsonl.gz"), "rt") as stream:
            for group in map(json.loads, stream):
                if group["role"] != "train":
                    continue
                q, c = group["games"]
                require(
                    (q["arm"], c["arm"]) == (A, B)
                    and all(g["outcome"] is not None for g in [q, c]),
                    "bad pair",
                )
                rows = [
                    r for r in q["rows"] if r["chosen_idx"] in dict(r["visit_probs"])
                ]
                faults.extend(
                    r
                    for r in q["rows"]
                    if r["chosen_idx"] not in dict(r["visit_probs"])
                )
                n = min(
                    len(rows),
                    sum(r["chosen_idx"] in dict(r["visit_probs"]) for r in c["rows"]),
                )
                result[lane].extend(
                    rows[j * (len(rows) - 1) // max(1, n - 1)] for j in range(n)
                )
        result[lane].extend(faults)
    return result


def tally(games):
    cnt = Counter(g["result"] for g in games)
    require(len(games) > 0 and set(cnt) <= set("WDLC"), "invalid outcomes")
    low = (cnt["W"] + cnt["D"] * 0.5) / len(games)
    return dict(
        n=len(games),
        **{tag: cnt[tag] for tag in "WDLC"},
        score=[low, low + cnt["C"] / len(games)],
    )


def audit_raw(enc, learn, folder, record, design, orbits):
    seed = record["seed"]
    who = {
        fit["treatment"]: fit["ckpt_sha256"]
        for fit in design["fits"]
        if fit["seed"] == seed
    }
    for name, h in record["raw"].items():
        require(Path(name).name == name and digest(folder / name) == h, "raw hash")
    games = record["games"]
    require(
        games
        == list(map(json.loads, (folder / "results.jsonl").read_text().splitlines())),
        "scores",
    )
    p.check_panel(games, design["ops"], seed)
    inv = load_assets()
    bindings = {(b["lane"], b["treatment"], b["arm"]): b for b in record["bindings"]}
    require(len(bindings) == len(record["bindings"]) == 36, "bindings")
    out = []
    for lane in GAMES:
        op = design["ops"][lane][t.SEEDS.index(seed)]
        obs_sha = inv["observers"][f"obs_lofgo_no_{GAMES[lane]}_plastic_ctm.bin"]
        for mode in ("mask", "proof"):
            for arm in (A, B):
                b = bindings[lane, mode, arm]
                require(
                    b["sha"] == who[mode if arm == A else "visit"]
                    and b["obs"] == obs_sha
                    and b["seed"] == seed
                    and 0 <= b["graph_max_abs"] < 1e-4,
                    "wrong model",
                )
            name = f"{mode}-{lane}.jsonl.gz"
            require(name in record["raw"], "missing moves")
            with gzip.open(folder / name, "rt") as stream:
                grouped = [
                    (s, list(g))
                    for s, g in groupby(map(json.loads, stream), lambda x: x["q_seat"])
                ]
            require([s for s, _ in grouped] == [1, -1], "seat order")
            for seat, rows in grouped:
                (game,) = [
                    g
                    for g in games
                    if (g["lane"], g["treatment"], g["q_seat"]) == (lane, mode, seat)
                ]
                require(game["turns"] == len(rows) and rows, "move count")
                counts = {A: Counter(), B: Counter()}
                idx = list(op["indices"])
                overlaps = 0
                for i, row in enumerate(rows):
                    state = enc.read(lane, idx)
                    key = learn.symmetry_orbit_key_v174(lane, state)[2]
                    if i == 0:
                        require(
                            key == op["opening_hash"] and key not in orbits[lane],
                            "leaked opening",
                        )
                    overlaps += int(key in orbits[lane])
                    player = state["player"]
                    arm = A if player == seat else B
                    require(
                        row["lane"] == lane
                        and row["player"] == player
                        and row["ply"] == len(idx)
                        and row["model_source"] == arm
                        and row["seed"] == seed,
                        "alignment",
                    )
                    z = row["response"]
                    sha = who[mode if arm == A else "visit"]
                    require(
                        z["evaluator_sha256"] == sha
                        and z["observer_sha256"] == obs_sha
                        and z["evaluator_loaded"]
                        and z["clock"] == "virtual"
                        and z["controller_mode"] == A
                        and z["budget_us"] == 8000
                        and 0 <= z["blocks"] <= 10,
                        "identity",
                    )
                    act = z["chosen_idx"]
                    pi = dict(z["visit_probs"])
                    require(
                        not state["finished"]
                        and act in state["legal"]
                        and set(pi) <= set(state["legal"])
                        and math.isclose(sum(pi.values()), 1, abs_tol=1e-5),
                        "unplayable action",
                    )
                    idx.append(act)
                    counts[arm].update(
                        moves=1,
                        sims=z["sims_total"],
                        gpu_blocks=z["gpu_blocks"],
                        zero_work=int(z["blocks"] == 0),
                        off_support=int(act not in pi),
                    )
                final = enc.read(lane, idx)
                if final["finished"] or (
                    lane == "gomoku15_omok" and len(idx) == 224 and not final["legal"]
                ):
                    outcome = {1: "W", 0: "D", -1: "L"}[seat * final["outcome_p1"]]
                else:
                    require(
                        len(idx) == learn.SELFPLAY_MAX_PLIES[lane], "truncated game"
                    )
                    outcome = "C"
                require(
                    game["result"] == outcome and counts == game["counts"],
                    "raw score mismatch",
                )
                out.append(dict(**game, overlap=overlaps))
    return out


def summary(mode, games, bindings):
    g = [x for x in games if x["treatment"] == mode]
    b = [x for x in bindings if x["treatment"] == mode]
    require(len(g) == len(b) == 54, "coverage")
    work = {}
    for a in (A, B):
        w = Counter()
        for x in g:
            w.update(x["counts"][a])
        for x in b:
            if x["arm"] == a:
                w.update(calls=x["calls"], states=x["states"])
        work[mode if a == A else "visit"] = dict(w)
    by_lane = {k: tally([x for x in g if x["lane"] == k]) for k in GAMES}
    macro = [
        mean(
            mean(by_lane[k]["score"][i] for k in GAMES if GAMES[k] == family)
            for family in sorted(set(GAMES.values()))
        )
        for i in [0, 1]
    ]
    return dict(
        total=tally(g),
        macro=macro,
        lanes=by_lane,
        work=work,
        overlap_moves=sum(x["overlap"] for x in g),
        overlap_games=sum(x["overlap"] > 0 for x in g),
        seeds={s: tally([x for x in g if x["seed"] == s]) for s in t.SEEDS},
        seats={s: tally([x for x in g if x["q_seat"] == s]) for s in [1, -1]},
    )


def main(train, arena):
    from . import dev_learning as learn
    from . import dev_return as r

    data = p.load(train)
    rows = panel_training()
    require(
        fingerprint(rows) == data["training"]
        and t.generation(GAMES) == data["generation_common"],
        "training identity",
    )
    for z in data["fits"]:
        require(
            digest(train / (z["treatment"] + "-" + str(z["seed"]) + ".pt"))
            == z["ckpt_sha256"],
            "changed checkpoint",
        )
    orbit = {
        k: {learn.symmetry_orbit_key_v174(k, row)[2] for row in v}
        for k, v in rows.items()
    }
    old = json.loads((t.f.PANEL / "inputs.json").read_text())
    for k in GAMES:
        current = {o["opening_hash"] for o in data["ops"][k]}
        prior = {o["opening_hash"] for bank in old.values() for o in bank[k]}
        require(
            len(current) == 3 and not current.intersection(prior | orbit[k]),
            "opening collision",
        )
    games = []
    bindings = []
    archives = []
    with closing(learn.PlanesEncoder(BIN)) as enc:
        for seed, folder in zip(t.SEEDS, arena, strict=True):
            d = json.loads((folder / "play.json").read_text())
            require(
                d["seed"] == seed
                and d["source"] == digest(Path(p.__file__))
                and d["arena"] == digest(Path(r.__file__))
                and d["training"] == digest(train / "training.json"),
                "foreign match",
            )
            games.extend(audit_raw(enc, learn, folder, d, data, orbit))
            bindings.extend(d["bindings"])
            archives.append(
                dict(
                    seed=seed,
                    sha=digest(folder / "play.json"),
                    peak_vram_mib=d["peak_vram_mib"],
                )
            )
            print(seed, len(games), flush=True)
    result = dict(
        **DEV,
        training=data,
        train_sha=digest(train / "training.json"),
        play_source=digest(Path(p.__file__)),
        arena_source=digest(Path(r.__file__)),
        audit_source=digest(Path(__file__)),
        archives=archives,
        bindings=bindings,
        games=games,
        summary={m: summary(m, games, bindings) for m in ("mask", "proof")},
    )
    print(json.dumps(result["summary"]))
    path = Path(tempfile.mkdtemp(dir=t.DEST, prefix="audit-")) / "train.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
