"""Audit output-factorial games, reconstruct seats, and bound all contrasts."""

from collections import Counter
from contextlib import closing
from itertools import groupby
from statistics import mean
from pathlib import Path
import gzip
import json
from . import future_head as a, deep_train_audit as prior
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
        for j in range(2)
        for m in a.TREATMENTS
        for seat in (1, -1)
    }
    require(
        len(games) == len(expected) == 432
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
            for j in range(2):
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
                    ("rank", range(2)),
                    ("q_seat", (1, -1)),
                )
            },
        )
    return result


def effects(scores):
    require(
        set(scores) == set(a.TREATMENTS)
        and all(len(s) == 2 and 0 <= s[0] <= s[1] <= 1 for s in scores.values()),
        "scores",
    )

    def linear(coefs):
        return [
            sum(
                c * scores[m][i if c >= 0 else 1 - i]
                for m, c in zip(("OO", "CO", "OC", "CC"), coefs, strict=True)
            )
            for i in [0, 1]
        ]

    return dict(
        policy=linear((-0.5, 0.5, -0.5, 0.5)),
        value=linear((-0.5, -0.5, 0.5, 0.5)),
        interaction=linear((1, -1, -1, 1)),
        joint=linear((-1, 0, 0, 1)),
    )


def contrast(summary):
    def group(fn):
        return effects({m: fn(summary[m]) for m in a.TREATMENTS})

    return dict(
        all=group(lambda s: s["all"]["macro"]),
        no_hex=group(lambda s: s["no_hex"]["macro"]),
        family={
            f: group(lambda s: s["all"]["family"][f])
            for f in sorted(set(GAMES.values()))
        },
        strata={
            field: {key: group(lambda s: s["strata"][field][key]) for key in table}
            for field, table in summary["OO"]["strata"].items()
        },
    )


def verify_pair(learn, r, enc, orbit, inv, data, seed, k, j, m, z):
    s = a.search_seed(k, j)
    modes = {A: m, B: "OO"}
    h = data["route"][str(seed)]
    for u in set(modes.values()):
        spec = a.ROOT / f"{seed}-{u}.spec"
        require(
            digest(spec) == h[u]
            and json.loads(spec.read_text())
            == dict(
                O=data["checkpoints"][f"{seed}-visit.pt"],
                C=data["checkpoints"][f"{seed}-proof.pt"],
                seed=seed,
                source=digest(Path(a.__file__)),
                policy=u[0],
                value=u[1],
            ),
            "route",
        )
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
    # Test seat invariance of the moves. Search work is audited separately,
    # because the same virtual cap may terminate at different iterations.
    if m == "OO":
        first, second = [
            [(x["player"], x["response"]["chosen_idx"]) for x in rows]
            for _, rows in groups
        ]
        require(first == second, "null action mismatch")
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


def null_cost(rows):
    one, two = rows[1]["OO"], rows[-1]["OO"]
    require(len(one) == len(two), "null trajectory")
    out = []
    for j, ((a1, x, m), (b1, y, n)) in enumerate(zip(one, two, strict=True)):
        require(a1 != b1 and x == y, "null move")
        if m != n:
            out.append((j, m, n))
    return out


def first_turn(controls):
    """Compare the first treatment turn only if all prior opponent actions coincide."""
    require(set(controls) == set(a.TREATMENTS) and all(controls.values()), "coverage")
    out = {}
    histories = []
    for m, seq in controls.items():
        j = next((i for i, item in enumerate(seq) if item[0] == A), len(seq))
        histories.append(tuple(seq[:j]))
        if j < len(seq):
            out[m] = seq[j][1]
    require(
        len(set(histories)) == 1 and len(out) in (0, len(controls)), "unmatched prefix"
    )
    return out


def check_first():
    totals = Counter()
    mismatches = []
    for s in a.SEEDS:
        for k in GAMES:
            for rank in range(2):
                groups = {seat: {} for seat in (1, -1)}
                for m in a.TREATMENTS:
                    rec = json.loads((a.ROOT / f"{s}-{k}-{rank}-{m}.json").read_text())
                    with gzip.open(a.ROOT / rec["file"], "rt") as f:
                        for row in map(json.loads, f):
                            answer = row["response"]
                            groups[row["q_seat"]].setdefault(m, []).append(
                                (
                                    row["model_source"],
                                    answer["chosen_idx"],
                                    answer["sims_total"],
                                )
                            )
                diffs = null_cost(groups)
                if diffs:
                    mismatches.append(dict(seed=s, lane=k, rank=rank, steps=diffs))
                for controls in groups.values():
                    acts = first_turn(controls)
                    totals["positions"] += 1
                    if acts:
                        totals["observed"] += 1
                        for m, v in acts.items():
                            totals[m] += int(v != acts["OO"])
    return totals, mismatches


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
    work = {m: {u: Counter() for u in (A, B)} for m in a.TREATMENTS}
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
                w = work[m][b["arm"]]
                for game in checked:
                    w.update(game["counts"][b["arm"]])
                w.update(
                    calls=b["calls"], states=b["states"], network_rows=2 * b["states"]
                )
    require(
        len({u["sha"] for u in workers if u["calls"] > 0}) == 12
        and all(v["calls"] > 0 for rec in work.values() for v in rec.values()),
        "no CUDA evaluation",
    )
    summary = analyze(games)
    changes, mismatches = check_first()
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
        summary=summary,
        effects=contrast(summary),
        first_candidate_change=changes,
        null_cost_mismatches=mismatches,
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
    compact = dict(
        **{k: v for k, v in report.items() if k not in {"games", "raw"}},
        report_digest=digest(path),
        games=len(games),
        turns=sum(g["turns"] for g in games),
        raw_pairs=len(raw),
        gpu=sorted({r["gpu"] for r in raw.values()}),
        peak=max(r["peak"] for r in raw.values()),
        null_pairs=len(games) // 8,
    )
    text = json.dumps(compact, indent=2, allow_nan=False, sort_keys=True) + "\n"
    out = a.ROOT / "HEAD.json"
    if out.exists():
        require(out.read_text() == text, "summary drift")
    else:
        with out.open("x") as f:
            f.write(text)
    print(digest(path), digest(out), flush=True)


if __name__ == "__main__":
    audit()
