"""Independent clock, game, treatment, and inference accounting on original records."""

from collections import Counter
from contextlib import closing
import gzip
import importlib.util
import json
from pathlib import Path
from . import (
    joint_wall as w,
    joint_follow as f,
    joint_panel as p,
    future_cost_replay as replay,
)
from .dev_replay import DEV, digest, require, load_assets, MODELS, GAMES
from .future_sign_eval import KIT


def clock(r, j, last):
    a = j * 4_000_000
    b, h, c = r["start"], r["split"], r["finish"]
    require(max(last, a) <= b <= h <= c, "queue")
    return int(c <= a + 8_000_000), b - a, c - b, max(4000, (a + 8_000_000 - h) // 1000)


def classify(bounds):
    require(
        bounds
        and len(set(x[0] for x in bounds)) == len(bounds)
        and all(-1 <= lo <= u <= 1 for _, lo, u in bounds),
        "bounds",
    )
    winners = [
        a
        for a, lo, _ in bounds
        if lo >= max((v for b, _, v in bounds if a != b), default=-1)
    ]
    return (winners[0] if winners else None), all(v == -1 for _, _, v in bounds)


def delta(y, x):
    diff = [a - b for a, b in zip(y, x, strict=True)]
    return dict(
        gain=sum(t > 0 for t in diff),
        loss=sum(t < 0 for t in diff),
        tie=diff.count(0),
        net=sum(diff),
    )


def outcomes(enc, lane, cases, raw, meta, path):
    expected = {(r["i"], r["action"]) for r in raw}
    values = {}
    count = 0
    require(digest(path) == meta["raw"], "rollout hash")
    with gzip.open(path, "rt") as g:
        for row in map(json.loads, g):
            key = (row["i"], row["first"])
            require(key in expected and key not in values, "rollout id")
            x = cases[key[0]]
            moves = x["moves"] + [key[1]]
            require(key[1] in x["legal"] and row["turns"], "first")
            for j, (
                seed,
                player,
                action,
                sims,
                calls,
                rows,
                slots,
                done,
                result,
            ) in enumerate(row["turns"]):
                z = enc.read(lane, moves)
                require(
                    not z["finished"]
                    and player == z["player"]
                    and action in z["legal"]
                    and seed == x["seed"] * 100 + j
                    and 0 <= calls <= rows <= slots
                    and sims >= 0,
                    "turn",
                )
                moves.append(action)
                count += 1
            z = enc.read(lane, moves)
            require(
                z["finished"]
                and done
                and row["winner"] == result == z["outcome_p1"]
                and result in (-1, 0, 1),
                "terminal",
            )
            values[key] = (1 + x["player"] * result) / 2
    require(
        len(values) == meta["games"]
        and set(values) == expected
        and count == meta["turns"],
        "suffix count",
    )
    return values


def assess(lane, cases, raw, phase, vals, mm, bounds):
    streams = {
        k: [t for t in raw if t["phase"] == phase and t["arm"] == k] for k in w.ARMS
    }
    end = min(
        sum(t["finish"] <= 388_000_000 for t in data) for data in streams.values()
    )
    ledger = {}
    points = {}
    hits = {}
    allscores = {}
    for arm, seq in streams.items():
        last = 0
        row = Counter()
        for target in (points, hits, allscores):
            target[arm] = []
        for j, (x, r) in enumerate(
            zip(cases[::-1] if phase else cases, seq, strict=True)
        ):
            i = x["i"]
            require(
                r["j"] == j
                and r["i"] == i
                and r["seed"] == x["seed"]
                and r["action"] in x["legal"],
                "order",
            )
            ok, wait, service, budget = clock(r, j, last)
            last = r["finish"]
            proof = r["proof"]
            action = None
            if arm in ("joint", "keep", "proof8", "proof4"):
                require(
                    proof is not None
                    and proof["nodes"] > 0
                    and 0 <= proof["ns"] <= r["split"] - r["start"],
                    "proof cost",
                )
                require(proof["bounds"] == bounds[i], "game proof")
                action, lost = classify(bounds[i])
                if lost and arm == "keep":
                    action = None
                row.update(
                    nodes=proof["nodes"],
                    proof_ns=r["split"] - r["start"],
                    lost=int(lost),
                )
            else:
                require(proof is None, "native")
            call = r["call"]
            if action is not None:
                require(
                    r["dispatches"] == 0 and call is None and action == r["action"],
                    "skip",
                )
                row["skips"] += 1
            else:
                require(call is not None, "fallback")
                q = call["response"]
                a = call["work"]
                limit = (
                    8000
                    if arm in ("native", "proof8")
                    else 4000
                    if arm in ("pace", "proof4")
                    else budget
                )
                require(
                    q["chosen_idx"] == r["action"]
                    and q["budget_us"] == limit
                    and q["observer_sha256"] == mm["observer"]
                    and q["evaluator_sha256"] == mm["model"]
                    and q["controller_mode"] == "quartz_prod"
                    and q["clock"] == "wall"
                    and q["budget_scope"] == "request"
                    and call["rtt_ns"] <= service,
                    "budget",
                )
                require(
                    r["dispatches"] == len(a["requests"])
                    and a["real_rows"]
                    == sum(a["requests"])
                    == sum(e for e, _ in a["graphs"])
                    and a["slots"] == sum(t for _, t in a["graphs"])
                    and not a["uniform_rows"]
                    and all(0 < e <= t and t in (1, 12, 48) for e, t in a["graphs"]),
                    "work",
                )
                row.update(
                    calls=r["dispatches"],
                    rows=a["real_rows"],
                    slots=a["slots"],
                    sims=q["sims_total"],
                    expired=call["skips"],
                    engine_late=int(q["request_deadline_miss"]),
                    dispatch_budget_us=limit,
                )
            y = vals[i, r["action"]]
            row.update(
                n=1,
                on_time=ok,
                by_end=int(last <= 388_000_000),
                common=int(j < end),
                common_score=y * (j < end),
                score=y,
                timely_score=y * ok,
                wait_ns=wait,
                service_ns=service,
            )
            points[arm].append(y * ok)
            hits[arm].append(ok)
            allscores[arm].append(y)
        row["drain_ns"] = max(0, last - 388_000_000)
        row["skips"] += 0
        ledger[arm] = row
    return ledger, points, hits, allscores


def independent_bounds(lane, tag, cases, raw):
    first = {
        x["i"]: x["proof"]["bounds"]
        for x in raw
        if x["arm"] == "joint" and x["phase"] == 0
    }
    prior = json.loads((p.old.REPORT / "COST_MID.json").read_text())["lanes"][lane]
    for i, x in enumerate(cases):
        b = first[i]
        require(x["legal"] == [a for a, _, _ in b], "bounds actions")
        if tag == "previous":
            require(prior[i]["bounds"] == b, "frozen")
        if lane.startswith("othello"):
            require(classify(b)[0] is None, "Othello not independently reimplemented")
        else:
            require(b == list(replay.bounds(lane, x)), "coordinate replay")
    return first


def combine(measures, compare):
    totals = {
        arm: sum((lane[0][arm] for lane in measures), Counter()) for arm in w.ARMS
    }
    for r in totals.values():
        for key in (
            "skips",
            "expired",
            "drain_ns",
            "engine_late",
            "nodes",
            "lost",
            "proof_ns",
        ):
            r[key] += 0

    def join(i, arm):
        return [x for lane in measures for x in lane[i][arm]]

    hits = join(2, "joint")
    vs = {}
    for arm in w.ARMS:
        base = join(2, arm)
        metrics = compare(base, hits, [1] * len(hits))
        require(
            abs(metrics["candidate_mse"] - (len(hits) - sum(hits)) / len(hits)) < 1e-12,
            "miss probability",
        )
        vs[arm] = dict(
            deadline=delta(join(1, "joint"), join(1, arm)),
            unconditional=delta(join(3, "joint"), join(3, arm)),
            timely=delta(hits, base),
            miss=metrics,
        )
    return dict(total=totals, versus=vs)


def run():
    from .dev_learning import PlanesEncoder
    from .future_sign_eval import f as old

    kit = old.c.ROOT / "kit_core.py"
    require(digest(kit) == KIT, "kit")
    spec = importlib.util.spec_from_file_location("kit", kit)
    kmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kmod)
    wall, follow = [
        json.loads((p.REPORT / x).read_text()) for x in ("WALL.json", "FOLLOW.json")
    ]
    inv = load_assets()
    require(
        len(wall["logs"]) == len(follow["files"]) == 20
        and follow["wall"] == digest(p.REPORT / "WALL.json")
        and follow["source"] == digest(Path(f.__file__))
        and follow["rollout"] == digest(Path(f.prev.__file__))
        and wall["protocol"] == digest(p.REPORT / "DESIGN.md"),
        "files",
    )
    report = dict(
        **DEV,
        kit=KIT,
        source=digest(Path(__file__)),
        follow=digest(p.REPORT / "FOLLOW.json"),
        cases={},
    )
    with closing(PlanesEncoder(p.BIN)) as enc:
        for tag, table in zip(w.PANELS, (p.old.load(), p.load()), strict=True):
            for model, other in zip(p.MODELS, p.MODELS[::-1], strict=True):
                lanes = {}
                for lane, cases in table.items():
                    name = f"{tag}-{model}-{lane}.jsonl.gz"
                    mm = wall["logs"][name]
                    othermeta = follow["files"][name]
                    require(
                        mm["model"] == inv["models"][MODELS[model]]
                        and othermeta["other"] == other
                        and othermeta["checkpoint"] == inv["models"][MODELS[other]]
                        and mm["observer"]
                        == othermeta["observer"]
                        == inv["observers"][
                            f"obs_lofgo_no_{GAMES[lane]}_plastic_ctm.bin"
                        ],
                        "model",
                    )
                    raw = f.trace(tag, model, lane)
                    values = outcomes(
                        enc, lane, cases, raw, othermeta, p.ROOT / "follow/run" / name
                    )
                    bounds = independent_bounds(lane, tag, cases, raw)
                    lanes[lane] = [
                        assess(lane, cases, raw, phase, values, mm, bounds)
                        for phase in (0, 1)
                    ]
                    print(name, flush=True)
                for phase in (0, 1):
                    results = combine(
                        [entry[phase] for entry in lanes.values()], kmod.compare_vectors
                    )
                    results["lanes"] = {k: t[phase][0] for k, t in lanes.items()}
                    report["cases"][f"{tag}-{model}-{phase}"] = results
    return report


if __name__ == "__main__":
    data = run()
    (p.ROOT / "score/SCORE.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
