"""Independent board replay, paired cost counts and bound/refutation checks."""

from pathlib import Path
from collections import Counter
import sys
import json
import numpy as np
from . import future_cost as f, online_verify as z
from .dev_replay import DEV, require, digest

MANIFESTS = {
    "A1@64": "d7963b7859d8d84a",
    "C3LI@64": "7cfc5ae4a527bfc0",
    "A1@32": "9fe9d1998ae24072",
}
LINES = [
    frozenset(7 * (i + k * di) + j + k * dj for k in range(4))
    for i in range(7)
    for j in range(7)
    for di, dj in ((0, 1), (1, 1), (1, 0), (1, -1))
    if 0 <= i + 3 * di < 7 and 0 <= j + 3 * dj < 7
]


def wins(X, Y):
    return {
        a
        for line in LINES
        if line.isdisjoint(Y) and len(line - X) == 1
        for a in line - X
    }


def certify(X, Y, a, kind):
    # All immediate threats on this no-capture board must be occupied to block.
    own = wins(X, Y)
    threats = wins(Y, X)
    if kind == "win":
        return a in own
    if own:
        return False
    if kind == "lost":
        return len(threats) >= 2 and a in threats
    if kind == "block":
        return threats == {a} or (not threats and len(X) + len(Y) == 48)
    if kind == "win3":
        return not (threats - {a}) and len(wins(X | {a}, Y)) >= 2
    return False


def replay(g, o):
    black = {o["moves"][0]}
    white = {o["moves"][1]}
    out = 0.5
    for i, r in enumerate(g["moves"]):
        is_x = (i % 2 == 0) == g["black"]
        team = "X" if is_x else "Y"
        spec = g["arm"] if is_x else f.ANCHOR
        own, opp = (black, white) if i % 2 == 0 else (white, black)
        a = r["best"]
        require(
            type(a) is int
            and 0 <= a < 49
            and a not in own | opp
            and r["side"] == team
            and not r.get("illegal")
            and not r.get("server_restart"),
            "game",
        )
        require(
            r["ec"] == r["seen"] == r["rows"] == r["duplicate"] + r["unique"]
            and r["duplicate"] >= 0
            and 0 <= r["nb"] <= r["rows"]
            and 0 <= r["it"] <= int(spec.split("@")[1]) + 3,
            "bill",
        )
        m = r.get("meta", {})
        require((m.get("flags") == 23) == (spec == f.ARMS[0]), "arm")
        if m.get("acted"):
            c = m["certificate"]
            require(
                r["rows"] == r["it"] == 0
                and c["move"] == a
                and certify(own, opp, a, c["kind"]),
                "tactic",
            )
        else:
            require(r["rows"] > 0 and r["nb"] > 0 and r["unique"] > 0, "search")
            if r["stop"] == "Unknown":
                require(m["lock_stopped"] and m["kappa"] == 1, "unknown")
        own.add(a)
        win = any(line <= own for line in LINES)
        done = win or len(own) + len(opp) == 49
        require(done == (i == len(g["moves"]) - 1), "end")
        if win:
            out = int(is_x)
    require(g["moves"] and out == g["score"], "score")


def sample(games, arm, ops):
    gs = [g for g in games if g["arm"] == arm]
    counts = Counter((g["opening"], g["black"]) for g in gs)
    require(counts == Counter((x, b) for x in ops for b in (True, False)), "coverage")
    rows = [r for g in gs for r in g["moves"]]
    stats = {}
    for tag in ("X", "Y"):
        rr = [r for r in rows if r["side"] == tag]
        stats[tag] = dict(
            moves=len(rr),
            **{
                k: sum(r[k] for r in rr)
                for k in ("it", "ec", "rows", "nb", "unique", "duplicate")
            },
            wall_ms=round(sum(r["wall_ms"] for r in rr), 3),
            rows_per_move=sum(r["rows"] for r in rr) / len(rr),
            batches_per_move=sum(r["nb"] for r in rr) / len(rr),
            certs=dict(
                Counter(
                    r["meta"]["certificate"]["kind"]
                    for r in rr
                    if r.get("meta", {}).get("acted")
                )
            ),
            locked=sum(bool(r.get("meta", {}).get("lock_stopped")) for r in rr),
        )
    data = []
    for o in ops:
        both = [g for g in gs if g["opening"] == o]
        v = [sum(g["score"] for g in both) * 0.5]
        for tag in ("X", "Y"):
            rr = [r["rows"] for g in both for r in g["moves"] if r["side"] == tag]
            v.extend((sum(rr), len(rr)))
        data.append(v)
    x = np.asarray(data)
    samples = np.random.default_rng(701051).integers(len(x), size=(10000, len(x)))
    scores, a, b, c, d = x[samples].mean(axis=1).T
    lo = float(np.quantile(scores, 0.05))
    hi = float(np.quantile(a * d / (b * c), 0.95))
    return dict(
        games=len(gs),
        score=float(x[:, 0].mean()),
        score_lower=lo,
        ratio=stats["X"]["rows_per_move"] / stats["Y"]["rows_per_move"],
        ratio_upper=hi,
        screen_only=bool(lo >= 0.45 and hi <= 0.7),
        **stats,
    )


def native(root):
    path = root / "run1"
    m = json.loads((path / "provenance.json").read_text())
    require(
        m["manifests"] == MANIFESTS
        and m["model"] == f.MODEL
        and m["binary"] == f.BINARY
        and m["source"] == digest(Path(f.__file__))
        and m["design"] == digest(root / "design.txt")
        and m["runner"] == digest(Path("scripts/p2/p2bench.py"))
        and m["openings"] == f.openings(),
        "provenance",
    )
    ops = {o["opening_id"]: o for o in m["openings"]}
    games = list(map(json.loads, (path / "games.jsonl").read_text().splitlines()))
    require(len(games) == 96, "rows")
    for g in games:
        replay(g, ops[g["opening"]])
    return dict(
        provenance=m,
        raw=digest(path / "games.jsonl"),
        results={a: sample(games, a, ops) for a in f.ARMS},
    )


def check_bounds(row, case):
    exact = dict(zip(case["legal"], case["values"], strict=True))
    bounds = row["bounds"]
    require(
        row["side"] == case["player"]
        and [a for a, _, _ in bounds] == case["legal"]
        and all(-1 <= lo <= exact[a] <= hi <= 1 for a, lo, hi in bounds),
        "bounds",
    )
    admissible = [
        a for a, lo, _ in bounds if not any(hi > lo and a != b for b, _, hi in bounds)
    ]
    chosen = row["skip"]
    require(
        chosen == (admissible[0] if admissible else None)
        and (chosen is None or exact[chosen] == max(exact.values())),
        "dominance",
    )
    require((row["gate"] is None) == bool(admissible), "routing")
    return exact


def audit_lane(records, cases, refs, offset):
    total = Counter()
    for i, (row, case, ref) in enumerate(zip(records, cases, refs, strict=True)):
        require(
            row["seed"] == ref["seed"] == 5501000 + offset * 1000 + i
            and row["i"] == ref["i"] == i,
            "seed",
        )
        exact = check_bounds(row, case)
        # Secondary analysis. Decision-sensitive support fixed only after acquisition.
        sensitive = len(set(exact.values())) > 1
        total["sensitive"] += sensitive
        total["sensitive_skips"] += sensitive and row["skip"] is not None
        total["forced_loss_skips"] += (
            max(exact.values()) == -1 and row["skip"] is not None
        )
        if sensitive:
            for which in ("base", "gate"):
                total["sensitive_" + which + "_rows"] += (
                    row[which]["work"]["real_rows"] if row[which] else 0
                )
                total["sensitive_" + which + "_ns"] += row[which + "_ns"]

        require(
            row["gate_ns"] >= row["check_ns"] >= row["ns"] > 0 and row["nodes"] > 1,
            "charge",
        )
        total.update(
            n=1,
            skip=int(row["skip"] is not None),
            nodes=row["nodes"],
            proof_ns=row["ns"],
            check_ns=row["check_ns"],
            base_ns=row["base_ns"],
            gate_ns=row["gate_ns"],
        )
        for mode in ("base", "gate"):
            item = row[mode]
            if item is None:
                mv = row["skip"]
            else:
                require(
                    all(
                        item[key] == ref["long"][key]
                        for key in ("actual", "work", "keys")
                    ),
                    "replay",
                )
                w = item["work"]
                require(
                    w["real_rows"]
                    == sum(w["requests"])
                    == sum(len(x) for x in item["keys"])
                    and len(w["requests"]) == 1
                    and w["slots"] == 12,
                    "wire",
                )
                total.update(
                    {
                        mode + "_calls": 1,
                        mode + "_rows": w["real_rows"],
                        mode + "_slots": w["slots"],
                        mode + "_sims": item["actual"]["sims_total"],
                    }
                )
                mv = item["actual"]["chosen_idx"]
            total[mode + "_loss"] += max(exact.values()) - exact[mv]
        if row["skip"] is not None:
            total["changed"] += row["skip"] != row["base"]["actual"]["chosen_idx"]
            total["weak_only"] += all(lo != 1 for _, lo, hi in row["bounds"])
    require(
        total["n"] == 256
        and total["gate_calls"] + total["skip"] == 256
        and total["gate_loss"] <= total["base_loss"],
        "counts",
    )
    return {
        k: total[k]
        for k in list(total)
        + [
            "gate_rows",
            "gate_calls",
            "gate_slots",
            "gate_sims",
            "weak_only",
            "changed",
            "sensitive_base_rows",
            "sensitive_gate_rows",
            "sensitive_base_ns",
            "sensitive_gate_ns",
        ]
    }


def gate(root):
    from . import paid_leaf as p

    path = root / "proof1"
    src = Path(__file__).with_name("future_cost_gate.py")
    m = json.loads((path / "gate.json").read_text())
    refs = z.ROOT / "endpoints"
    ep = json.loads((refs / "endpoints.json").read_text())
    require(
        digest(refs / "endpoints.json")
        == digest(Path("docs/research/quartz-online-20270101/ENDPOINTS.json"))
        and m["panel"] == ep["panel"] == digest(z.PANEL) == z.PIN
        and m["baseline"] == p.BASE == ep["binary"]
        and m["gate"] == digest(path / "future_cost_gate")
        and m["gate_py"] == digest(src)
        and m["gate_rs"] == digest(src.with_suffix(".rs"))
        and m["design"] == digest(root / "gate.txt"),
        "gate",
    )
    panel = list(map(json.loads, z.PANEL.read_text().splitlines()))
    models = {}
    for model in p.MODELS:
        a = m["models"][model]
        b = ep["models"][model]
        require(a["checkpoint"] == b["checkpoint"], "model")
        lanes = {}
        total = Counter()
        for i, k in enumerate(p.LANES):
            name = model + "-" + k + ".jsonl"
            gp = path / "gpu" / name
            rp = refs / "records" / name
            require(
                digest(gp) == a["lanes"][k]["raw"]
                and digest(rp) == b["lanes"][k]["raw"]
                and a["lanes"][k]["observer"] == b["lanes"][k]["observer"],
                "evidence",
            )
            lanes[k] = audit_lane(
                map(json.loads, gp.read_text().splitlines()),
                [v for v in panel if v["lane"] == k],
                map(json.loads, rp.read_text().splitlines()),
                i,
            )
            require(lanes[k]["skip"] == a["lanes"][k]["skipped"], "skips")
            total.update(lanes[k])
        models[model] = dict(lanes=lanes, total=dict(total))
    return dict(provenance=m, reference=digest(refs / "endpoints.json"), results=models)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(
        json.dumps(
            dict(
                **DEV, audit=digest(Path(__file__)), native=native(root), gpu=gate(root)
            ),
            indent=2,
        )
    )
