"""Versioned component delivery on the existing 130-node production graph."""

import argparse
import json
from pathlib import Path
from . import joint_plan as h, proto_package as package
from .dev_replay import DEV, require, digest

ROOT = h.ROOT
DATA = ROOT / "docs/research/quartz-proto-20270101"
PLAN = h.PLAN.with_name("quartz-v1.3-production-proto-20270101")
PIN = "94de6538f324342f95c07e39f6a2741f6da97489333c69a63502cc8e906cce67"
BASE = "108994f8cc93ea4a69ae0cffda2ed64c8ed63ab7"
BUILD = "15c8bdf229b3471474460117326701ece54d17c7"
REVIEW = {
    "K01": (
        "development openings frozen",
        "ARENA_PLAN",
        "Reserve a new distribution before another generalization claim.",
    ),
    "K02": (
        "matched serial traffic",
        "LEDGER",
        "Match paused tree state and attach counters to a future frozen RC.",
    ),
    "K03": (
        "shared deadline experiment",
        "RETEST",
        "Require no loss in timely delivery before switching defaults.",
    ),
    "K04": (
        "original A1 compared",
        "ARENA",
        "Keep the reference checkpoint and both seats.",
    ),
    "K05": (
        "exact prototype delivered",
        "REPLAY",
        "Invalidate on any mismatched interval, ranking or final action.",
    ),
    "K06": (
        "runtime measured across five lanes",
        "INTEGRATION",
        "Separate tactical effect from changed MCTS work in further games.",
    ),
    "K07": (
        "advisory only",
        "LEDGER_BOUNDARY",
        "Test fresh paired feedback before allocating extra work.",
    ),
    "K08": (
        "CC development candidate",
        "HEADS",
        "Test several unseen openings per family and track Hex separately.",
    ),
    "K09": (
        "component CI passed",
        "RETEST",
        "Global CI still requires historical evidence repair.",
    ),
    "K10": (
        "component available",
        "INTEGRATION",
        "Keep original release process for the full engine.",
    ),
}


def bindings():
    paths = [
        PLAN / "PLAN_KO.md",
        *DATA.iterdir(),
        *(ROOT / "tools/v13").glob("proto_*"),
        *(ROOT / "tests").glob("test_v13_proto_*.py"),
        ROOT / ".github/workflows/quartz-proto.yml",
        package.ZIP,
        Path(str(package.ZIP) + ".sha256"),
        *(package.SRC / f for f in package.FILES),
    ]
    out = {}
    for p in sorted(paths):
        if p == Path(__file__).resolve():
            continue
        require(
            p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT),
            "unsafe binding",
        )
        out[str(p.relative_to(ROOT))] = digest(p)
    return out


def build():
    plan = json.loads((h.PLAN / "DAG.json").read_text())
    for n in plan["nodes"]:
        if n["id"] in REVIEW:
            status, report, follow = REVIEW[n["id"]]
            n["prototype_review"] = dict(
                status=status,
                report=str((DATA / (report + ".json")).relative_to(ROOT)),
                next_work=follow,
            )
    plan.update(
        schema="quartz.v13.production-plan.10",
        parent_dag=h.PIN,
        prototype_base=BASE,
        prototype_bindings=bindings(),
        prototype=dict(
            state="DELIVERED",
            version="1.3.0-alpha.1",
            scope="opt-in Linux GQ4 module",
            commit=BUILD,
            path=str(package.ZIP.relative_to(ROOT)),
            sha256=package.verify(package.ZIP),
            default=False,
        ),
    )
    return plan


def validate(plan):
    require(
        json.dumps(plan, sort_keys=True) == json.dumps(build(), sort_keys=True),
        "delivery contract",
    )
    require(
        plan["release"] == "HOLD"
        and plan["can_launch"] is False
        and plan["can_publish"] is False,
        "full release",
    )
    g = {a["id"]: a for a in plan["nodes"]}
    require(
        len(g) == 130
        and all(
            g[k]["prototype_review"]["report"] in plan["prototype_bindings"]
            for k in REVIEW
        ),
        "binding",
    )
    return g


def records():
    return {p.stem: json.loads(p.read_text()) for p in DATA.glob("*.json")}


def check(r):
    require(
        len(r) == 11
        and all(
            all(z[k] == v and type(z[k]) is type(v) for k, v in DEV.items())
            for z in r.values()
        ),
        "scope",
    )
    for name, key, src in [
        ("ARENA", "runner", "arena"),
        ("ARENA", "audit", "arena_audit"),
        ("ARENA_TIME", "source", "arena_time"),
        ("REPLAY", "source", "replay"),
        ("OVERRIDE", "source", "override"),
        ("INTEGRATION", "integration", "match"),
        ("HEADS", "source", "heads"),
        ("HEADS", "replay", "heads_audit"),
        ("LEDGER", "auditor", "ledger_audit"),
        ("LEDGER_BOUNDARY", "source", "ledger_boundary"),
    ]:
        require(
            r[name][key] == digest(ROOT / "tools/v13" / ("proto_" + src + ".py")), name
        )
    panel = r["ARENA_PLAN"]
    require(
        panel["old_orbits"] == 316
        and len(panel["openings"]) == 48
        and panel["protocol"] == digest(DATA / "ARENA_PROTOCOL.txt"),
        "distribution",
    )
    replay = r["REPLAY"]
    require(
        replay["adapter"] == digest(package.SRC / "adapter.py")
        and replay["gate"]
        == r["INTEGRATION"]["frozen"]["gate"]
        == r["RETEST"]["metadata"]["gate"]
        and replay["adapter"]
        == r["INTEGRATION"]["adapter"]
        == r["RETEST"]["metadata"]["adapter"],
        "instrument",
    )
    for k, expected in [
        ("veto", (271, 654, 27079)),
        ("replica", (412, 1367, 55680)),
        ("k04", (505, 1139, 45173)),
    ]:
        z = replay[k]
        require(
            (z["moves"], z["probes"], z["intervals"]) == expected
            and z["probes"] == z["executed"]
            and z["metrics"]["candidate_mse"] == 0
            and len(z["passes"]) == 2
            and all(p["old_ipc"] > p["new_ipc"] > 0 for p in z["passes"]),
            "replay",
        )
    for k, win in (("ARENA", 40), ("INTEGRATION", 42)):
        z = r[k]
        require(
            z["results"]["GQ4"]["wdl"] == [66, 0, 30]
            and z["results"]["GQ"]["wdl"] == [win, 0, 96 - win]
            and z["paired"]["paired_bounds"][0] > 0
            and z["frozen"]["plan"] == digest(DATA / "ARENA_PLAN.json"),
            "cohort",
        )
    require(
        r["ARENA_TIME"]["games"] == r["ARENA"]["raw"]
        and r["ARENA_TIME"]["results"]["GQ4"]["bounds"] == 64964,
        "clock",
    )
    for name, values in [("LIVE", (3799, 1862.5)), ("RETEST", (3827, 1866.5))]:
        a = r[name]
        require(
            a["metadata"]["protocol"] == digest(DATA / (name + "_PROTOCOL.txt"))
            and a["audit"] == digest(ROOT / "tools/v13/proto_live_audit.py")
            and len(a["lanes"]) == 20,
            "streams",
        )
        for arm in ["proof4", "veto4", "fast3", "fast4"]:
            rows = [v[f"{i}-{arm}"] for v in a["lanes"].values() for i in (0, 1)]
            require(
                all(e["n"] == 96 for e in rows)
                and sum(e["rows"] for e in rows) == 11872,
                "coverage",
            )
            if arm == "fast4":
                require(
                    tuple(sum(e[m] for e in rows) for m in ["on_time", "timely_score"])
                    == values,
                    "deadlines",
                )
    cohorts = r["LEDGER"]["cohorts"]
    require(
        sum(c["meta"]["evidence"]["moves"] for c in cohorts.values()) == 1044
        and r["LEDGER_BOUNDARY"]["comparisons"] == 170,
        "edges",
    )
    for c in cohorts.values():
        x = c["results"]["GQ4"]["X"]
        require(
            x["tree"] == x["hit"] + x["fallback"] + x["terminal"]
            and x["unused"] + x["consumed"] == x["sent"]
            and x["union"] == x["tree"] + x["unused"],
            "cost",
        )
    train, defense = r["HEADS"], r["OVERRIDE"]
    require(
        train["games"] == 216
        and train["turns"] == 12296
        and train["overlap"] == 0
        and train["advance_for_development"] is True
        and defense["heads"] == digest(DATA / "HEADS.json")
        and defense["certified"] == defense["distinct_boards"] == 18,
        "learning",
    )


def load():
    h.load()
    path = PLAN / "DAG.json"
    require(digest(path) == PIN, "graph hash")
    g = validate(json.loads(path.read_text()))
    r = records()
    check(r)
    return g, r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--changed", nargs="+")
    parser.add_argument("--require", choices=["prototype", "C08", "F01", "P01"])
    args = parser.parse_args()
    g, r = load()
    out = dict(
        nodes=len(g),
        reports=len(r),
        prototype=build()["prototype"],
        production="HOLD",
        can_publish=False,
    )
    if args.changed:
        require(set(args.changed) <= g.keys(), "node")
        out["affected"] = sorted(h.recovery.affected(g, args.changed))
    print(json.dumps(out))
    if args.require not in (None, "prototype"):
        raise SystemExit("HOLD — full engine")
