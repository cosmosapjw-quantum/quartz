"""Read-only frontier for QUARTZ deadline and proof research, with no production permissions."""

import argparse
import json
from pathlib import Path
from . import future_plan as h, recovery
from .dev_replay import DEV, require, digest

ROOT = h.ROOT
DATA = ROOT / "docs/research/quartz-joint-20270101"
PLAN = h.PLAN.with_name("quartz-v1.3-production-joint-20270101")
PIN = "d8148eebc6798aa05fa3ce0030b727a704f4d8c9d8be05e9b07bc927a30d911f"
BASE = "56380f222f1d9a7ef212c94c3fe3bd68c565c3b6"


DEPS = {
    "K01": ["J01"],
    "K02": ["J02", "J03", "K01"],
    "K03": ["J04", "K02"],
    "K04": ["J05", "K01"],
    "K05": ["K04"],
    "K06": ["K05", "K03"],
    "K07": ["J06", "J07", "K01"],
    "K08": ["J08", "K01"],
    "K09": ["J09"],
    "K10": ["J10", "K06", "K07", "K08", "K09", "X10", "X11"],
}
JOINS = {"X10": ["K03", "K09"], "X11": ["K05", "K06", "K07", "K08"], "X12": ["K10"]}
SPEC = {
    "K01": (
        "Disjoint positions",
        "Freeze new development orbits and natural play separately.",
        "Check role, terminal state and overlap.",
        "Inject a rotated duplicate.",
        "J01",
        "PANEL.json",
        "Previous development openings exhausted",
    ),
    "K02": (
        "Tree accounting",
        "Trace logical demand through prefetch, cache and GPU batches.",
        "Replay both stopping points and exact grants including restarts.",
        "Inject a missing padded row and an odd tail.",
        "J02",
        "WALL.json",
        "Physical rows observed, logical equivalence open",
    ),
    "K03": (
        "Paid control",
        "Compare proof4 and pace on the same arrival schedule, with common prefixes.",
        "Count all late arrivals and actual completions by family and reader.",
        "Remove a slow completion.",
        "K02",
        "SCORE.json",
        "Fixed fallback retained for development",
    ),
    "K04": (
        "Authentic A1",
        "Use original A1 and shared checkpoint on both seats.",
        "Reconcile logical requests with physical rows and seat scores.",
        "Replace the opponent with a proxy.",
        "K02",
        "ARENA.json",
        "Base GQ failed quality",
    ),
    "K05": (
        "Refutation cost",
        "Share only state-identical proof subtrees and keep candidate order.",
        "Replay each bound and chosen action with and without reuse, then time both.",
        "Change rules, player, history or remaining depth on a cache hit.",
        "K04",
        "VETO.json",
        "Conditional minimax result only",
    ),
    "K06": (
        "Transport",
        "Test new openings with frozen probes and match wall time.",
        "Charge proof and opponent work, compare the same proposal and end-to-end scores.",
        "Substitute the direct effect for the measured contrast.",
        "K05",
        "REPLICA.json",
        "A1 improvement repeated, timed GPU advantage absent",
    ),
    "K07": (
        "Observer feedback",
        "Withhold the unchosen outcome and replay the two-pair lag.",
        "Verify both readers and held-out families against uniform grants.",
        "Reveal an unchosen return.",
        "J06",
        "OBSERVE_AUDIT.json",
        "No allocation change",
    ),
    "K08": (
        "CLIPR learning",
        "Replay deterministic policy and value interventions on fresh matched seats.",
        "Check tensor equality, family exclusions, work and terminal coverage.",
        "Reuse an original nondeterministic prediction.",
        "J08",
        "HEADS_AUDIT.json",
        "Keep original targets",
    ),
    "K09": (
        "Reproducible CI",
        "Provide pinned artifacts and full required history in isolated CI.",
        "Require original global checks and scoped tests on same tree.",
        "Omit a historical commit or asset.",
        "J09",
        "CI.json",
        "Local reproduction only",
    ),
    "K10": (
        "Release decision",
        "Freeze a single candidate only after both joins.",
        "Rebuild chain and verify original quality, cost and recovery obligations.",
        "Substitute development scores for confirmation.",
        "K06",
        "LIVE.json",
        "HOLD",
    ),
}


def node(k):
    title, work, check, neg, repair, path, decision = SPEC[k]
    return dict(
        id=k,
        parents=DEPS[k],
        title=title,
        work=work,
        experiment=work + " " + check,
        check=check,
        negative_test=neg,
        repair=repair,
        evidence=str((DATA / path).relative_to(ROOT)),
        output=k + "-review.json",
        decision=decision,
    )


def bindings():
    paths = [
        PLAN / "PLAN_KO.md",
        *DATA.iterdir(),
        *(ROOT / "tools/v13").glob("joint_*"),
        *(ROOT / "tests").glob("test_v13_joint*.py"),
        ROOT / ".github/workflows/quartz-joint.yml",
    ]
    result = {}
    for path in sorted(paths):
        if path == Path(__file__).resolve():
            continue
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(ROOT),
            str(path),
        )
        result[str(path.relative_to(ROOT))] = digest(path)
    return result


def build():
    a = json.loads((h.PLAN / "DAG.json").read_text())
    nodes = []
    for n in a["nodes"]:
        k = n["id"]
        if k == "X10":
            nodes.extend(node(z) for z in list(DEPS)[:-1])
        if k == "X12":
            nodes.append(node("K10"))
        nodes.append(dict(n, parents=n["parents"] + JOINS.get(k, [])))
    a.update(
        nodes=nodes,
        schema="quartz.v13.production-plan.9",
        kind="development-only QUARTZ CLIPR proof and scheduling",
        date_kst="2027-01-01",
        parent_dag=h.PIN,
        joint_base=BASE,
        joint_bindings=bindings(),
    )
    return a


def validate(a):
    require(
        a == build()
        and a["can_publish"] is False
        and a["can_launch"] is False
        and a["receipts_inherited"] is False
        and a["release"] == "HOLD",
        "contract",
    )
    g = {}
    for n in a["nodes"]:
        k = n["id"]
        require(
            k not in g
            and set(n["parents"]) <= g.keys()
            and len(n["parents"]) == len(set(n["parents"])),
            "order",
        )
        if k in DEPS:
            require(n["evidence"] in a["joint_bindings"], "link")
        g[k] = n
    require(len(g) == 130 and all(n["repair"] in g for n in g.values()), "coverage")
    for k in DEPS:
        require(
            {"C08", "F01", "P01", "P02"} <= recovery.affected(g, [k]), "release graph"
        )
    return g


def check(r):
    require(
        len(r) == 17
        and all(
            all(z[k] == v and type(z[k]) is type(v) for k, v in DEV.items())
            for z in r.values()
        ),
        "scope",
    )

    def source(row, name, field="source"):
        require(row[field] == digest(ROOT / "tools/v13" / f"joint_{name}.py"), name)

    def link(row, field, filename):
        require(row[field] == digest(DATA / filename), filename)

    for k in (
        "PANEL",
        "WALL",
        "FOLLOW",
        "SCORE",
        "DELTA",
        "ARENA",
        "EXTENSION",
        "CI",
        "OBSERVE",
        "OBSERVE_AUDIT",
        "HEADS_REPEAT",
    ):
        source(r[k], k.lower())
    for k in ("LIVE", "VETO", "REPLICA", "ARENA"):
        source(r[k], k.lower() + "_audit", "audit")
    source(r["HEADS_TRAIN"], "heads")
    source(r["HEADS_PLAY"], "heads_play", "runner")
    source(r["HEADS_PLAY"], "heads_replay", "audit")
    source(r["HEADS_AUDIT"], "heads_summary")
    for k, field, file in [
        ("PANEL", "design", "DESIGN.md"),
        ("WALL", "protocol", "DESIGN.md"),
        ("FOLLOW", "wall", "WALL.json"),
        ("SCORE", "follow", "FOLLOW.json"),
        ("DELTA", "score", "SCORE.json"),
        ("ARENA", "protocol", "ARENA_PROTOCOL.md"),
        ("EXTENSION", "protocol", "EXTENSION_PROTOCOL.md"),
        ("EXTENSION", "wall", "WALL.json"),
        ("EXTENSION", "follow", "FOLLOW.json"),
        ("LIVE", "inputs", "FOLLOW.json"),
        ("OBSERVE", "protocol", "OBSERVE_PROTOCOL.txt"),
        ("OBSERVE_AUDIT", "report", "OBSERVE.json"),
    ]:
        link(r[k], field, file)
    lanes = r["PANEL"]["lanes"]
    require(
        len(lanes) == 5
        and all(v["n"] == 96 for v in lanes.values())
        and sum(v["actions"] for v in lanes.values()) == 6066
        and r["WALL"]["panels"]
        == [r["PANEL"]["prior_panel"], digest(DATA / "PANEL.json")],
        "panel",
    )
    files = list(r["FOLLOW"]["files"].values())
    require(
        len(files) == 20
        and sum(v["games"] for v in files) == 3350
        and sum(v["turns"] for v in files) == 38707,
        "continuations",
    )
    cases = r["SCORE"]["cases"]
    require(len(cases) == 8 and cases.keys() == r["DELTA"]["rows"].keys(), "coverage")
    for tag, rows, timely, extra in [
        ("previous", 5968, 850.5, 31),
        ("fresh", 5904, 1021.5, 26.5),
    ]:
        group = [v["total"] for k, v in cases.items() if k.startswith(tag + "-")]
        require(
            len(group) == 4
            and all(
                set(t)
                == {"native", "slack", "pace", "proof4", "proof8", "joint", "keep"}
                and all(e["n"] == 480 for e in t.values())
                for t in group
            ),
            "traces",
        )
        require(
            all(t["proof4"]["on_time"] == 480 for t in group)
            and sum(t["proof4"]["rows"] for t in group) == rows
            and sum(t["proof4"]["timely_score"] for t in group) == timely
            and sum(t["pace"]["timely_score"] for t in group) == timely - extra,
            "schedule",
        )
        diffs = [
            d
            for k, v in r["DELTA"]["rows"].items()
            if k.startswith(tag + "-")
            for lane in v.values()
            for d in lane.values()
        ]
        require(
            sum(x["n"] for x in diffs) == 1920
            and all(x["action"] + x["timing"] == x["net"] for x in diffs)
            and sum(x["net"] for x in diffs) == extra,
            "accounting",
        )
    require(
        r["ARENA"]["results"]["EXIT1"]["contrasts"]["GQ-A1"]["wdl"] == [16, 0, 32],
        "baseline",
    )
    for k, before, after, nodes, swaps in [
        ("VETO", 20, 37, 45355669, 31),
        ("REPLICA", 29, 44, 89714031, 46),
    ]:
        a = r[k]
        source(a["info"], "veto")
        link(a["info"], "protocol", k + "_PROTOCOL.md")
        count = 2 * len(a["info"]["openings"])
        require(
            a["results"]["GQ"]["wdl"] == [before, 0, count - before]
            and a["results"]["GQ4"]["wdl"] == [after, 0, count - after]
            and a["paired"]["better"] - a["paired"]["worse"] == after - before
            and a["veto"]["changed"] == swaps
            and a["veto"]["extra_nodes"] == nodes,
            "paired",
        )
    ex = [row for block in r["EXTENSION"]["results"].values() for row in block]
    require(
        sum(e["changed"] for e in ex) == 20 and sum(e["net"] for e in ex) == 4,
        "offline",
    )
    live = r["LIVE"]
    source(live["metadata"], "live")
    source(live["metadata"], "extension", "extension")
    link(live["metadata"], "protocol", "LIVE_PROTOCOL.txt")
    require(
        live["lanes"].keys() == live["metadata"]["logs"].keys()
        and len(live["lanes"]) == 20,
        "live",
    )
    for arm, total, changes, net in [("proof4", 1876, 0, 0), ("veto4", 1874, 18, 4)]:
        series = [d[f"{i}-{arm}"] for d in live["lanes"].values() for i in (0, 1)]
        require(
            all(e["n"] == e["on_time"] == 96 for e in series)
            and sum(e["rows"] for e in series) == 11872
            and sum(e["timely_score"] for e in series) == total
            and sum(e["changed"] for e in series) == changes
            and sum(e["net_only"] for e in series) == net,
            "timed",
        )
    require(r["OBSERVE_AUDIT"]["decisions"] == 15616, "observer")
    a = r["HEADS_PLAY"]
    repeats = r["HEADS_REPEAT"]["checks"]
    require(
        a["games"] == 216
        and a["turns"] == 10743
        and len(repeats) == 12
        and all(
            e["tensors"] == 67
            and e["equal"] is True
            and e["equal_scores"] is True
            and e["equal_original"] is False
            for e in repeats
        ),
        "training",
    )
    ci = r["CI"]
    require(
        ci["global_release"] is False
        and ci["previous_failures"] == len(ci["verified"]["cases"]) == 12
        and ci["verified"]["exit_code"] == 0
        and ci["workflow"] == digest(ROOT / ".github/workflows/tests-gate.yml"),
        "ci",
    )


def load():
    h.load()
    path = PLAN / "DAG.json"
    require(digest(path) == PIN, "plan pin")
    g = validate(json.loads(path.read_text()))
    records = {p.stem: json.loads(p.read_text()) for p in DATA.glob("*.json")}
    check(records)
    return g, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--changed", nargs="+")
    parser.add_argument("--require", choices=["C08", "F01", "P01"])
    args = parser.parse_args()
    g, r = load()
    out = dict(
        nodes=len(g),
        reports=len(r),
        open=list(JOINS),
        release="HOLD",
        can_launch=False,
        can_publish=False,
    )
    if args.changed:
        require(set(args.changed) <= g.keys(), "unknown node")
        out["affected"] = sorted(recovery.affected(g, args.changed))
    print(json.dumps(out))
    if args.require:
        raise SystemExit("HOLD — development evidence only")


if __name__ == "__main__":
    main()
